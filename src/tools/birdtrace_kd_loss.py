"""B0 distillation objectives and training-only calibration of their coefficients."""

import copy
import math
from statistics import mean, median

import torch
from torch.nn import functional as F
from train_baseline import prepare


def logit_loss(logits, teacher_logits, temperature):
    if temperature <= 0 or logits.shape != teacher_logits.shape or logits.ndim != 2:
        raise ValueError(
            "Expected matching batch-by-class logits and positive temperature"
        )
    target = F.softmax(teacher_logits.detach().float() / temperature, dim=1)
    log_prediction = F.log_softmax(logits.float() / temperature, dim=1)
    return F.kl_div(log_prediction, target, reduction="batchmean") * temperature**2


def relational_loss(features, teacher_features):
    if (
        features.ndim != 2
        or teacher_features.ndim != 2
        or features.shape[0] != teacher_features.shape[0]
    ):
        raise ValueError("Expected two feature matrices for the same batch")
    s = F.normalize(features.float(), dim=1)
    t = F.normalize(teacher_features.detach().float(), dim=1)
    return F.mse_loss(s @ s.T, t @ t.T)


def kd_terms(
    logits,
    features,
    y,
    teacher_logits,
    teacher_features,
    ce,
    *,
    temperature,
    alpha,
    beta,
):
    """Return total, CE, raw KL and raw relational MSE. Disabled terms are diagnostic only."""
    if min(alpha, beta) < 0 or temperature <= 0:
        raise ValueError("Expected nonnegative weights and positive temperature")
    if (alpha and teacher_logits is None) or (beta and teacher_features is None):
        raise ValueError("Teacher targets missing for an enabled objective")
    ce_raw = ce(logits, y)
    with torch.set_grad_enabled(torch.is_grad_enabled() and alpha != 0):
        kl_raw = (
            logit_loss(logits, teacher_logits, temperature)
            if teacher_logits is not None
            else ce_raw.new_zeros(())
        )
    with torch.set_grad_enabled(torch.is_grad_enabled() and beta != 0):
        rel_raw = (
            relational_loss(features, teacher_features)
            if teacher_features is not None
            else ce_raw.new_zeros(())
        )
    total = ce_raw
    if alpha:
        total = total + alpha * kl_raw
    if beta:
        total = total + beta * rel_raw
    return total, ce_raw, kl_raw, rel_raw


def gradient_norm(loss, parameters):
    grads = torch.autograd.grad(loss, parameters, retain_graph=True, allow_unused=True)
    return (
        torch.stack([g.detach().float().norm() for g in grads if g is not None])
        .norm()
        .item()
    )


def calibrate(model, images_train, labels_train, cache_train, ce, device, config):
    """Measure the selected CE probe at the start of full fine-tuning without changing it."""
    cfg = config["calibration"]
    device = torch.device(device)
    batch_size = cfg["batch_size"]
    n_batches = min(cfg["batches"], len(labels_train) // batch_size)
    if not n_batches:
        raise ValueError("Calibration needs at least one complete training batch")
    temperatures = cfg["temperatures"]
    if (
        not temperatures
        or min(temperatures) <= 0
        or cfg["target_effective_classes"] <= 1
    ):
        raise ValueError("Invalid temperature calibration")
    generator = torch.Generator().manual_seed(cfg["seed"])
    order = torch.randperm(len(labels_train), generator=generator)[
        : n_batches * batch_size
    ]
    branch = copy.deepcopy(model).to(device)
    branch.requires_grad_(True)
    branch.features.eval()
    branch.classifier.train()
    params = list(branch.parameters())
    batches = []
    devices = (
        [device.index if device.index is not None else torch.cuda.current_device()]
        if device.type == "cuda"
        else []
    )
    with torch.random.fork_rng(devices=devices):
        torch.random.default_generator.manual_seed(cfg["seed"])
        if devices:
            with torch.cuda.device(devices[0]):
                torch.cuda.manual_seed(cfg["seed"])
        for idx in order.split(batch_size):
            flips = torch.rand(len(idx), generator=generator) < 0.5
            pixels = images_train[idx].clone()
            pixels[flips] = pixels[flips].flip(-1)
            target, teacher_f = cache_train.gather(idx, flips)
            target, teacher_f = target.to(device), teacher_f.to(device)
            feat = F.adaptive_avg_pool2d(
                branch.features(prepare(pixels, device)), (1, 1)
            ).flatten(1)
            logits = branch.classifier(feat)
            ce_raw = ce(logits, labels_train[idx].to(device))
            rel_raw = relational_loss(feat, teacher_f)
            row = {
                "train_indices": idx.tolist(),
                "flips": flips.tolist(),
                "ce": ce_raw.item(),
                "ce_grad_norm": gradient_norm(ce_raw, params),
                "rel": rel_raw.item(),
                "rel_grad_norm": gradient_norm(rel_raw, params),
                "temperatures": {},
            }
            for temp in temperatures:
                raw = logit_loss(logits, target, temp)
                logp = (target.float() / temp).log_softmax(1)
                entropy = -(logp.exp() * logp).sum(1).mean().item()
                row["temperatures"][str(temp)] = {
                    "kl": raw.item(),
                    "kl_grad_norm": gradient_norm(raw, params),
                    "teacher_entropy": entropy,
                    "teacher_effective_classes": math.exp(entropy),
                }
            batches.append(row)
    temp = min(
        temperatures,
        key=lambda t: abs(
            mean(r["temperatures"][str(t)]["teacher_entropy"] for r in batches)
            - math.log(cfg["target_effective_classes"])
        ),
    )

    def pick(candidates, ratio):
        if (
            not math.isfinite(ratio)
            or ratio <= 0
            or not candidates
            or min(candidates) <= 0
        ):
            raise ValueError("Invalid calibration gradient or weight candidates")
        return min(
            candidates,
            key=lambda w: abs(math.log(w * ratio / cfg["target_gradient_ratio"])),
        )

    kl_ratio = median(
        r["temperatures"][str(temp)]["kl_grad_norm"] / r["ce_grad_norm"]
        for r in batches
    )
    rel_ratio = median(r["rel_grad_norm"] / r["ce_grad_norm"] for r in batches)
    return {
        "temperature": temp,
        "alpha": pick(cfg["alphas"], kl_ratio),
        "beta": pick(cfg["betas"], rel_ratio),
        "unweighted_kl_to_ce_grad_ratio": kl_ratio,
        "unweighted_rel_to_ce_grad_ratio": rel_ratio,
        "criterion": "T minimizes distance to log(target_effective_classes) in mean teacher entropy. Each positive coefficient minimizes log-distance of the median weighted parameter gradient norm ratio to the target fraction of CE.",
        "reference": "Selected CE head with trainable backbone, frozen BatchNorm statistics and training dropout",
        "split": "train",
        "design": cfg,
        "batches": batches,
    }

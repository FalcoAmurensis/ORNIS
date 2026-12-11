"""Run the three seed-42 Atto 384px cells on the locked 50-species cohort."""

import argparse
from pathlib import Path

import timm
import torch
from filelock import FileLock
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file
from torch import nn

import b1_resolution_data as data
import b1_resolution_train as b1
import ce_backbone_kd_train as kd
import ce_backbone_train as ce
from b1_resolution_fit import verify_selected
from birdtrace_kd_cache import SplitCache
from ce_backbone_data import MANIFEST_SHA, ROSTER_SHA, locked_rows
from train_baseline import ROOT, evaluate, prepare
from train_birdtrace_kd import atomic_json, distill_batch
from train_birdtrace_kd_ft50 import atomic_torch_save
from train_phase_experiments import predictions, rank, read

STUDY = ROOT / "bird_baseline/experiments/atto-384"
SCRATCH = b1.DEFAULT_SCRATCH
MODEL = "convnextv2_atto.fcmae_ft_in1k"
REVISION = "2de59190576d00653aabde4bcd4af7525a93ad1b"
INIT_SHA = "6389c2f5a427b01a922e66e6d352c707424cccb62390c6936bc612e3d10b7ebb"
TINY = "B1-384-KD01-s42"
TINY_SHA = "d9ea80177fc3d5d8c655214f8c0c728f7c5a8412c1dcdb796728dbed76884ec1"
TINY_WEIGHTS = b1.STUDY / "runs" / TINY / "weights.pt"
CELLS = ("Z00", "Z01", "Z02")


class Atto(nn.Module):
    def __init__(self, initial=None):
        super().__init__()
        native = timm.create_model(MODEL)
        if initial:
            native.load_state_dict(load_file(str(initial)))
        self.features = nn.Sequential(native.stem, native.stages, native.norm_pre)
        self.pool_norm = nn.Sequential(native.head.global_pool, native.head.norm,
                                       native.head.flatten, native.head.pre_logits)
        self.classifier = nn.Sequential(nn.Dropout(0.2), nn.Linear(native.num_features, 50))

    def pooled_features(self, pixels):
        return self.pool_norm(self.features(pixels))

    def classify(self, features):
        return self.classifier(features)

    def forward(self, pixels):
        return self.classify(self.pooled_features(pixels))


def load_tiny(device):
    if ce._file_digest(TINY_WEIGHTS) != TINY_SHA:
        raise ValueError("Tiny teacher checkpoint changed")
    model = ce.build_model("convnext_tiny", 50)
    model.load_state_dict(torch.load(TINY_WEIGHTS, map_location="cpu", weights_only=True))
    return model.requires_grad_(False).to(device).eval()


def tiny_targets(rows, images, keys, device):
    folder = STUDY / "tiny-cache"
    folder.mkdir(exist_ok=True)
    meta = folder / "cache.json"
    archive = folder / "train.pt"
    row_ids = [(r["photo_id"], r["sha256"], r["class_index"]) for r in rows["train"]]
    binding = dict(weights=TINY_SHA, manifest=MANIFEST_SHA, classes=keys,
                   row_order=ce._digest(row_ids), views=["original", "horizontal_flip"],
                   preprocess=data.policy(384))
    if meta.exists():
        receipt = read(meta)
        if receipt["binding"] != binding or receipt["sha256"] != ce._file_digest(archive):
            raise ValueError("Tiny teacher cache differs from the requested inputs")
        cached = torch.load(archive, map_location="cpu", weights_only=True)
    else:
        model = load_tiny(device)
        val = ce._forward_in_batches(model, images["val"], 32, device, pixels=True)
        if predictions(val, rows["val"], keys) != read(TINY_WEIGHTS.parent / "val_predictions.json"):
            raise ValueError("Tiny teacher failed archived validation replay")
        print("Tiny validation replay passed. Caching both training views.", flush=True)
        features = torch.stack([
            ce._forward_in_batches(model.pooled_features, images["train"], 32, device,
                                   pixels=True, flip=flip) for flip in (False, True)
        ], dim=1)
        logits = ce._forward_in_batches(model.classify, features.flatten(0, 1), 256, device)
        cached = dict(features=features, logits=logits.reshape(len(row_ids), 2, 50))
        if not all(torch.isfinite(t).all() for t in cached.values()):
            raise ValueError("Nonfinite Tiny cache")
        atomic_torch_save(archive, cached)
        atomic_json(meta, dict(binding=binding, sha256=ce._file_digest(archive),
                               verified_validation=len(val)))
    return SplitCache(cached["logits"].numpy(), cached["features"].numpy())


def student(initial, device):
    torch.manual_seed(42)
    return Atto(initial).to(device).eval()


def smoke(initial, device, pixels, labels, target, knobs):
    model = student(initial, device)
    model.classifier.train()
    opt = ce._optimizer(model, ce.FT)
    order, flips = ce._schedule(42, ce.FT, 1, len(labels))
    ids = order[:32]
    views = flips[ids]
    x = pixels[ids]
    x[views] = x[views].flip(-1)
    features = model.pooled_features(prepare(x, device))
    logits = model.classify(features)
    sums = torch.zeros(7, dtype=torch.float64, device=device)
    loss = distill_batch(logits, features, labels[ids].to(device), ids, views, target,
                         nn.CrossEntropyLoss(), knobs, sums)
    loss.backward()
    if logits.shape != (32, 50) or not torch.isfinite(loss) or not all(
        p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()
    ):
        raise ValueError("Atto smoke failed logits, objective or gradient check")
    weights = (next(model.features.parameters()), model.classifier[-1].weight)
    before = [p.detach().clone() for p in weights]
    opt.step()
    if not all(torch.isfinite(p).all() and not torch.equal(p, old)
               for p, old in zip(weights, before)):
        raise ValueError("Atto smoke failed backbone/head update")
    return dict(status="passed", batch=32, loss=loss.item(), indices=ids.tolist(),
                horizontal_flip=views.tolist())


def train():
    ce.configure_runtime()
    device = torch.device("cuda")
    keys, splits = locked_rows()
    rows = {s: splits[s] for s in ("train", "val")}
    initial = Path(hf_hub_download("timm/" + MODEL, "model.safetensors", revision=REVISION,
                                   local_files_only=True))
    if ce._file_digest(initial) != INIT_SHA:
        raise ValueError("Atto ImageNet initialization changed")
    images = {s: data.pixels_at_size(rs, 384, SCRATCH / "pixels") for s, rs in rows.items()}
    labels = {s: torch.tensor([r["class_index"] for r in rs]) for s, rs in rows.items()}
    bird = b1.verified_targets(rows, keys)["train"]
    tiny = tiny_targets(rows, images, keys, device)
    feature_key, identity = kd._identities(MODEL, rows, initial, device, 32)
    feature_key = ce._digest([feature_key, timm.__version__, ce._file_digest(__file__), data.policy(384)])
    selections = {}
    for cell in CELLS:
        run = STUDY / cell
        run.mkdir(exist_ok=True)
        # Z00 follows the archived CE control: teacher comparisons are detached diagnostics.
        target = tiny if cell == "Z02" else bird
        knobs = b1.objective("KD00" if cell == "Z00" else "KD01")
        recipe = dict(cell=cell, backbone=MODEL, pretrained=INIT_SHA, timm=timm.__version__,
                      class_order=keys, manifest=MANIFEST_SHA, roster=ROSTER_SHA, size=384,
                      seed=42, batch=32, probe_epochs=24, ft_epochs=30, patience=5,
                      teacher={"Z00": None, "Z01": "BirdTrace", "Z02": TINY}[cell],
                      target_cache=(ce._file_digest(STUDY / "tiny-cache/cache.json")
                                    if cell == "Z02" else kd.TEACHER_CACHE_SHA),
                      coefficients=knobs, preprocess=data.policy(384), runtime=identity["runtime"],
                      implementation=identity["source_hashes"], feature_key=feature_key)
        fingerprint = ce._digest(recipe)
        checkpoint, report, weights = (run / p for p in ("resume.pt", "metrics.json", "weights.pt"))
        if report.exists():
            result = read(report)
            if (result["fingerprint"] != fingerprint or result["weights_sha256"] != ce._file_digest(weights)
                    or result["val_sha256"] != ce._file_digest(run / "val_predictions.json")):
                raise ValueError(f"Completed {cell} differs from recipe or archive")
        else:
            atomic_json(run / "recipe.json", recipe)
            receipt = smoke(initial, device, images["train"], labels["train"], target, knobs)
            atomic_json(run / "smoke.json", receipt)
            print(f"{cell} passed real batch smoke", flush=True)
            state = torch.load(checkpoint, map_location="cpu", weights_only=True) if checkpoint.exists() else {}
            if state and state["fingerprint"] != fingerprint:
                raise ValueError(f"Incompatible {cell} resume checkpoint")
            model = student(initial, device)
            best, best_state, history, resources, reason = kd._fit(
                model, labels, images, keys, {"train": target}, knobs, arm=cell, seed=42,
                device=device, batch_size=32, limits=((ce.PROBE, 24), (ce.FT, 30)), patience=5,
                output=run, state=state, fingerprint=fingerprint, cache_dir=SCRATCH / "features",
                feature_key=feature_key)
            logits = ce._forward_in_batches(model, images["val"], 32, device, pixels=True)
            verify_selected(evaluate(logits, labels["val"], keys), best)
            atomic_torch_save(weights, best_state)
            atomic_json(run / "val_predictions.json", predictions(logits, rows["val"], keys))
            result = dict(selected_epoch=best, history=history, resources=resources,
                          stop_reason=reason, fingerprint=fingerprint, weights_sha256=ce._file_digest(weights),
                          val_sha256=ce._file_digest(run / "val_predictions.json"))
            atomic_json(report, result)
        selections[cell] = {k: result[k] for k in ("selected_epoch", "weights_sha256", "fingerprint")}
    winner = max(CELLS, key=lambda cell: rank(selections[cell]["selected_epoch"]))
    atomic_json(STUDY / "selection.json", dict(winner=winner, runs=selections, selection_split="val",
                                               manifest=MANIFEST_SHA, class_order=keys))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    STUDY.mkdir(parents=True, exist_ok=True)
    with FileLock(str(STUDY / ".training.lock"), timeout=0):
        train()

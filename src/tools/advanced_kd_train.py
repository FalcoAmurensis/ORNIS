"""Train a single advanced KD condition against the frozen B1 validation winner."""

import argparse
import math
import os
import re
import time
from pathlib import Path

import b1_resolution_data as data
import b1_resolution_fit as b1_fit
import b1_resolution_train as b1
import ce_backbone_kd_train as kd
import ce_backbone_train as ce
import torch
from advanced_kd_features import frozen_regions, region_features
from birdcam_factorial_losses import FactorialLoss
from birdcam_factorial_registry import file_sha, make_config, read_json, write_json
from ce_backbone_data import MANIFEST_SHA, ROSTER, ROSTER_SHA, locked_rows
from factorial_local_cache import LOCAL, open_local_cache
from filelock import FileLock
from run_ce_backbones import INITIAL, WEIGHTS
from train_baseline import evaluate, prepare
from train_birdcam_factorial import add_batch_metrics, augmented, summarize_batches
from train_birdtrace_kd import restore_rng, rng_state
from train_birdtrace_kd_ft50 import atomic_torch_save
from train_phase_experiments import epoch_result, predictions, rank, snapshot

PHASES = {"head": ce.PROBE, "finetune": ce.FT}
LIMITS = {"head": b1_fit.PROBE_EPOCHS, "finetune": b1_fit.FT_EPOCHS}
PATIENCE = b1_fit.PATIENCE


def recipe(selection, mask, seed):
    if (
        selection["backbone"] != b1.BACKBONE
        or selection["size"] not in (224, 384)
        or selection["arm"] not in b1.ARMS
        or selection["seed"] != 42
    ):
        raise ValueError("Unsupported frozen B1 selection")
    if mask == "ce" and selection.get("protocol") == "pod-factorial-v1" and seed == 42:
        return make_config("KD00000", {"baselines": {"B0": {"source_experiment": "KD00"}}, "study_controls": {}}, seed)
    if not re.fullmatch("[01]{4}", mask) or not 0 <= seed < 2**32:
        raise ValueError(
            "Expected a four-bit S/C/L/E mask and a nonnegative uint32 seed"
        )
    registry = {
        "baselines": {"B1": {"source_experiment": selection["arm"]}},
        "study_controls": {},
    }
    return make_config("KD" + mask + "1", registry, seed)


def optimizer(model, objective, stage, config):
    opt = ce._optimizer(model, stage)
    if objective.ctkd is not None:
        opt.add_param_group(
            {
                "params": objective.parameters(),
                "lr": config["distillation"]["ctkd"]["lr"],
                "weight_decay": 0.0,
            }
        )
    return opt


def train_epoch(
    model,
    objective,
    opt,
    *,
    stage,
    epoch,
    seed,
    images,
    labels,
    frozen,
    regions,
    targets,
    local,
    loss_ce,
    batch_size,
    device,
):
    model.eval()
    model.classifier.train()
    n = len(labels)
    order, flips = ce._schedule(seed, stage, epoch, n)
    position = epoch - 1 + (LIMITS["head"] if stage == ce.FT else 0)
    progress = position / max(1, sum(LIMITS.values()) - 1)
    sums = {}
    for ids in order.split(batch_size):
        opt.zero_grad(set_to_none=True)
        region_logits = teacher_regions = None
        if stage == ce.PROBE:
            source, views = ids % n, ids >= n
            features = frozen["train"][ids].to(device)
            if objective.sdd:
                region_logits = model.classifier[-1](regions[ids].to(device))
        else:
            source, views = ids, flips[ids]
            spatial = model.features(augmented(images, source, views, device))
            features = model.pool_norm(model.pool(spatial)).flatten(1)
            if objective.sdd:
                region_logits = model.classifier[-1](region_features(model, spatial))
        if objective.sdd:
            teacher_regions = torch.as_tensor(
                local[source.numpy(), views.long().numpy()], device=device
            )
        t_logits, t_features = targets.gather(source, views)
        loss, stats = objective(
            model.classify(features),
            features,
            labels[source].to(device),
            t_logits.to(device),
            t_features.to(device),
            loss_ce,
            student_local=region_logits,
            teacher_local=teacher_regions,
            progress=progress,
        )
        loss.backward()
        norms = [
            p.grad.detach().norm()
            for g in opt.param_groups
            for p in g["params"]
            if p.grad is not None
        ]
        stats["gradient_norm"] = torch.stack(norms).norm()
        opt.step()
        add_batch_metrics(sums, stats, len(ids))
    summary = summarize_batches(sums, len(order))
    summary["weighted_relation_loss"] = (
        summary["relation_loss"] or 0.0
    ) * objective.relation_weight
    return summary


def next_phase(history, stale):
    head_count = sum(row["phase"] == "head" for row in history)
    ft_count = len(history) - head_count
    if head_count < LIMITS["head"]:
        return "head", head_count
    if ft_count < LIMITS["finetune"] and stale < PATIENCE:
        return "finetune", ft_count
    return "complete", ft_count


def publish_progress(run, history, stale):
    phase, count = next_phase(history, stale)
    epochs = [
        {
            k: row[k]
            for k in (
                "phase",
                "epoch",
                "seconds",
                "samples",
                "started_at",
                "finished_at",
            )
        }
        for row in history
    ]
    write_json(
        run / "progress.json", {"phase": phase, "phase_epoch": count, "epochs": epochs}
    )
    return phase


def probe_cache(model, images, scratch, feature_key, sdd, device):
    model.eval()
    frozen, _ = ce._features(
        model, images, b1.BATCH, device, scratch / "features", feature_key
    )
    regions = (
        frozen_regions(
            model, images["train"], device, b1.BATCH, scratch / "features", feature_key
        )
        if sdd
        else None
    )
    # Validate the actual cache's orientation, row addressing and native head on this host.
    with torch.no_grad():
        n = len(images["train"])
        # Use the producer's actual batch shapes (cuDNN can select another kernel for batch 2).
        for view, start in ((0, 0), (1, (n - 1) // b1.BATCH * b1.BATCH)):
            rows = torch.arange(start, min(start + b1.BATCH, n))
            pixels = images["train"][rows]
            x = prepare(pixels.flip(-1) if view else pixels, device)
            spatial = model.features(x)
            direct = model.pool_norm(model.pool(spatial)).flatten(1)
            cached = frozen["train"][rows + view * n].to(device)
            torch.testing.assert_close(cached, direct, atol=3e-4, rtol=1e-4)
            if regions is not None:
                cached_local = model.classifier[-1](regions[rows + view * n].to(device))
                direct_local = model.classifier[-1](region_features(model, spatial))
                torch.testing.assert_close(
                    cached_local, direct_local, atol=3e-4, rtol=1e-4
                )
    return frozen, regions


def fit(
    args,
    run,
    model,
    objective,
    config,
    images,
    labels,
    keys,
    rows,
    targets,
    local,
    feature_key,
    identity,
    device,
    state,
):
    history = state.get("history", [])
    best = state.get("best")
    best_state, best_objective = state.get("best_state"), state.get("best_objective")
    stale, high = state.get("stale", 0), state.get("highest_ft", -math.inf)
    setup = state.get("setup_seconds", 0.0)
    loss_ce = torch.nn.CrossEntropyLoss(
        weight=(
            len(labels["train"]) / (len(keys) * labels["train"].bincount().float())
        ).to(device)
    )
    remaining = args.max_epochs
    for phase, stage in PHASES.items():
        current, done = next_phase(history, stale)
        if phase != current:
            continue
        if args.phase not in ("all", phase):
            if args.phase == "finetune" and current == "head":
                raise ValueError("Complete the head phase before fine-tuning")
            break
        frozen = regions = None
        if phase == "head":
            start = time.monotonic()
            frozen, regions = probe_cache(
                model, images, args.scratch, feature_key, objective.sdd, device
            )
            setup += time.monotonic() - start
        opt = optimizer(model, objective, stage, config)
        if state.get("phase") == phase:
            model.load_state_dict(state["model"])
            objective.load_state_dict(state["objective"])
            opt.load_state_dict(state["optimizer"])
        elif phase == "finetune":
            model.load_state_dict(best_state)
            objective.load_state_dict(best_objective)
        if state:
            restore_rng(state["rng"], device)
        for epoch in range(done + 1, LIMITS[phase] + 1):
            if epoch == done + 1:
                from advanced_kd_pilot import wait_for_peer

                wait_for_peer(identity["mask"])
            start_wall, start = time.time(), time.monotonic()
            stats = train_epoch(
                model,
                objective,
                opt,
                stage=stage,
                epoch=epoch,
                seed=args.seed,
                images=images["train"],
                labels=labels["train"],
                frozen=frozen,
                regions=regions,
                targets=targets["train"],
                local=local,
                loss_ce=loss_ce,
                batch_size=b1.BATCH,
                device=device,
            )
            scores = ce._stage_scores(
                model, stage, images, frozen, labels, keys, b1.BATCH, device
            )
            entry = epoch_result(scores["val"], stage, epoch)
            if not all(math.isfinite(s["loss"]) for s in scores.values()):
                raise FloatingPointError("Nonfinite score")
            if best is None or rank(entry) > rank(best):
                best = entry
                best_state, best_objective = snapshot(model), snapshot(objective)
            if phase == "finetune":
                stale = 0 if entry["macro_f1"] > high else stale + 1
                high = max(high, entry["macro_f1"])
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            seconds = time.monotonic() - start
            record = dict(
                entry,
                phase=phase,
                seconds=seconds,
                elapsed_seconds=seconds,
                started_at=start_wall,
                finished_at=time.time(),
                device=(
                    torch.cuda.get_device_name(device)
                    if device.type == "cuda"
                    else str(device)
                ),
                peak_vram_bytes=(
                    torch.cuda.max_memory_allocated(device)
                    if device.type == "cuda"
                    else None
                ),
                trainable_parameters=sum(
                    p.numel() for g in opt.param_groups for p in g["params"]
                ),
                train=scores["train"],
                validation=scores["val"],
                optimizer_batches=stats,
                samples=len(labels["train"]) * (2 if phase == "head" else 1),
            )
            history.append(record)
            state = {
                "fingerprint": identity["fingerprint"],
                "phase": phase,
                "rng": rng_state(device),
                "model": model.state_dict(),
                "objective": objective.state_dict(),
                "optimizer": opt.state_dict(),
                "history": history,
                "best": best,
                "best_state": best_state,
                "best_objective": best_objective,
                "stale": stale,
                "highest_ft": high,
                "setup_seconds": setup,
            }
            atomic_torch_save(run / "resume.pt", state)
            current, _ = next_phase(history, stale)
            # Publish "complete" only after weights and the metric receipt have been committed.
            if current != "complete":
                publish_progress(run, history, stale)
            if remaining is not None:
                remaining -= 1
            if remaining == 0 or current != phase:
                break
        del opt, frozen, regions
        if remaining == 0:
            break
    current, _ = next_phase(history, stale)
    if current != "complete":
        publish_progress(run, history, stale)
        return current
    model.load_state_dict(best_state)
    model.eval()
    logits = ce._forward_in_batches(model, images["val"], b1.BATCH, device, pixels=True)
    score = evaluate(logits, labels["val"], keys)
    b1_fit.verify_selected(score, best)
    atomic_torch_save(run / "weights.pt", best_state)
    write_json(run / "val_predictions.json", predictions(logits, rows["val"], keys))
    elapsed = setup + sum(row["seconds"] for row in history)
    write_json(
        run / "metrics.json",
        dict(
            identity,
            status="completed",
            validation=score,
            selected_epoch=best,
            history=history,
            elapsed_seconds=elapsed,
            class_order=keys,
            resources={
                "total_training_seconds": elapsed,
                "probe_feature_seconds": setup,
            },
            weights_sha256=file_sha(run / "weights.pt"),
            val_predictions_sha256=file_sha(run / "val_predictions.json"),
        ),
    )
    publish_progress(run, history, stale)
    return current


def execute(args):
    if args.max_epochs is not None and args.max_epochs < 1:
        raise ValueError("--max-epochs must be positive")
    ce.configure_runtime()
    device = torch.device(args.device)
    selected_path = args.study / "selection.json"
    selection = read_json(selected_path)
    if selection.get("protocol") == "pod-factorial-v1" and (
        not os.getenv("RUNPOD_POD_ID") or device.type != "cuda" or args.seed != 42
    ):
        raise ValueError("This study runs only on a RunPod GPU with seed 42")
    config = recipe(selection, args.mask, args.seed)
    size = selection["size"]
    checkpointing = selection["activation_checkpointing"]
    if type(checkpointing) is not bool or (size == 224 and checkpointing):
        raise ValueError("Unexpected activation checkpointing in frozen B1 selection")
    run = args.study / "runs" / f"{args.mask}-s{args.seed}"
    run.mkdir(parents=True, exist_ok=True)
    with FileLock(str(run / ".training.lock"), timeout=0):
        keys, rows = locked_rows()
        if (
            selection["manifest_sha256"] != MANIFEST_SHA
            or selection["class_order"] != keys
        ):
            raise ValueError("Frozen selection and locked dataset differ")
        filename, pretrained_digest = INITIAL[b1.BACKBONE]
        historical_key, provenance = kd._identities(
            b1.BACKBONE, rows, WEIGHTS / filename, device, b1.BATCH
        )
        if provenance["pretrained_sha256"] != pretrained_digest:
            raise ValueError("Unexpected initial ConvNeXt weights")
        # Per-host feature caches include runtime, row order, initialization and resize.
        sources = {
            name: file_sha(Path(__file__).with_name(name + ".py"))
            for name in (
                "advanced_kd_train",
                "advanced_kd_features",
                "birdcam_factorial_losses",
                "birdcam_factorial_registry",
                "birdcam_factorial_teacher",
                "train_birdcam_factorial",
                "b1_resolution_train",
                "b1_resolution_data",
                "ce_backbone_train",
            )
        }
        feature_key = ce._digest(
            [
                historical_key,
                data.policy(size),
                sources["advanced_kd_features"],
                sources["birdcam_factorial_losses"],
                sources["birdcam_factorial_teacher"],
            ]
        )
        spec = config["distillation"]
        local_sha = file_sha(LOCAL / "cache.json") if spec["sdd"]["enabled"] else None
        identity = {
            "mask": args.mask,
            "seed": args.seed,
            "size": size,
            "arm": config["baseline"]["source_experiment"],
            "backbone": b1.BACKBONE,
            "selection_sha256": file_sha(selected_path),
            "manifest_sha256": MANIFEST_SHA,
            "roster_sha256": ROSTER_SHA,
            "teacher_cache_sha256": kd.TEACHER_CACHE_SHA,
            "sdd_cache_sha256": local_sha,
            "distillation": spec,
            "source_hashes": {**provenance["source_hashes"], **sources},
            "pretrained_sha256": pretrained_digest,
            "preprocess": data.policy(size),
            "batch_size": b1.BATCH,
            "activation_checkpointing": checkpointing,
            "limits": LIMITS,
            "patience": PATIENCE,
            "runtime": provenance["runtime"],
        }
        # Keep architecture/driver provenance per epoch; the optimizer and RNG snapshots can
        # migrate between CUDA hosts. Reject backend and software-policy changes on resume.
        recipe_id = dict(
            identity,
            runtime={k: v for k, v in provenance["runtime"].items() if k != "device"},
            device_type=device.type,
        )
        identity["fingerprint"] = ce._digest(recipe_id)
        metrics = run / "metrics.json"
        if metrics.is_file() and not args.prepare_only:
            saved = read_json(metrics)
            if (
                saved["fingerprint"] != identity["fingerprint"]
                or saved["weights_sha256"] != file_sha(run / "weights.pt")
                or saved["val_predictions_sha256"]
                != file_sha(run / "val_predictions.json")
            ):
                raise ValueError(
                    "Completed cell differs from the requested inputs or weights"
                )
            publish_progress(run, saved["history"], PATIENCE)
            return "complete"
        state = {}
        if (run / "resume.pt").exists():
            state = torch.load(run / "resume.pt", map_location="cpu", weights_only=True)
            if state["fingerprint"] != identity["fingerprint"]:
                raise ValueError("Incompatible advanced KD checkpoint")
        targets = b1.verified_targets(rows, keys)
        local = None
        if spec["sdd"]["enabled"]:
            local = open_local_cache(
                LOCAL,
                rows["train"],
                manifest_sha256=MANIFEST_SHA,
                taxonomy_path=ROSTER,
                global_cache=kd.DEFAULT_TEACHER_CACHE,
                scales=spec["sdd"]["scales"],
            )
        images = {
            s: data.pixels_at_size(rows[s], size, args.scratch / "pixels")
            for s in ("train", "val")
        }
        labels = {s: torch.tensor([r["class_index"] for r in rows[s]]) for s in images}
        model = b1.build_student(len(keys), args.seed, device, checkpointing)
        if args.prepare_only:
            probe_cache(
                model, images, args.scratch, feature_key, spec["sdd"]["enabled"], device
            )
            return "prepared"
        write_json(run / "recipe.json", identity)
        return fit(
            args,
            run,
            model,
            FactorialLoss(config).to(device),
            config,
            images,
            labels,
            keys,
            rows,
            targets,
            local,
            feature_key,
            identity,
            device,
            state,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, required=True)
    parser.add_argument("--mask", required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--scratch", type=Path, default=b1.DEFAULT_SCRATCH)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--phase", choices=("all", *PHASES), default="all")
    parser.add_argument("--max-epochs", type=int)
    parser.add_argument("--prepare-only", action="store_true")
    print(execute(parser.parse_args()), flush=True)


if __name__ == "__main__":
    main()

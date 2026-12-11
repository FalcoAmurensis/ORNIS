"""Post-selection evaluation and student-only export for the expanded BirdCam rosters."""

import shutil
import tempfile
from pathlib import Path
from urllib.parse import urlsplit

import numpy as np
import torch
from audit_detector_crop import paired
from bird_classification_metrics import classification_metrics
from check_external_birds import LEDGER, RESEARCH, session
from evaluate_bird_diagnostics import representation_metrics
from evaluate_birdtrace_kd import LEDGER_SHA
from evaluate_crop_retraining import score
from PIL import Image
from plot_baseline_epochs import plt
from summarize_birdtrace_kd import grouped_macro_f1
from torchvision.models import mobilenet_v2
from train_baseline import PREPROCESS, ROOT, FramePredictor, digest, prepare, read_rgb
from train_birdtrace_kd import ARMS, LOCK, atomic_json, read, run_chunks, write_json


def external_examples(rows, keys):
    """Use the reviewed external photos only after checking against this run's inputs."""
    if digest(LEDGER.read_bytes()) != LEDGER_SHA:
        raise ValueError("External review ledger has changed")

    def canonical(url):
        u = urlsplit(url or "")
        return u.netloc.lower().removeprefix("www."), u.path.rstrip("/")

    hashes, phashes, urls, sessions = set(), set(), set(), set()
    phash_coverage = 0
    for row in rows:
        hashes.update([row["sha256"], row.get("source_sha256")])
        phash = row.get("source_phash", row.get("phash"))
        if phash:
            phashes.add(int(phash, 16))
            phash_coverage += 1
        for field in ("photo_page", "source_page", "media_url"):
            if row.get(field):
                urls.add(canonical(row[field]))
        if row.get("photographer") and row.get("observed_on"):
            sessions.add(session(row["photographer"], row["observed_on"][:10]))
    selected, pixels = [], []
    for r in read(LEDGER)["records"]:
        if r["exclusion"] or r["training_label"] not in keys:
            continue
        author_date = session(r["author"], r["date"])
        if (
            r["sha"] in hashes
            or author_date in sessions
            or ({canonical(r["source"]), canonical(r["url"])} & urls)
            or any((int(r["phash"], 16) ^ other).bit_count() <= 4 for other in phashes)
        ):
            continue
        raw = (RESEARCH / r["path"]).read_bytes()
        if digest(raw) != r["sha"]:
            raise ValueError(f"External photo hash mismatch: {r['path']}")
        selected.append(
            {
                "photo_id": r["path"],
                "group_id": "/".join(author_date),
                "training_label": r["training_label"],
                "class_index": keys.index(r["training_label"]),
                "sha256": r["sha"],
                "publisher": r["publisher"],
                "source": r["source"],
            }
        )
        pixels.append(read_rgb(raw, PREPROCESS))
    return (
        selected,
        torch.stack(pixels) if pixels else None,
        {
            "compared_manifest_rows": len(rows),
            "source_phash_coverage": phash_coverage,
            "unique_known_author_dates": len(sessions),
            "eligible": len(selected),
        },
    )


@torch.inference_mode()
def export_student(args, selection, classes, rows, pixels):
    tag = selection["validation_selected_kd"]
    entry = next(c for c in selection["candidates"] if c["variant"] == tag)
    source = args.output / entry["weights"]
    dest = args.output / "selected-kd-model"
    if digest(source.read_bytes()) != entry["weights_sha256"]:
        raise ValueError("Selected checkpoint integrity failure")
    if dest.exists():
        existing = read(dest / "model.json")
        if (
            existing["manifest_sha256"] != selection["manifest_sha256"]
            or existing["classes"] != classes
            or existing["variant"] != tag
            or digest((dest / "weights.pt").read_bytes()) != entry["weights_sha256"]
            or digest((dest / "model.torchscript.pt").read_bytes())
            != existing["torchscript_sha256"]
        ):
            raise ValueError("Existing student package differs from selection")
        return
    net = mobilenet_v2(weights=None, num_classes=len(classes)).cpu().eval()
    net.load_state_dict(torch.load(source, map_location="cpu", weights_only=True))
    n = min(len(pixels), 5)
    ids = np.linspace(0, len(pixels) - 1, num=n, dtype=int).tolist()
    x = prepare(pixels[ids], "cpu")
    expected = net(x)
    with tempfile.TemporaryDirectory(dir=args.output) as tmp:
        stage = Path(tmp) / "package"
        stage.mkdir()
        trace = stage / "model.torchscript.pt"
        torch.jit.trace(net, x[:1]).save(str(trace))
        actual = torch.jit.load(str(trace)).eval()(x)
        torch.testing.assert_close(actual, expected)
        sha = digest(trace.read_bytes())
        shutil.copyfile(source, stage / "weights.pt")
        write_json(
            stage / "model.json",
            {
                "architecture": "torchvision.mobilenet_v2",
                "task": "closed_set_species_only",
                "classes": classes,
                "preprocessing": PREPROCESS,
                "output": "logits",
                "manifest_sha256": selection["manifest_sha256"],
                "weights_sha256": entry["weights_sha256"],
                "torchscript_sha256": sha,
                "variant": tag,
                "private_noncommercial": True,
                "teacher_source": "https://huggingface.co/warden123/BirdTrace-FastViT-MA36-10K",
            },
        )
        # Match the established deployment detector and crop policy; raw mode accepts a single crop.
        base = ROOT / read(LOCK)["model_package"]
        pipeline = read(base / "frame-pipeline.json")
        write_json(
            stage / "frame-pipeline.json", {**pipeline, "torchscript_sha256": sha}
        )
        predictor = FramePredictor(stage, detector="raw", device="cpu")
        tops = []
        for i in ids:
            with Image.open(args.image_root / rows[i]["relative_path"]) as im:
                tops.append(predictor.predict_frame(im, topk=1)[0]["index"])
        if tops != expected.argmax(1).tolist() or expected.shape != (n, len(classes)):
            raise ValueError("Student replay through FramePredictor failed")
        write_json(
            stage / "verification.json",
            {
                "validation_photo_ids": [rows[i]["photo_id"] for i in ids],
                "native_vs_torchscript_max_abs": (actual - expected).abs().max().item(),
                "frame_predictor_top1_indices": tops,
                "class_count": len(classes),
                "total_parameters": sum(p.numel() for p in net.parameters()),
            },
        )
        stage.rename(dest)


def plot_comparison(output, metrics, selection):
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), layout="constrained")
    chosen = selection["validation_selected_kd"]
    val_n, test_n = metrics["KD00"]["val"]["n"], metrics["KD00"]["test"]["n"]
    for tag in ARMS:
        info = read(output / tag / "metrics.json")
        ft = [r for r in info["history"] if r["stage"] == "full-uniform"]
        axes[0].plot([r["epoch"] for r in ft], [r["macro_f1"] for r in ft], label=tag)
    axes[0].set(
        title=f"Validation ({val_n:,} photos)",
        xlabel="Fine-tuning epoch",
        ylabel="Macro-F1",
    )
    axes[0].legend(frameon=False)
    x = np.arange(len(ARMS))
    for offset, (label, metric) in zip(
        (-0.19, 0.19), (("Top-1", "accuracy"), ("Macro-F1", "macro_f1")), strict=True
    ):
        bars = axes[1].bar(
            x + offset,
            [metrics[t]["test"][metric] for t in ARMS],
            width=0.36,
            label=label,
        )
        axes[1].bar_label(bars, fmt="%.3f", fontsize=8, padding=2)
    axes[1].set(title=f"Fixed test ({test_n:,} photos)", ylabel="Score", ylim=(0, 1.08))
    axes[1].set_xticks(x, [tag + ("*" if tag == chosen else "") for tag in ARMS])
    axes[1].legend(frameon=False)
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(output / "kd-comparison.png", dpi=160)
    plt.close(fig)


@torch.inference_mode()
def evaluate_selection(args, rows, images, labels, caches, classes, selection):
    from expanded_field_inputs import field_crops

    classes = [{k: r[k] for k in ("index", "key", "ko")} for r in classes]
    keys = [r["key"] for r in classes]
    output = args.output / "postselection"
    output.mkdir(exist_ok=True)
    ext, pixels, overlap = external_examples(
        [r for rs in rows.values() for r in rs], keys
    )
    query_rows = {s: rows[s] for s in ("val", "test")}
    queries = {s: images[s] for s in query_rows}
    detected, field_rows, detection = field_crops(rows["test"], args.image_root, output)
    if field_rows:
        query_rows["field_detected"] = field_rows
        queries["field_detected"] = detected
    if ext:
        query_rows["external"] = ext
        queries["external"] = pixels
    scored = {
        s: [
            {
                "photo_id": r["photo_id"],
                "group_id": r["group_id"],
                "sha256": r["sha256"],
                "true_label": r["training_label"],
            }
            for r in rs
        ]
        for s, rs in query_rows.items()
    }
    arms = {}
    for item in selection["candidates"]:
        tag = item["variant"]
        weights = args.output / item["weights"]
        if digest(weights.read_bytes()) != item["weights_sha256"]:
            raise ValueError(f"Selected weights hash mismatch for {tag}")
        model = mobilenet_v2(weights=None, num_classes=len(keys)).to(args.device).eval()
        model.load_state_dict(
            torch.load(weights, map_location="cpu", weights_only=True)
        )
        refs = run_chunks(model.features, images["train"], args.device, features=True)
        arms[tag] = {}
        for s, q in queries.items():
            features = run_chunks(model.features, q, args.device, features=True)
            logits = torch.cat(
                [model.classifier(f.to(args.device)).cpu() for f in features.split(32)]
            )
            truth = np.asarray([r["class_index"] for r in query_rows[s]])
            result = classification_metrics(logits.numpy(), truth)
            result.update(
                representation_metrics(
                    refs, labels["train"], features.numpy(), truth, device=args.device
                )
            )
            arms[tag][s] = result
            for row, idx in zip(scored[s], logits.argmax(1).tolist(), strict=True):
                row[tag] = keys[idx]
            np.savez_compressed(
                output / f"{tag}-{s}.npz",
                photo_id=[r["photo_id"] for r in query_rows[s]],
                class_order=keys,
                labels=truth,
                logits=logits.numpy(),
                features=features.numpy(),
            )
        field = {r["photo_id"]: r[tag] for r in scored.get("field_detected", [])}
        for r in scored["test"]:
            r[tag + "_field"] = field.get(r["photo_id"])
        arms[tag]["field_strict"] = score(scored["test"], keys, tag + "_field")
        print(f"Evaluated {tag} on selected checkpoint", flush=True)
    pairs = {}
    for s in ("val", "test"):
        group_f1 = grouped_macro_f1(scored[s], keys)
        pairs[s] = {
            t: {**paired(scored[s], "KD00", t), **group_f1[t]} for t in ARMS[1:]
        }
    field_f1 = grouped_macro_f1(scored["test"], keys, suffix="_field")
    pairs["field_strict"] = {
        t: {**paired(scored["test"], "KD00_field", t + "_field"), **field_f1[t]}
        for t in ARMS[1:]
    }
    teacher_val = classification_metrics(
        caches["val"].logits[:, 0], labels["val"].numpy()
    )
    atomic_json(output / "predictions.json", scored)
    atomic_json(
        output / "metrics.json",
        {
            "manifest_sha256": selection["manifest_sha256"],
            "run_fingerprint": selection["run_fingerprint"],
            "class_order": keys,
            "selection": selection["variant"],
            "validation_selected_kd": selection["validation_selected_kd"],
            "arms": arms,
            "teacher_validation": teacher_val,
            "field_detector": detection,
            "paired_vs_KD00": pairs,
            "external_overlap": overlap,
            "external_records": ext,
            "external_input": "original photo",
            "test_input": "dataset image/crop",
        },
    )
    plot_comparison(args.output, arms, selection)
    export_student(args, selection, classes, rows["val"], images["val"])

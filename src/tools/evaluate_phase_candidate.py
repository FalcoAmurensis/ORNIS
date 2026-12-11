"""Compare a validation-selected MobileNetV2 with the fixed Phase 1 classifier."""

import argparse
import json
import shutil
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from audit_confusion import draw, select_korean_font
from audit_detector_crop import DATA, decode, expand, letterbox, paired
from evaluate_crop_retraining import DERIVED, OUT, read_offline, score, test_rows
from torchvision.models import mobilenet_v2
from train_baseline import BATCH_SIZE, WEIGHTS, digest, prepare, write_json

BOX_RECORDS_SHA = "47fb02c57317ff1725f7049f1e06d53ddcc87746956e730e9ab450e6cc7568e0"


def load_net(path, sha, classes, device):
    if digest(path.read_bytes()) != sha:
        raise ValueError(f"Checkpoint hash mismatch: {path}")
    net = mobilenet_v2(weights=None, num_classes=len(classes))
    net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return net.eval().to(device)


@torch.inference_mode()
def compare(selection, output, device, export_package=False, variant=None):
    if output.exists():
        raise FileExistsError(output)
    saved = json.loads(selection.read_bytes())
    if variant is not None:
        matched = [r for r in saved["candidates"] if r["variant"] == variant]
        if len(matched) != 1:
            raise ValueError(f"Missing or duplicated pre-specified variant: {variant}")
        saved = {**saved, **matched[0], "comparison": "pre-specified variant"}
    package = DERIVED / "model-v0-supplement"
    reference = json.loads((package / "model.json").read_bytes())
    classes = reference["classes"]
    keys = [c["key"] for c in classes]
    original_meta = json.loads((DATA / "model/model.json").read_bytes())
    originals = test_rows(
        DATA / "dataset/manifest.jsonl", original_meta["manifest_sha256"]
    )
    offline = test_rows(
        DERIVED / "supplement-v0/manifest-with-v0.jsonl", reference["manifest_sha256"]
    )
    box_data = (OUT / "predictions.json").read_bytes()
    if digest(box_data) != BOX_RECORDS_SHA:
        raise ValueError("Pinned Phase 1 detector output changed")
    known = json.loads(box_data)
    if (
        set(originals) != set(offline)
        or set(originals) != {r["photo_id"] for r in known}
        or len(known) != len(originals)
    ):
        raise ValueError("Phase 1 holdout membership mismatch")
    nets = {
        "baseline": load_net(
            package / "weights.pt", reference["weights_sha256"], classes, device
        ),
        "candidate": load_net(
            selection.parent / saved["weights"],
            saved["weights_sha256"],
            classes,
            device,
        ),
    }

    center = WEIGHTS.transforms()

    def pixels(row):
        pid = row["photo_id"]
        source, derived = originals[pid], offline[pid]
        if not (
            source["sha256"] == derived["source_sha256"] == row["sha256"]
            and source["group_id"] == derived["group_id"] == row["group_id"]
            and source["training_label"]
            == derived["training_label"]
            == row["true_label"]
            and derived["sha256"] == row["offline_sha256"]
        ):
            raise ValueError(f"Photo identity mismatch: {pid}")
        rgb = decode(source)
        if row["v0_boxes"]:
            box = expand(row["v0_boxes"][0]["xyxy"], rgb.size)
            field = prepare(letterbox(rgb.crop(box)).unsqueeze(0), "cpu")[0]
        else:
            # Mirror the Phase 1 batch shapes. Strict scoring discards these logits.
            field = center(rgb)
        return read_offline(derived), field

    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    rows = []
    with ThreadPoolExecutor(max_workers=4) as pool:
        for start in range(0, len(known), BATCH_SIZE):
            batch = known[start : start + BATCH_SIZE]
            inputs = list(pool.map(pixels, batch))
            entries = [
                {
                    **{k: r[k] for k in ("photo_id", "group_id", "true_label")},
                    "baseline_field": None,
                    "candidate_field": None,
                }
                for r in batch
            ]
            offline_batch, field_batch = zip(*inputs, strict=True)
            for policy, tensor in (
                ("offline", prepare(torch.stack(offline_batch), device)),
                ("field", torch.stack(field_batch).to(device)),
            ):
                for model, net in nets.items():
                    preds = net(tensor).argmax(1).tolist()
                    for r, entry, label in zip(batch, entries, preds, strict=True):
                        if policy == "offline" or r["v0_boxes"]:
                            entry[f"{model}_{policy}"] = keys[label]
            for r, entry in zip(batch, entries, strict=True):
                if (
                    entry["baseline_offline"] != r["retrained_offline"]
                    or entry["baseline_field"] != r["retrained_v0"]
                ):
                    raise ValueError(
                        f"Phase 1 Top-1 replay mismatch on {device}, photo {r['photo_id']}: "
                        f"offline {entry['baseline_offline']} vs {r['retrained_offline']}, "
                        f"field {entry['baseline_field']} vs {r['retrained_v0']}. "
                        "Reproduce the pinned CUDA evaluation before reporting results."
                    )
            rows.extend(entries)
    result = {}
    for name, policy, subset in (
        ("offline", "offline", rows),
        ("field", "field", rows),
        ("detected", "field", [r for r in rows if r["baseline_field"] is not None]),
    ):
        result[name] = {m: score(subset, keys, f"{m}_{policy}") for m in nets}
        result[name]["paired"] = paired(
            subset, f"baseline_{policy}", f"candidate_{policy}"
        )
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / "evaluation"
        stage.mkdir()
        write_json(stage / "predictions.json", rows)
        write_json(
            stage / "results.json",
            {
                "selection": saved,
                "classes": classes,
                "baseline_weights_sha256": reference["weights_sha256"],
                "box_records_sha256": BOX_RECORDS_SHA,
                "baseline_replay_matches": len(rows),
                "policies": result,
            },
        )
        select_korean_font()
        for policy, title in (
            ("offline", "데이터셋 크롭"),
            ("field", "운영 탐지 · 미검출 포함"),
        ):
            matrix = np.array(result[policy]["candidate"]["confusion"])
            if policy == "offline":
                matrix = matrix[:, :-1]
            draw(
                matrix,
                [c["ko"] for c in classes],
                f"{saved['variant']} · {title}",
                stage / f"confusion-{policy}.png",
                include_misses=policy == "field",
            )
        if export_package:
            export_dir = stage / "model"
            export_dir.mkdir()
            path = export_dir / "model.torchscript.pt"
            model = nets["candidate"].cpu().eval()
            example = torch.zeros(1, 3, 224, 224)
            torch.jit.trace(model, example).save(str(path))
            replay = torch.jit.load(str(path)).eval()
            # Verify the saved trace on real pixel values and a non-singleton batch.
            sample = torch.stack(
                [read_offline(offline[r["photo_id"]]) for r in known[:8]]
            )
            normalized = prepare(sample, "cpu")
            torch.testing.assert_close(replay(normalized), model(normalized))
            trace_sha = digest(path.read_bytes())
            shutil.copyfile(
                selection.parent / saved["weights"], export_dir / "weights.pt"
            )
            write_json(
                export_dir / "model.json",
                {
                    **reference,
                    "manifest_sha256": saved["manifest_sha256"],
                    "weights_sha256": saved["weights_sha256"],
                    "torchscript_sha256": trace_sha,
                },
            )
            frame_config = json.loads((package / "frame-pipeline.json").read_bytes())
            write_json(
                export_dir / "frame-pipeline.json",
                {**frame_config, "torchscript_sha256": trace_sha},
            )
        stage.rename(output)
    print({p: r["candidate"]["correct"] for p, r in result.items()}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selection", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--export-package", action="store_true")
    parser.add_argument(
        "--variant",
        help="Evaluate a pre-specified branch at its validation-selected epoch",
    )
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    args = parser.parse_args()
    compare(args.selection, args.output, args.device, args.export_package, args.variant)

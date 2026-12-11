"""Run the locked 50-species CE backbone comparison on a single training device."""

from study_documents import study_document


import argparse
import hashlib
import json
import os
import platform
import tempfile
from pathlib import Path

from ce_backbone_b3 import BACKBONE as B3
from ce_backbone_b3 import WEIGHTS_SHA256 as B3_SHA
from ce_backbone_b3 import WEIGHTS_URL as B3_URL

ROOT = Path(__file__).resolve().parents[2]
STUDY = ROOT / "bird_baseline/experiments/expansion-50-ce-backbones"
MANIFEST = ROOT / "bird_baseline/expansion-50/manifest.jsonl"
WEIGHTS = ROOT / "workspace/torch-cache/checkpoints"
SEEDS = (42, 43, 44)
INITIAL = {
    "mobilenet_v2": (
        "mobilenet_v2-7ebf99e0.pth",
        "7ebf99e03e254b273379b23edca7ec0da9f48273b23a332b93c1c99d49e86e8f",
    ),
    "efficientnet_b0": (
        "efficientnet_b0_rwightman-7f5810bc.pth",
        "7f5810bc96def8f7552d5b7e68d53c4786f81167d28291b21c0d90e1fca14934",
    ),
    "efficientnet_b2": (
        "efficientnet_b2_rwightman-c35c1473.pth",
        "c35c147384e385a5bab5a8eabdabbe5a3df0487ee4a554108626ae474a5bf755",
    ),
    "convnext_tiny": (
        "convnext_tiny-983f1562.pth",
        "983f1562536e84ff750a1576fb08e54de751dbf2e17c0d8a4a13704341fdcd3d",
    ),
}
EXPANDED = ("mobilenet_v2", "efficientnet_b0", "efficientnet_b2", B3, "convnext_tiny")
EXTENSION = "study-15.json"
B3_FILE = B3_URL.rsplit("/", 1)[-1]


def sha(path):
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(2**20), b""):
            result.update(chunk)
    return result.hexdigest()


def write_json(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(
        json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf8"
    )
    tmp.replace(path)


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def cells(backbones=INITIAL):
    for seed in SEEDS:
        for backbone in backbones:
            yield backbone, seed, f"runs/{backbone}_seed{seed}"


def assert_or_write(path, payload):
    if path.exists():
        if read(path) != payload:
            raise ValueError(
                f"Study identity differs from {path}. Use a distinct study directory."
            )
    else:
        write_json(path, payload)


def recipe(keys, device):
    import torch
    import torchvision
    from train_baseline import PREPROCESS

    files = {}
    for backbone, (name, expected) in INITIAL.items():
        path = WEIGHTS / name
        if not path.exists():
            raise FileNotFoundError(
                f"Fetch https://download.pytorch.org/models/{name} to {path}"
            )
        if sha(path) != expected:
            raise ValueError(f"Unexpected initialization for {backbone}: {path}")
        files[backbone] = {
            "file": name,
            "sha256": expected,
            "url": f"https://download.pytorch.org/models/{name}",
            "weights_enum": "IMAGENET1K_V2"
            if backbone == "mobilenet_v2"
            else "IMAGENET1K_V1",
        }
    return {
        "manifest_sha256": sha(MANIFEST),
        "class_order": keys,
        "preprocess": PREPROCESS,
        "training_files": {
            name: sha(ROOT / "src/tools" / name)
            for name in (
                "ce_backbone_train.py",
                "ce_backbone_data.py",
                "train_baseline.py",
            )
        },
        "seeds": list(SEEDS),
        "initializations": files,
        "device": torch.cuda.get_device_name(device)
        if device.type == "cuda"
        else str(device),
        "python": platform.python_version(),
        "torch": str(torch.__version__),
        "torchvision": str(torchvision.__version__),
        "counts": {"train": 60000, "val": 4455, "test": 4451},
        "optimizer": "AdamW",
        "loss": "cross_entropy",
        "batch_size": 32,
        "weight_decay": 0.01,
        "head_dropout": 0.2,
        "probe_epochs": 24,
        "probe_lr": 0.003,
        "ft_epochs": 30,
        "ft_backbone_lr": 3e-5,
        "ft_head_lr": 3e-4,
        "patience": 5,
        "selection": "highest validation macro-F1, then lowest validation cross entropy",
        "primary": "test top-1 difference vs same-seed mobilenet_v2",
        "group_bootstrap_draws": 10000,
    }


def extended_spec(study, base):
    """Add three cells without changing the identity of any original training run."""
    if sha(WEIGHTS / B3_FILE) != B3_SHA:
        raise ValueError("Unexpected EfficientNet-B3 initialization")
    initial = dict(base["initializations"])
    initial[B3] = {
        "file": B3_FILE,
        "sha256": B3_SHA,
        "url": B3_URL,
        "weights_enum": "IMAGENET1K_V1",
    }
    spec = {
        **base,
        "base_study_sha256": sha(study / "study.json"),
        "backbones": list(EXPANDED),
        "initializations": initial,
        "b3_registry_sha256": sha(ROOT / "src/tools/ce_backbone_b3.py"),
    }
    assert_or_write(study / EXTENSION, spec)
    return spec


def freeze(study, spec):
    entries = []
    base_sha = sha(study / "study.json")
    expanded = (study / EXTENSION).is_file()
    definition = EXTENSION if expanded else "study.json"
    selection = "selection-15.json" if expanded else "selection.json"
    fingerprint = sha(study / definition)
    if expanded and (
        spec != read(study / definition) or spec["base_study_sha256"] != base_sha
    ):
        raise ValueError("Extended study must reference the original CE recipe")
    for backbone, seed, folder in cells(EXPANDED if expanded else INITIAL):
        run = study / folder
        path = run / "metrics.json"
        if not path.is_file():
            raise ValueError(f"Selection incomplete: {folder}")
        metrics = read(path)
        if (metrics["backbone"], metrics["seed"], metrics["class_order"]) != (
            backbone,
            seed,
            spec["class_order"],
        ):
            raise ValueError(f"Unexpected training identity: {path}")
        run_sha = fingerprint if backbone == B3 else base_sha
        if metrics.get("study_fingerprint") != run_sha:
            raise ValueError(f"Run is from a different study: {path}")
        checkpoint = run / "weights.pt"
        if sha(checkpoint) != metrics["weights_sha256"]:
            raise ValueError(f"Checkpoint hash mismatch: {checkpoint}")
        entries.append(
            {
                "backbone": backbone,
                "seed": seed,
                "run_dir": folder,
                "weights": "weights.pt",
                "weights_sha256": metrics["weights_sha256"],
                "metrics_sha256": sha(path),
                "selected_epoch": metrics["selected_epoch"],
            }
        )
        if expanded:
            entries[-1]["study_fingerprint"] = run_sha
    frozen = {
        "study_sha256": fingerprint,
        "manifest_sha256": spec["manifest_sha256"],
        "class_order": spec["class_order"],
        "runs": entries,
    }
    if expanded:
        frozen.update(
            study_file=definition,
            selection_file=selection,
            backbones=list(EXPANDED),
            base_study_sha256=base_sha,
        )
    assert_or_write(study / selection, frozen)
    return frozen


def status(study):
    runs = []
    expanded = (study / EXTENSION).is_file()
    for backbone, seed, folder in cells(EXPANDED if expanded else INITIAL):
        run = study / folder
        metrics = run / "metrics.json"
        progress = run / "progress.json"
        if metrics.exists():
            state = {"selected": read(metrics)["selected_epoch"]}
        elif progress.exists():
            state = read(progress)
        else:
            state = {"status": "pending"}
        runs.append({"backbone": backbone, "seed": seed, **state})
    return {
        "progress": read(study / "progress.json")
        if (study / "progress.json").exists()
        else {},
        "runs": runs,
        "selection_frozen": (
            study / ("selection-15.json" if expanded else "selection.json")
        ).exists(),
        "report": str(study_document(study / "evaluation/report.md"))
        if study_document(study / "evaluation/report.md").exists()
        else None,
    }


def execute(action, study, scratch, device_name, selected=None, include_b3=False):
    import torch
    from ce_backbone_data import cached_pixels, locked_rows, verify_archived_kd00
    from ce_backbone_train import build_model, smoke_batch, train_run

    device = torch.device(device_name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("The requested CUDA training runtime is unavailable")
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True
    torch.set_num_threads(4)
    keys, rows = locked_rows()
    spec = recipe(keys, device)
    assert_or_write(study / "study.json", spec)
    base_sha = sha(study / "study.json")
    expanded = include_b3 or (study / EXTENSION).exists()
    if expanded:
        from ce_backbone_b3 import register_b3

        register_b3()
        spec = extended_spec(study, spec)
    fingerprint = sha(study / EXTENSION) if expanded else base_sha
    if action == "extend-b3":
        print(
            f"Registered {len(EXPANDED) * len(SEEDS)} CE training cells: {study / EXTENSION}",
            flush=True,
        )
        return
    backbones = EXPANDED if expanded else tuple(INITIAL)
    if action in ("preflight", "run", "train"):
        val = cached_pixels(rows["val"], ROOT, scratch / "pixels")
        print(
            "Verifying archived KD00 predictions on all validation photos", flush=True
        )
        parity = verify_archived_kd00(rows["val"], val, keys, device)
        write_json(study / "archive-parity.json", parity)
        n = 32
        labels = torch.tensor([r["class_index"] for r in rows["val"][:n]])
        checks = {}
        for backbone in backbones:
            name = spec["initializations"][backbone]["file"]
            print(f"Real-input smoke: {backbone}", flush=True)
            checks[backbone] = smoke_batch(
                backbone, len(keys), WEIGHTS / name, val[:n], labels, device=device
            )
        write_json(study / ("smoke-15.json" if expanded else "smoke.json"), checks)
        if action == "preflight":
            return
        images = {
            "val": val,
            "train": cached_pixels(rows["train"], ROOT, scratch / "pixels"),
        }
        train_rows = {s: rows[s] for s in ("train", "val")}
        queue = list(cells(backbones))
        last = study / "progress.json"
        if last.exists():
            previous = read(last)
            active = (previous.get("backbone"), previous.get("seed"))
            if previous.get("stage") == "training":
                queue.sort(key=lambda cell: cell[:2] != active)
        for backbone, seed, folder in queue:
            if selected is not None and selected != (backbone, seed):
                continue
            if not (study / folder / "metrics.json").is_file():
                print(f"Training {backbone}, seed {seed}", flush=True)
                write_json(
                    study / "progress.json",
                    {"stage": "training", "backbone": backbone, "seed": seed},
                )
            train_run(
                backbone=backbone,
                seed=seed,
                rows=train_rows,
                keys=keys,
                image_root=ROOT,
                output=study / folder,
                weights_path=WEIGHTS / spec["initializations"][backbone]["file"],
                device=device,
                images=images,
                cache_dir=scratch / "features",
                fingerprint=fingerprint if backbone == B3 else base_sha,
            )
        del images, val
        if device.type == "cuda":
            torch.cuda.empty_cache()
        if action == "train":
            return
    frozen = freeze(study, spec)
    from ce_backbone_analysis import evaluate_study

    def load_model(entry):
        model = build_model(entry["backbone"], len(keys), seed=entry["seed"])
        weights = torch.load(
            study / entry["run_dir"] / entry["weights"],
            map_location="cpu",
            weights_only=True,
        )
        model.load_state_dict(weights, strict=True)
        return model.to(device).eval()

    write_json(
        study / "progress.json",
        {"stage": "evaluation", "checkpoints": len(frozen["runs"])},
    )
    evaluate_study(study, MANIFEST, ROOT, frozen, load_model, device, batch_size=32)
    write_json(
        study / "progress.json",
        {"stage": "complete", "checkpoints": len(frozen["runs"])},
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "action",
        choices=("preflight", "run", "train", "evaluate", "status", "extend-b3"),
    )
    parser.add_argument("--backbone", choices=EXPANDED)
    parser.add_argument(
        "--include-b3",
        action="store_true",
        help="Add EfficientNet-B3 at all three seeds",
    )
    parser.add_argument("--seed", choices=SEEDS, type=int)
    parser.add_argument("--study", type=Path, default=STUDY)
    parser.add_argument(
        "--scratch",
        type=Path,
        default=Path(tempfile.gettempdir()) / "birdcam-ce-backbones-50",
    )
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    selected = None
    if args.action == "train":
        if args.backbone is None or args.seed is None:
            parser.error("train requires both --backbone and --seed")
        selected = (args.backbone, args.seed)
    elif args.backbone is not None or args.seed is not None:
        parser.error("--backbone and --seed are available only with train")
    study = args.study.resolve()
    if args.action == "status":
        print(json.dumps(status(study), indent=2, ensure_ascii=False))
        return
    from filelock import FileLock

    study.mkdir(exist_ok=True, parents=True)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    with FileLock(study / ".study.lock", timeout=0):
        execute(
            args.action,
            study,
            args.scratch.resolve(),
            args.device,
            selected,
            args.include_b3 or args.action == "extend-b3" or args.backbone == B3,
        )


if __name__ == "__main__":
    main()

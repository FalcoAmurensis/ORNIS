"""Frozen 50-class BioCLIP 2 comparison. Run from the BirdCam WSL evaluation environment."""

import argparse
import ast
import csv
import hashlib
import json
import os
import platform
import subprocess
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path

import numpy as np
from birdtrace_kd_cache import OFFICIAL_SHA, PACKAGE, ROOT, sha

ASSETS = ROOT / "workspace/models/bioclip2-comparison"
STUDY = ROOT / "bird_baseline/experiments/b1-kd-resolution-factorial"
MANIFEST = ROOT / "bird_baseline/expansion-50/manifest.jsonl"
MANIFEST_SHA = "03540ab9b01f9e2efc2c404facd33e0cd4b27add3f48e9963dba8d127599c5b7"
ROSTER = ROOT / "configs/species-50.json"
ROSTER_SHA = "18142ad46f41f43c6c6ba1bc0ac48bcd4ad26a58703f4859cd6653311d8763a3"
REVISION = "2957b322090f9cb17ae72c71981c7218a28d81e0"
HASHES = {
    "bioclip2_int8.onnx": "18cc1f73af2ce3fa3dd34a3b7a104cb2c5d9d45d95f2613cc9624368b514dfae",
    "bioclip2_ebird_names.json": "2e346b2105c463bfa119ec6dd98591c8a1f2ab719ea62df417bd574cba205f92",
    "bioclip2_ebird_text.npy": "a7fe1e93a5bb0994009adc3076fe8521f530c37a85339ced3c5e52e237d6339b",
    "open_clip_model.safetensors": "b7b2bf6fbc95799e42630e394cf95803892ab447c1a8ab629dbc82fbeaf7dfef",
    "open_clip_config.json": "1bf947e96e943fe50efd5c3e26c37f843a2fa3c358967719a68c8a6d17ce68c8",
    "classifier.py": "d38283731644ca791ee152f0d7a8f8a7fb44449f414ed3f495f61df89dfd6403",
}
FP, INT, TEACHER, KD = (
    "BioCLIP2-FP32",
    "BioCLIP2-INT8",
    "BirdTrace-384",
    "B1-384-KD01-s42",
)
CE = ("B1-224-KD00-s42", "B1-384-KD00-s42")
MODELS = (FP, INT, TEACHER, KD)
MEAN = np.array([0.48145466, 0.4578275, 0.40821073], np.float32)
STD = np.array([0.26862954, 0.26130258, 0.27577711], np.float32)


def read(path):
    return json.loads(path.read_bytes())


def save(path, obj):
    path.write_text(
        json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8"
    )


def check(path, digest):
    if sha(path) != digest:
        raise ValueError(f"SHA-256 mismatch: {path}")


def table(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def to_input(bgr):
    import cv2

    h, w = bgr.shape[:2]
    scale = 224 / min(h, w)
    enlarged = cv2.resize(
        bgr,
        (max(224, round(w * scale)), max(224, round(h * scale))),
        interpolation=cv2.INTER_CUBIC,
    )
    y, x = ((v - 224) // 2 for v in enlarged.shape[:2])
    rgb = (
        cv2.cvtColor(enlarged[y : y + 224, x : x + 224], cv2.COLOR_BGR2RGB).astype(
            np.float32
        )
        / 255
    )
    return np.ascontiguousarray(((rgb - MEAN) / STD).transpose(2, 0, 1)[None])


def verify_transform():
    # Execute only the pinned reference function, independent of Birdbrain's app imports.
    tree = ast.parse((ASSETS / "classifier.py").read_text())
    func = next(
        n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "to_input"
    )
    constants = [
        n
        for n in tree.body
        if isinstance(n, ast.Assign)
        and getattr(n.targets[0], "id", None) in {"INPUT", "MEAN", "STD"}
    ]
    scope = {"np": np}
    check(ASSETS / "classifier.py", HASHES["classifier.py"])
    exec(compile(ast.Module(constants + [func], []), "classifier.py", "exec"), scope)  # noqa: S102
    for h, w in [(241, 319), (315, 111), (224, 224), (31, 23)]:
        pixels = np.random.default_rng(42).integers(256, size=(h, w, 3), dtype=np.uint8)
        np.testing.assert_array_equal(to_input(pixels), scope["to_input"](pixels))


def norm(x):
    x = np.asarray(x, np.float32)
    lengths = np.linalg.norm(x, axis=-1, keepdims=True)
    if not np.isfinite(lengths).all() or np.any(lengths == 0):
        raise ValueError("Invalid embedding")
    return x / lengths


def match_classes(classes, out):
    names = read(ASSETS / "bioclip2_ebird_names.json")
    embeddings = np.load(ASSETS / "bioclip2_ebird_text.npy", allow_pickle=False)
    if embeddings.shape != (len(names), 768) or len(names) != 11201:
        raise ValueError("Invalid eBird embedding dimensions")
    mapping = []
    for c in classes:
        hits = [i for i, pair in enumerate(names) if pair[0] == c["ebird_scientific"]]
        mapping.append(
            {
                "key": c["key"],
                "index": c["index"],
                "scientific": c["scientific"],
                "ebird": c["ebird_scientific"],
                "rows": hits,
                "relation": c["taxonomy_relation"],
                "common": names[hits[0]][1] if len(hits) == 1 else None,
            }
        )
    save(out / "taxonomy.json", mapping)
    if any(len(r["rows"]) != 1 for r in mapping):
        raise ValueError("Unresolved eBird mapping; see taxonomy.json")
    slots = [r["rows"][0] for r in mapping]
    if len(set(slots)) != 50:
        raise ValueError("Repeated eBird species; see taxonomy.json")
    np.save(out / "text50.npy", norm(embeddings[slots]))


def archive(name, rows, keys, out):
    folder = STUDY / "evaluation/runs" / ("birdtrace" if name == TEACHER else name)
    receipt = read(folder / "receipt.json")
    binding = receipt["binding"]
    path = folder / "test.npz"
    check(path, receipt["files"]["test.npz"])
    check(STUDY / "selection.json", binding["selection_sha256"])
    if binding["class_order"] != keys or binding["manifest_sha256"] != MANIFEST_SHA:
        raise ValueError(f"Archive provenance mismatch: {name}")
    if name == TEACHER:
        weights = PACKAGE / "model.onnx"
        check(weights, OFFICIAL_SHA)
    else:
        selected = next(
            r for r in read(STUDY / "selection.json")["runs"] if r["id"] == name
        )
        weights = ROOT / selected["weights_path"]
        if selected["weights_sha256"] != binding["weights_sha256"]:
            raise ValueError(f"Checkpoint selection mismatch: {name}")
    check(weights, binding["weights_sha256"])
    with np.load(path) as data:
        for field, expected in {
            "class_order": keys,
            "photo_id": [str(r["photo_id"]) for r in rows],
            "group_id": [r["group_id"] for r in rows],
            "labels": [r["class_index"] for r in rows],
            "input_sha256": [r["sha256"] for r in rows],
        }.items():
            np.testing.assert_array_equal(data[field], expected)
        logits = data["logits"]
    scores(out, name, rows, keys, logits)
    return {
        "weights": str(weights),
        "sha256": binding["weights_sha256"],
        "archive": str(path.relative_to(ROOT)),
        "archive_sha256": receipt["files"]["test.npz"],
    }


def scores(out, name, rows, keys, logits, cosine=None):
    from bird_classification_metrics import classification_metrics

    folder = out / name
    folder.mkdir(exist_ok=True)
    labels = np.array([r["class_index"] for r in rows])
    ids = [str(r["photo_id"]) for r in rows]
    if logits.shape != (4451, 50) or len(set(ids)) != 4451:
        raise ValueError(f"Incomplete panel: {name}")
    extra = {} if cosine is None else {"cosine": cosine}
    np.savez_compressed(
        folder / "scores.npz",
        logits=logits,
        class_order=keys,
        photo_id=ids,
        labels=labels,
        **extra,
    )
    with np.load(folder / "scores.npz") as f:
        m = classification_metrics(f["logits"], f["labels"])
        ranks = np.argsort(-f["logits"], axis=1, kind="stable")[:, :3]
    matrix = np.asarray(m["confusion"])
    np.testing.assert_array_equal(matrix.sum(axis=1), np.bincount(labels, minlength=50))
    if name in (KD, TEACHER) and m["correct"] != {KD: 4090, TEACHER: 4115}[name]:
        raise ValueError(f"Historical replay mismatch: {name}")
    table(
        folder / "predictions.csv",
        [
            {
                "photo_id": p,
                "actual": keys[y],
                "top1": keys[a],
                "top2": keys[b],
                "top3": keys[c],
            }
            for p, y, (a, b, c) in zip(ids, labels, ranks, strict=True)
        ],
    )
    table(
        folder / "confusion.csv",
        [dict(actual=k, **dict(zip(keys, row))) for k, row in zip(keys, matrix)],
    )
    save(folder / "metrics.json", m)


def bio_input(row):
    import cv2

    path = ROOT / row["relative_path"]
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != row["sha256"]:
        raise ValueError(f"Crop changed: {path}")
    return to_input(cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR))


def prepare(out, temp):
    from benchmark_ce_inference import select_photos

    for path, digest in HASHES.items():
        check(ASSETS / path, digest)
    check(MANIFEST, MANIFEST_SHA)
    check(ROSTER, ROSTER_SHA)
    verify_transform()
    classes = read(ROSTER)["classes"]
    keys = [c["key"] for c in classes]
    rows = []
    with MANIFEST.open() as f:
        for line in f:
            row = json.loads(line)
            if row["split"] == "test":
                if keys[row["class_index"]] != row["training_label"]:
                    raise ValueError("Unexpected class index")
                rows.append(
                    {
                        k: row[k]
                        for k in (
                            "class_index",
                            "photo_id",
                            "group_id",
                            "sha256",
                            "relative_path",
                        )
                    }
                )
    match_classes(classes, out)
    sources = {n: archive(n, rows, keys, out) for n in (TEACHER, KD, *CE)}
    save(
        out / "inputs.json",
        {
            "rows": rows,
            "keys": keys,
            "sources": sources,
            "assets": HASHES,
            "fp_revision": REVISION,
            "manifest_sha256": MANIFEST_SHA,
            "roster_sha256": ROSTER_SHA,
            "benchmark_indices": list(map(int, select_photos(rows, 50))),
        },
    )
    with (temp / "bio.f32").open("wb") as f:
        for row in rows:
            f.write(bio_input(row).tobytes())


def make_ort(weights, sample, folder):
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    opts.log_severity_level = 3
    opts.enable_profiling = True
    opts.profile_file_prefix = str(folder / "placement")
    available = ort.get_available_providers()
    providers = ["CPUExecutionProvider"]
    if "CUDAExecutionProvider" in available:
        providers.insert(
            0,
            (
                "CUDAExecutionProvider",
                {"use_tf32": "0", "cudnn_conv_algo_search": "HEURISTIC"},
            ),
        )
    error = None
    try:
        net = ort.InferenceSession(str(weights), opts, providers=providers)
        net.run(None, {net.get_inputs()[0].name: sample})
    except Exception as exc:  # noqa: BLE001 - record the provider's native error before retrying on CPU.
        error = str(exc)
        net = ort.InferenceSession(
            str(weights), opts, providers=["CPUExecutionProvider"]
        )
        net.run(None, {net.get_inputs()[0].name: sample})
    profile = Path(net.end_profiling())
    nodes = [e for e in read(profile) if e.get("args", {}).get("provider")]
    counts = Counter(e["args"]["provider"] for e in nodes)
    if not counts:
        raise ValueError("ORT profile has no node placement")
    placement = (
        "혼합"
        if len(counts) > 1
        else next(iter(counts)).replace("ExecutionProvider", "")
    )
    details = {
        "runtime": f"ORT {ort.__version__}",
        "provider": placement,
        "available": available,
        "session": net.get_providers(),
        "nodes": dict(counts),
        "fallback_error": error,
        "profile": profile.name,
    }
    input_name = net.get_inputs()[0].name
    return lambda x: net.run(None, {input_name: x})[0], details


def worker(name, out, temp):
    import resource

    info = read(out / "inputs.json")
    rows, keys = info["rows"], info["keys"]
    folder = out / name
    folder.mkdir(exist_ok=True)
    bio = name in (FP, INT)
    text = np.load(out / "text50.npy")
    slots = [c["native_index"] for c in read(ROSTER)["classes"]]
    if bio:
        transform = bio_input
        weights = ASSETS / (
            "open_clip_model.safetensors" if name == FP else "bioclip2_int8.onnx"
        )
    else:
        weights = Path(info["sources"][name]["weights"])
        if name == TEACHER:
            from birdtrace_kd_cache import decoded, rendered

            transform = lambda row: rendered([decoded(row, ROOT)], 1)
        else:
            from b1_resolution_data import decode_row
            from train_baseline import prepare as normalize_student

            transform = lambda row: normalize_student(
                decode_row(row, 384)[None], "cpu"
            ).numpy()
    machine = subprocess.run(
        [
            "nvidia-smi",
            "--query-gpu=name,driver_version,utilization.gpu,memory.used,memory.total",
            "--format=csv",
        ],
        capture_output=True,
        text=True,
        check=False,
    ).stdout.strip()
    sample = transform(rows[0])
    if name in (INT, TEACHER):
        forward, stats = make_ort(weights, sample, folder)
    else:
        import torch

        torch.set_num_threads(1)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.set_grad_enabled(False)
        if name == FP:
            sys.path.insert(0, str(ASSETS / "deps"))
            import open_clip
            from safetensors.torch import load_file

            net = open_clip.CLIP(**read(ASSETS / "open_clip_config.json")["model_cfg"])
            net.load_state_dict(load_file(str(weights)))
            net = net.visual
        else:
            from ce_backbone_train import build_model

            net = build_model("convnext_tiny", 50)
            net.load_state_dict(
                torch.load(weights, map_location="cpu", weights_only=True)
            )
        net.float().eval().cuda()

        def forward(x):
            return net(torch.from_numpy(x).cuda()).cpu().numpy()

        stats = {
            "provider": "CUDA",
            "runtime": f"PyTorch {torch.__version__}",
            "gpu": torch.cuda.get_device_name(),
        }
        if name == FP:
            stats["open_clip"] = open_clip.__version__

    def score(output):
        if bio:
            return norm(output) @ text.T
        return output[:, slots] if name == TEACHER else output

    for _ in range(16):
        score(forward(sample))
    # All four benchmarks use the historical stratified 256 photos, including file read and decode.
    timings, actual = [], []
    for i in info["benchmark_indices"]:
        start = time.perf_counter_ns()
        x = transform(rows[i])
        ready = time.perf_counter_ns()
        output = forward(x)
        inferred = time.perf_counter_ns()
        value = score(output)
        if bio:
            value = value * 100
        actual.append(value[0])
        done = time.perf_counter_ns()
        timings.append(
            {
                "photo_id": rows[i]["photo_id"],
                "preprocess_ms": (ready - start) / 1e6,
                "inference_ms": (inferred - ready) / 1e6,
                "score_ms": (done - inferred) / 1e6,
                "total_ms": (done - start) / 1e6,
            }
        )
    table(folder / "timings.csv", timings)
    stats["times_ms"] = {
        k: dict(zip(("p50", "p95"), np.percentile([r[k] for r in timings], [50, 95])))
        for k in timings[0]
        if k.endswith("_ms")
    }
    stats.update(
        gpu_before_model_load=machine,
        throughput=1000 / np.mean([r["total_ms"] for r in timings]),
        model_bytes=weights.stat().st_size,
        batch=1,
        warmup=16,
        n=len(timings),
        platform=platform.platform(),
        python=sys.version,
        numpy=np.__version__,
        peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
    )
    stats["peak_vram_bytes"] = None
    stats["vram_method"] = "ORT 프로세스별 peak 할당 카운터 미제공 (WSL/WDDM)"
    if name in (FP, KD):
        stats["peak_vram_bytes"] = torch.cuda.max_memory_allocated()
        stats["vram_method"] = "PyTorch CUDA allocator peak allocated"
    if bio:
        h = hashlib.sha256()
        values = []
        with (temp / "bio.f32").open("rb") as f:
            for _ in rows:
                x = np.fromfile(f, np.float32, 3 * 224 * 224).reshape(1, 3, 224, 224)
                h.update(x.data)
                values.append(score(forward(x))[0])
            if f.read(1):
                raise ValueError("Unexpected trailing input")
        cosine = np.stack(values)
        scores(out, name, rows, keys, cosine * 100, cosine)
        stats.update(
            input_sha256=h.hexdigest(),
            text_sha256=hashlib.sha256(text.data).hexdigest(),
        )
    with np.load(folder / "scores.npz") as f:
        reference = f["logits"][info["benchmark_indices"]]
    stats["benchmark_top1_matches"] = int(
        np.sum(reference.argmax(1) == np.argmax(actual, axis=1))
    )
    if stats["benchmark_top1_matches"] != len(timings):
        raise ValueError(f"Benchmark disagrees with accuracy panel: {name}")
    save(folder / "runtime.json", stats)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out", type=Path, required=True, help="new experiment directory"
    )
    parser.add_argument("--worker", choices=MODELS, help=argparse.SUPPRESS)
    parser.add_argument("--scratch", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    out = args.out.resolve()
    if args.worker:
        worker(args.worker, out, args.scratch)
        return
    from b1_resolution_benchmark import worker_env

    out.mkdir(parents=True, exist_ok=False)
    with tempfile.TemporaryDirectory(prefix="bioclip2-") as folder:
        temp = Path(folder)
        prepare(out, temp)
        for name in MODELS:
            ort = name in (INT, TEACHER)
            env = worker_env(ort)
            env.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
            if ort:
                env["PYTHONPATH"] += os.pathsep + str(ASSETS / "ort-preprocess")
            exe = (
                os.environ.get("BIRDCAM_TEACHER_PYTHON", "/usr/bin/python3")
                if ort
                else sys.executable
            )
            print(f"Running {name}", flush=True)
            subprocess.run(
                [
                    exe,
                    __file__,
                    "--out",
                    str(out),
                    "--worker",
                    name,
                    "--scratch",
                    folder,
                ],
                env=env,
                check=True,
            )
        from bioclip2_report import report

        report(out)


if __name__ == "__main__":
    main()

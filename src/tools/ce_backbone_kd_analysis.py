"""Matched post-selection diagnostics for the BirdTrace KD01–03 students on the B2 baseline."""

from study_documents import study_document


import hashlib
import tempfile
from pathlib import Path

import numpy as np
from bird_classification_metrics import classification_metrics
from ce_backbone_analysis import (
    FIELD_BOXES_SHA,
    SLICES,
    _atomic,
    _check_inputs,
    _field_inputs,
    _json,
    _read,
    _sha,
    _strict,
    paired_top1,
)

CONTROL = "CE-B2"
KD_ARMS = ("KD01B2", "KD02B2", "KD03B2")
ARMS = (CONTROL, *KD_ARMS)


def _verify_selection(study, ce_root, manifest, frozen):
    if (
        _read(study / "selection.json") != frozen
        or _sha(study / "study.json") != frozen["study_sha256"]
    ):
        raise ValueError("KD validation selection or study changed")
    spec = _read(study / "study.json")
    project_root = Path(__file__).resolve().parents[2]
    extended = (ce_root / "study-15.json").exists()
    expected_study, expected_selection = (
        ("study-15.json", "selection-15.json")
        if extended
        else ("study.json", "selection.json")
    )
    if (
        frozen.get("ce_selection_file", "selection.json") != expected_selection
        or frozen.get("ce_study_file", "study.json") != expected_study
        or _sha(ce_root / expected_selection) != frozen["ce_selection_sha256"]
        or _sha(project_root / spec["registration"]) != frozen["registration_sha256"]
    ):
        raise ValueError("B2 registration or CE selections changed")
    seeds, arch = frozen["seeds"], frozen["backbone"]
    if (
        frozen["selection_metric"] != "test-top1"
        or not frozen["test_used_for_b2_selection"]
    ):
        raise ValueError(
            "Expected B2 registration from the three-seed fixed-test Top-1"
        )
    if seeds != [42] or arch not in (
        "mobilenet_v2",
        "efficientnet_b0",
        "efficientnet_b2",
        "efficientnet_b3",
    ):
        raise ValueError("Invalid B2 architecture or seeds")
    kd_cells = {(entry["variant"], entry["seed"]): entry for entry in frozen["runs"]}
    if set(kd_cells) != {
        (variant, seed) for variant in KD_ARMS for seed in seeds
    } or len(kd_cells) != len(frozen["runs"]):
        raise ValueError(
            "All KD arms must have exactly one frozen selection per registered seed"
        )
    ce_frozen = _read(ce_root / expected_selection)
    if (
        frozen["class_order"] != ce_frozen["class_order"]
        or frozen["manifest_sha256"] != ce_frozen["manifest_sha256"]
        or not study_document(ce_root / "evaluation/report.md").is_file()
    ):
        raise ValueError(
            "A completed CE study on the identical split and roster is required"
        )
    ce_cells, test_rows, ce_metrics = _check_inputs(ce_root, manifest, ce_frozen)
    if not all((arch, seed) in ce_cells for seed in seeds):
        raise ValueError("B2 must be a member of the verified CE roster")
    if extended:
        summary = _read(ce_root / "evaluation/study-results.json")
        if (
            summary["selection_sha256"] != frozen["ce_selection_sha256"]
            or summary["study_sha256"] != ce_frozen["study_sha256"]
        ):
            raise ValueError(
                "B2 comparison requires the completed 15-cell CE evaluation"
            )
    records, entries, controls = {}, {}, {}
    for seed in seeds:
        control = ce_cells[arch, seed]
        entries[CONTROL, seed] = control
        records[CONTROL, seed] = ce_metrics[arch, seed]
        saved = ce_root / "evaluation/runs" / f"{arch}-s{seed}"
        receipt = _read(saved / "receipt.json")
        pred_file = saved / "predictions.npz"
        if (
            receipt["weights_sha256"] != control["weights_sha256"]
            or receipt["manifest_sha256"] != frozen["manifest_sha256"]
            or receipt["field_boxes_sha256"] != FIELD_BOXES_SHA
            or receipt["class_order"] != frozen["class_order"]
            or (receipt["backbone"], receipt["seed"]) != (arch, seed)
            or _sha(pred_file) != receipt["predictions_sha256"]
        ):
            raise ValueError(
                f"Completed CE photo predictions do not match selected B2 seed {seed}"
            )
        controls[seed] = (pred_file, receipt["predictions_sha256"])
    for cell, entry in kd_cells.items():
        folder = study / entry["run_dir"]
        if (
            _sha(folder / entry.get("weights", "weights.pt")) != entry["weights_sha256"]
            or _sha(folder / "metrics.json") != entry["metrics_sha256"]
        ):
            raise ValueError(f"KD checkpoint or metrics changed for {cell}")
        record = _read(folder / "metrics.json")
        if (
            record["weights_sha256"] != entry["weights_sha256"]
            or record["selected_epoch"] != entry["selected_epoch"]
            or record["seed"] != cell[1]
            or record["class_order"] != frozen["class_order"]
            or record["backbone"] != arch
            or record["variant"] != cell[0]
            or record["status"] != "completed"
        ):
            raise ValueError(f"KD metrics and frozen selection differ for {cell}")
        entries[cell], records[cell] = entry, record
    return entries, records, controls, test_rows


def _external(all_rows, keys):
    from evaluate_expanded_kd import external_examples

    try:
        external, pixels, overlap = external_examples(all_rows, keys)
    except FileNotFoundError as exc:
        return (
            [],
            None,
            {
                "eligible": None,
                "unavailable": f"Missing reviewed source or media: {exc.filename}",
            },
        )
    if not external:
        overlap["unavailable"] = "No eligible reviewed photo after overlap screening"
    return external, pixels, overlap


def _features(model, pixels, device, batch_size):
    import torch
    from train_baseline import prepare

    with torch.inference_mode():
        return torch.cat(
            [
                model.pooled_features(prepare(batch, device)).detach().float().cpu()
                for batch in pixels.split(batch_size)
            ]
        )


def _replay_ce(original, staging, hit):
    with (
        np.load(original, allow_pickle=False) as ce,
        np.load(staging / "test.npz", allow_pickle=False) as test,
        np.load(staging / "field_detected.npz", allow_pickle=False) as field,
    ):
        identity = ("class_order", "photo_id", "group_id", "input_sha256", "labels")
        if any(
            not np.array_equal(ce[k], test[k]) for k in identity
        ) or not np.array_equal(ce["field_indices"], hit):
            raise ValueError("CE replay and locked test/field membership differ")
        for old, new in (
            (ce["offline_logits"], test["logits"]),
            (ce["field_logits"], field["logits"]),
        ):
            if not np.array_equal(old.argmax(1), new.argmax(1)) or not np.allclose(
                old, new, atol=2e-5, rtol=1e-5
            ):
                raise ValueError(
                    "B2 control does not reproduce the completed CE study on the same photos"
                )


def _cell(
    output,
    variant,
    seed,
    load,
    binding,
    panels,
    train_images,
    train_labels,
    keys,
    hit,
    original,
    device,
    batch_size,
):
    """Publish one checkpoint's diagnostic files together and verify each on a retry."""
    import torch
    from evaluate_bird_diagnostics import representation_metrics

    dest = output / "runs" / f"{variant}-s{seed}"
    dest.parent.mkdir(exist_ok=True)
    if not dest.exists():
        model = load().to(device).eval()
        try:
            ref = _features(model, train_images, device, batch_size)
            scores = {}
            with tempfile.TemporaryDirectory(dir=dest.parent) as temp:
                staging = Path(temp) / "cell"
                staging.mkdir()
                for split, (rows, pixels) in panels.items():
                    features = _features(model, pixels, device, batch_size)
                    with torch.inference_mode():
                        logits = torch.cat(
                            [
                                model.classify(x.to(device)).float().cpu()
                                for x in features.split(batch_size)
                            ]
                        ).numpy()
                    labels = np.asarray([r["class_index"] for r in rows])
                    score = classification_metrics(logits, labels)
                    score.update(
                        representation_metrics(
                            ref, train_labels, features, labels, device=device
                        )
                    )
                    np.savez_compressed(
                        staging / (split + ".npz"),
                        class_order=keys,
                        photo_id=[str(r["photo_id"]) for r in rows],
                        group_id=[r["group_id"] for r in rows],
                        input_sha256=[r["sha256"] for r in rows],
                        labels=labels,
                        logits=logits,
                        features=features.numpy(),
                    )
                    scores[split] = score
                    if split == "test":
                        scores["offline_crops"] = {}
                        crop = np.asarray([r["crop_status"] for r in rows])
                        for status in SLICES:
                            mask = crop == status
                            scores["offline_crops"][status] = (
                                classification_metrics(logits[mask], labels[mask])
                                if mask.any()
                                else None
                            )
                    if split == "field_detected":
                        overall_labels = np.asarray(
                            [r["class_index"] for r in panels["test"][0]]
                        )
                        field_pred = np.full(len(overall_labels), -1)
                        field_pred[hit] = logits.argmax(1)
                        scores["field_strict"] = _strict(
                            overall_labels, field_pred, keys
                        )
                if variant == CONTROL:
                    _replay_ce(original, staging, hit)
                _json(staging / "metrics.json", scores)
                hashes = {p.name: _sha(p) for p in staging.iterdir()}
                _json(staging / "receipt.json", {"binding": binding, "files": hashes})
                staging.rename(dest)
        finally:
            del model
            if torch.device(device).type == "cuda":
                torch.cuda.empty_cache()
    receipt = _read(dest / "receipt.json")
    files = {s + ".npz" for s in panels} | {"metrics.json"}
    if (
        receipt["binding"] != binding
        or set(receipt["files"]) != files
        or any(_sha(dest / name) != digest for name, digest in receipt["files"].items())
    ):
        raise ValueError(f"Saved KD evaluation differs from frozen inputs: {dest}")
    predictions = {}
    for split in panels:
        with np.load(dest / (split + ".npz"), allow_pickle=False) as data:
            predictions[split] = data["logits"].argmax(1)
    strict = np.full(len(predictions["test"]), -1)
    strict[hit] = predictions["field_detected"]
    predictions["field_strict"] = strict
    return _read(dest / "metrics.json"), predictions


def _compare(predictions, panels, keys):
    from summarize_birdtrace_kd import grouped_macro_f1
    from threadpoolctl import threadpool_limits

    results = {}
    for split in (*panels, "field_strict"):
        rows = panels["test" if split == "field_strict" else split][0]
        target = np.asarray([r["class_index"] for r in rows])
        groups = [r["group_id"] for r in rows]
        pres = np.asarray([predictions[arm][split] for arm in ARMS])
        contrasts = paired_top1((pres == target)[:, None, :], groups)
        f1 = {}
        if split in ("val", "test", "field_strict"):
            joined = []
            for i, row in enumerate(rows):
                item = {"group_id": groups[i], "true_label": row["training_label"]}
                for j, arm in enumerate(ARMS):
                    value = pres[j, i]
                    item[arm] = keys[value] if value >= 0 else None
                joined.append(item)
            with threadpool_limits(limits=4, user_api="blas"):
                f1 = grouped_macro_f1(joined, keys, reference=CONTROL, arms=ARMS)
        results[split] = {
            arm: {
                **contrast["seeds"][0],
                "seed": 42,
                "n": len(rows),
                "groups": len(set(groups)),
                "group_ci95_pp": contrast["group_ci95_pp"],
                **(
                    {
                        "delta_macro_f1": f1[arm]["delta_macro_f1"],
                        "ci95_delta_macro_f1": f1[arm]["ci95_delta_macro_f1"],
                    }
                    if f1
                    else {}
                ),
            }
            for arm, contrast in zip(KD_ARMS, contrasts, strict=True)
        }
    return results


def _plot(output, records):
    from plot_baseline_epochs import plt

    fig, axes = plt.subplots(
        3,
        2,
        figsize=(11.5, 8),
        sharex="col",
        sharey="row",
        gridspec_kw={"width_ratios": [1, 1.25]},
        layout="constrained",
    )
    colors = ("#454d57", "#00717d", "#b56018", "#7346a2")
    for col, stage in enumerate(("linear_probe", "full-uniform")):
        for j, (metric, title) in enumerate(
            (("accuracy", "Top-1"), ("loss", "Cross entropy"), ("macro_f1", "Macro-F1"))
        ):
            ax = axes[j, col]
            for arm, color in zip(ARMS, colors, strict=True):
                selected = records[arm]["selected_epoch"]
                rows = [r for r in records[arm]["history"] if r["stage"] == stage]
                epochs = [r["epoch"] for r in rows]
                for split, ls in (("train", "--"), ("validation", "-")):
                    values = [r[split][metric] for r in rows]
                    ax.plot(
                        epochs,
                        values,
                        color=color,
                        linestyle=ls,
                        lw=1.3,
                        label=arm if split == "validation" else None,
                    )
                    if split == "validation" and selected["stage"] == stage:
                        e = selected["epoch"]
                        ax.scatter([e], [values[epochs.index(e)]], color=color, s=20)
            if col == 0:
                ax.set_ylabel(title)
            if j == 0:
                ax.set_title(("Frozen backbone", "Full fine-tuning")[col])
            if j == 2:
                ax.set_xlabel("Epoch in stage")
            ax.grid(alpha=0.18)
    axes[0, 0].legend(frameon=False, fontsize=8, ncol=2)
    fig.suptitle(
        "B2 loss comparison, seed 42  |  train (dashed), validation (solid), selected epoch (dot)"
    )
    fig.savefig(output / "curves.png", dpi=140)
    plt.close(fig)


def _report(result):
    keys, runs = result["class_order"], result["runs"]
    external = result["external"]
    lines = [
        "# BirdCam B2의 CE·BirdTrace 증류 비교",
        "",
        (
            f"이번 B2 기준 모델은 {result['backbone']}이다. ConvNeXt-Tiny를 제외한 CE 후보 중 "
            "시드 42·43·44의 고정 테스트 Top-1 평균으로 백본을 골랐다. "
            "아래 증류 비교는 시드 42에서 같은 4,451장을 다시 평가했다. 차이는 선택된 백본과 이 사진 집합에 조건부인 결과다. "
            "학습 시드 간 변동은 이번 측정으로 추정할 수 없다."
        ),
        "",
        "## 선정된 체크포인트",
        "",
        "CE-B2는 정답 라벨만 학습한 대조군이다. KD01B2는 교사 로짓, KD02B2는 배치 내 특징 유사도, KD03B2는 두 증류 항을 함께 사용했다. 각 체크포인트는 검증 Macro-F1, 동률이면 낮은 검증 CE로 선정했다.",
        "",
        "| 조건 | 선택 단계 · epoch | 검증 Macro-F1 | 검증 CE | 테스트 Top-1 | 테스트 Macro-F1 | 운영 검출 성공 | 운영 미검출 포함 |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]

    def acc(x):
        return f"{x['correct']:,}/{x['n']:,} ({x['accuracy']:.2%})"

    for arm, r in runs.items():
        m = r["metrics"]
        selected = r["selected_epoch"]
        lines.append(
            f"| {arm} | {selected['stage']} {selected['epoch']} | {m['val']['macro_f1']:.4f} | {m['val']['nll']:.4f} | "
            f"{acc(m['test'])} | {m['test']['macro_f1']:.4f} | {acc(m['field_detected'])} | {acc(m['field_strict'])} |"
        )
    lines += [
        "",
        "## 같은 시드·사진의 CE 대비 변화",
        "",
        (
            "복구와 퇴행은 CE의 오답을 증류 모델이 맞힌 수와 반대로 바뀐 수다. "
            "그룹 구간은 같은 촬영 그룹을 10,000회 대응 재표집해 구했다. 각 구간은 개별 비교에 해당한다."
        ),
        "",
        "| 조건 | 복구/퇴행 (순증) | 테스트 Top-1 차이 및 95% 구간 (%p) | 테스트 Macro-F1 차이 및 95% 구간 | 운영 전체 Top-1 차이 및 95% 구간 (%p) |",
        "|---|---:|---:|---:|---:|",
    ]
    for arm in KD_ARMS:
        d = result["paired_vs_ce"]["test"][arm]
        f = result["paired_vs_ce"]["field_strict"][arm]

        def top1(change):
            lo, hi = change["group_ci95_pp"]
            return f"{change['delta_pp']:+.2f} [{lo:+.2f}, {hi:+.2f}]"

        lo, hi = d["ci95_delta_macro_f1"]
        lines.append(
            f"| {arm} | {d['corrected']}/{d['regressed']} ({d['net']:+d}) | {top1(d)} | "
            f"{d['delta_macro_f1']:+.4f} [{lo:+.4f}, {hi:+.4f}] | {top1(f)} |"
        )
    lines += [
        "",
        "## 확률과 표현",
        "",
        "테스트 로짓의 평가 온도는 1이다. 5-NN의 참조는 각 체크포인트로 계산한 정방향 학습 사진 60,000장의 특징이다.",
        "",
        "| 조건 | NLL | ECE | Brier | AURC | 실루엣 | 5-NN | 최저 종 재현율 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for arm, record in runs.items():
        m = record["metrics"]["test"]
        lines.append(
            f"| {arm} | {m['nll']:.4f} | {m['ece']:.4f} | {m['brier']:.4f} | "
            f"{m['aurc']:.4f} | {m['silhouette_score']:.4f} | {m['knn_accuracy']:.2%} | {m['worst_class_recall']:.2%} |"
        )
    lines += ["", "## 외부 원본", ""]
    if external["rows"]:
        supported = sorted({r["training_label"] for r in external["rows"]})
        lines += [
            (
                f"출처·원본 해시·지각 해시·촬영자/날짜 중복을 확인한 {len(external['rows'])}장, "
                f"{len(supported)}종({', '.join(supported)})을 평가했다. 종별 평균은 외부 정답 표본이 있는 종을 대상으로 한다."
            ),
            "",
            "| 조건 | 외부 정답/원본 | 외부 Top-1 | 외부 Balanced Accuracy |",
            "|---|---:|---:|---:|",
        ]
        for arm, record in runs.items():
            m = record["metrics"]["external"]
            lines.append(
                f"| {arm} | {m['correct']}/{m['n']} | {m['accuracy']:.2%} | {m['balanced_accuracy']:.2%} |"
            )
    else:
        lines.append(f"외부 평가는 N/A다. {external['overlap']['unavailable']}")
    lines += [
        "",
        "## 종별 변화와 학습 이력",
        "",
        "종별 표본 수와 전체 혼동행렬은 각 실행의 metrics.json에, 사진별 로짓·정답·클래스 순서는 같은 디렉터리의 NPZ에 있다.",
        "",
        "| 조건 | 재현율 차이 최대 | 재현율 차이 최소 |",
        "|---|---|---|",
    ]
    for arm in KD_ARMS:
        base, new = (runs[x]["metrics"]["test"]["per_class"] for x in (CONTROL, arm))
        delta = np.asarray(
            [b["recall"] - a["recall"] for a, b in zip(base, new, strict=True)]
        )

        extremes = [
            f"{keys[i]} {100 * delta[i]:+.2f}%p (n={new[i]['support']})"
            for i in (delta.argmax(), delta.argmin())
        ]
        lines.append(f"| {arm} | " + " | ".join(extremes) + " |")
    lines += [
        "",
        "| 조건 | 학습 시간 (h) | 피크 할당 VRAM (GiB) | 선정 epoch 학습 CE | 가중 로짓 손실 | 가중 관계 손실 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for arm in ARMS:
        record = runs[arm]
        resource, objective = record["resources"], record["training_objective"]

        def metric(x, scale=1):
            return "N/A" if x is None else f"{x / scale:.4f}"

        lines.append(
            f"| {arm} | {metric(resource.get('total_training_seconds'), 3600)} | "
            f"{metric(resource.get('peak_vram_bytes'), 2**30)} | {metric(objective.get('ce', objective.get('mean_ce')))} | "
            f"{metric(objective.get('kl_weighted'))} | {metric(objective.get('relation_weighted'))} |"
        )
    lines += [
        "",
        "![학습·검증 곡선](curves.png)",
        "",
        "[전체 지표 및 구간](study-results.json) · [시드별 사진 예측과 특징](runs/)",
    ]
    return "\n".join(lines) + "\n"


def evaluate_b2_kd(
    study_root,
    ce_study_root,
    manifest,
    image_root,
    frozen,
    load_model,
    device,
    *,
    batch_size=32,
):
    """Score only after the CE study and all validation-selected KD cells are frozen."""
    import torch
    from ce_backbone_data import cached_pixels
    from ce_backbone_train import build_model
    from filelock import FileLock
    from train_expanded_kd import manifest_rows

    if batch_size < 1:
        raise ValueError("Evaluation batch size must be positive")
    study, ce_root, manifest, image_root = map(
        Path, (study_root, ce_study_root, manifest, image_root)
    )
    output = study / "evaluation"
    output.mkdir(parents=True, exist_ok=True)
    with FileLock(str(output / ".evaluation.lock")):
        entries, records, controls, test = _verify_selection(
            study, ce_root, manifest, frozen
        )
        arch, keys, manifest_hash = (
            frozen["backbone"],
            frozen["class_order"],
            frozen["manifest_sha256"],
        )
        if not (ce_root / "evaluation/shared_field/receipt.json").is_file():
            raise ValueError(
                "Expected the shared field cache from the completed CE study"
            )
        rows = manifest_rows(manifest.read_bytes(), keys)
        if test != rows["test"]:
            raise ValueError("CE and KD test membership differ")
        field, hit, detector = _field_inputs(
            ce_root / "evaluation", test, image_root, manifest_hash
        )
        field_rows = []
        for j, i in enumerate(hit):
            row = dict(test[i])
            row["sha256"] = hashlib.sha256(field[j].numpy().tobytes()).hexdigest()
            field_rows.append(row)
        ext, ext_images, overlap = _external(
            [r for split in rows.values() for r in split], keys
        )
        panels = {
            s: (rows[s], cached_pixels(rows[s], image_root)) for s in ("val", "test")
        }
        panels["field_detected"] = field_rows, field
        if ext:
            panels["external"] = ext, ext_images
        refs = cached_pixels(rows["train"], image_root)
        train_labels = np.asarray([r["class_index"] for r in rows["train"]])
        control_path, control_sha = controls[42]
        runs, predictions = {}, {}
        for arm in ARMS:
            entry = entries[arm, 42]
            binding = {
                "schema": 1,
                "variant": arm,
                "seed": 42,
                "backbone": arch,
                "class_order": keys,
                "selection_sha256": _sha(study / "selection.json"),
                "weights_sha256": entry["weights_sha256"],
                "ce_predictions_sha256": control_sha,
                "manifest_sha256": manifest_hash,
                "field_boxes_sha256": detector["boxes_sha256"],
                "external": ext,
            }

            def load_arm(entry=entry, arm=arm):
                if arm != CONTROL:
                    return load_model(entry)
                if arch == "efficientnet_b3":
                    from ce_backbone_b3 import register_b3

                    register_b3()
                net = build_model(arch, len(keys), seed=42)
                file = ce_root / entry["run_dir"] / entry["weights"]
                net.load_state_dict(
                    torch.load(file, map_location="cpu", weights_only=True)
                )
                return net

            scores, pred = _cell(
                output,
                arm,
                42,
                load_arm,
                binding,
                panels,
                refs,
                train_labels,
                keys,
                hit,
                control_path,
                device,
                batch_size,
            )
            preds_val = pred["val"]
            acc = (
                preds_val == np.asarray([r["class_index"] for r in rows["val"]])
            ).mean()
            if not np.isclose(
                acc, records[arm, 42]["selected_epoch"]["accuracy"], rtol=0, atol=1e-7
            ):
                raise ValueError(
                    f"Postselection validation Top-1 differs from frozen training for {arm}"
                )
            predictions[arm] = pred
            selection = records[arm, 42]["selected_epoch"]
            chosen = next(
                r
                for r in records[arm, 42]["history"]
                if (r["stage"], r["epoch"]) == (selection["stage"], selection["epoch"])
            )
            runs[arm] = {
                "seed": 42,
                "weights_sha256": entry["weights_sha256"],
                "selected_epoch": records[arm, 42]["selected_epoch"],
                "resources": records[arm, 42]["resources"],
                "training_objective": chosen.get("optimizer_batches", {}),
                "metrics": scores,
            }
        compare = _compare(predictions, panels, keys)
        result = {
            "manifest_sha256": manifest_hash,
            "class_order": keys,
            "backbone": arch,
            "seeds": [42],
            "selection_basis": frozen["selection_basis"],
            "test_used_for_b2_selection": True,
            "selection_sha256": _sha(study / "selection.json"),
            "ce_selection_sha256": frozen["ce_selection_sha256"],
            "field_detector": detector,
            "external": {"rows": ext, "overlap": overlap},
            "runs": runs,
            "paired_vs_ce": compare,
            "group_bootstrap_draws": 10000,
        }
        _json(output / "study-results.json", result)
        _plot(output, {arm: records[arm, 42] for arm in ARMS})
        _atomic(output / "report.md", _report(result).encode())
    return result

"""Reproduce Phase 2 audits and three-reference evaluation from the notebook."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "phase2"
OUT.mkdir(parents=True, exist_ok=True)
os.environ["MPLCONFIGDIR"] = str(OUT / "mplconfig")
Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import auc, roc_curve

notebook = json.loads((ROOT / "Signature_Verification_Siamese.ipynb").read_text(encoding="utf-8"))
cells = notebook["cells"]
ns: dict[str, object] = {"__name__": __name__}
exec("".join(cells[4]["source"]), ns)
config_code = "".join(cells[6]["source"]).replace(
    'OUT = ROOT / "outputs"', 'OUT = ROOT / "outputs" / "phase2"'
)
exec(config_code, ns)
exec("".join(cells[8]["source"]), ns)
preprocessing_code = "".join(cells[12]["source"]).replace(
    'for s in tqdm(SAMPLES, desc="preprocessing"):', 'for s in SAMPLES:'
)
exec(preprocessing_code.split("IMAGES, FAILED = {}, []")[0], ns)
preprocessed_cache = OUT / "preprocessed_cache.npz"
if preprocessed_cache.exists():
    cached = np.load(preprocessed_cache)
    ns["IMAGES"] = {
        path: canvas
        for path, canvas in zip(cached["paths"].tolist(), cached["canvases"])
    }
else:
    exec(preprocessing_code, ns)
    np.savez_compressed(
        preprocessed_cache,
        paths=np.asarray(list(ns["IMAGES"]), dtype=str),
        canvases=np.stack(list(ns["IMAGES"].values())),
    )
exec("".join(cells[14]["source"]), ns)
encoder_code = "".join(cells[20]["source"]).split("encoder, backbone = build_encoder()")[0]
exec(encoder_code, ns)
exec("".join(cells[22]["source"]), ns)

np = ns["np"]
pd = ns["pd"]
ROOT = ns["ROOT"]
OUT = ROOT / "outputs" / "phase2"
CFG = ns["CFG"]
SAMPLES = ns["SAMPLES"]
IMAGES = ns["IMAGES"]
BY_WRITER = ns["BY_WRITER"]
WRITERS = ns["WRITERS"]
keras = ns["keras"]


def audit_data() -> dict[str, object]:
    split_sets = {key: set(value) for key, value in WRITERS.items()}
    assert all(
        split_sets[a].isdisjoint(split_sets[b])
        for a, b in (("train", "val"), ("train", "test"), ("val", "test"))
    )
    assert set(BY_WRITER) == set().union(*split_sets.values())
    assert len(IMAGES) == len(SAMPLES)
    labels = {label: 0 for label in ("genuine", "forgery")}
    hashes: dict[str, str] = {}
    duplicate_hashes: list[tuple[str, str]] = []
    for sample in SAMPLES:
        labels[sample.label] += 1
        digest = hashlib.sha256(Path(sample.path).read_bytes()).hexdigest()
        if digest in hashes and hashes[digest] != sample.path:
            duplicate_hashes.append((hashes[digest], sample.path))
        hashes[digest] = sample.path

    checkpoint = ROOT / "outputs" / "checkpoints" / "encoder.keras"
    encoder = keras.models.load_model(checkpoint, compile=False)
    embeddings = ns["embed_all"](encoder)
    matrix = np.stack(list(embeddings.values()))
    norm = np.linalg.norm(matrix, axis=1)
    backbone = encoder.get_layer("MobileNetV3Small")
    imagenet_weights = (
        Path.home()
        / ".keras"
        / "models"
        / "weights_mobilenet_v3_small_224_1.0_float_no_top_v2.h5"
    )
    imagenet = keras.applications.MobileNetV3Small(
        input_shape=(CFG.img_size, CFG.img_size, 3),
        include_top=False,
        weights=None,
        pooling="avg",
        include_preprocessing=False,
    )
    imagenet.load_weights(imagenet_weights)
    weight_matches = [
        layer.name
        for layer, reference in zip(backbone.layers, imagenet.layers)
        if layer.weights
        and reference.weights
        and all(
            np.array_equal(actual.numpy(), original.numpy())
            for actual, original in zip(layer.weights, reference.weights)
        )
    ]
    changed_weighted_layers = [
        layer.name
        for layer, reference in zip(backbone.layers, imagenet.layers)
        if layer.weights
        and reference.weights
        and not all(
            np.array_equal(actual.numpy(), original.numpy())
            for actual, original in zip(layer.weights, reference.weights)
        )
    ]
    parity = json.loads(
        (ROOT / "outputs" / "export" / "parity" / "parity_test.json").read_text()
    )
    parity_rows = []
    for item in parity:
        image_path = next(
            sample.path
            for sample in SAMPLES
            if Path(sample.path).stem == Path(item["file"]).stem.removesuffix(
                "_original"
            )
        )
        input_canvas = IMAGES[image_path]
        saved_canvas = ns["cv2"].imread(
            str(ROOT / "outputs" / "export" / "parity" / item["preprocessed_png"]),
            ns["cv2"].IMREAD_GRAYSCALE,
        )
        current_embedding = ns["embed_arrays"](encoder, [input_canvas])[0]
        expected_embedding = np.asarray(item["expected_embedding"], dtype=np.float32)
        parity_rows.append(
            {
                "file": item["file"],
                "preprocessed_pixels_exact": bool(np.array_equal(input_canvas, saved_canvas)),
                "max_embedding_delta_vs_saved_python": float(
                    np.max(np.abs(current_embedding - expected_embedding))
                ),
            }
        )

    report = {
        "images": len(SAMPLES),
        "labels": labels,
        "writers_per_split": {key: len(value) for key, value in WRITERS.items()},
        "writer_overlap": False,
        "duplicate_file_hashes": duplicate_hashes,
        "embedding_dimension": int(matrix.shape[1]),
        "embedding_norm_min": float(norm.min()),
        "embedding_norm_mean": float(norm.mean()),
        "embedding_norm_max": float(norm.max()),
        "imagenet_initialization_verified": bool(weight_matches),
        "imagenet_weighted_layers_exactly_matching": len(weight_matches),
        "imagenet_weighted_layers_changed_during_finetuning": changed_weighted_layers,
        "python_preprocessing_parity_samples": parity_rows,
    }
    return report, encoder, embeddings


def aggregate_distances(distances: np.ndarray, rule: str) -> np.ndarray:
    if rule == "mean_two_closest":
        return np.sort(distances, axis=1)[:, :2].mean(axis=1)
    if rule == "median":
        return np.median(distances, axis=1)
    if rule == "min":
        return distances.min(axis=1)
    return distances.mean(axis=1)


def scores_for_rule(split: str, embeddings: dict[str, np.ndarray], rule: str):
    trials = ns["get_trials"](split, repeats=50)
    distances, labels = [], []
    for trial in trials:
        refs = np.stack([embeddings[path] for path in trial["refs"]])
        queries = trial["genuine"] + trial["forgery"]
        query_embeddings = np.stack([embeddings[path] for path in queries])
        pair_distances = 1.0 - query_embeddings @ refs.T
        distances.append(aggregate_distances(pair_distances, rule))
        labels.append(
            np.r_[np.ones(len(trial["genuine"])), np.zeros(len(trial["forgery"]))]
        )
    return np.concatenate(distances), np.concatenate(labels).astype(int)


def evaluate_rules(embeddings: dict[str, np.ndarray]) -> pd.DataFrame:
    rows = []
    rules = ("mean", "min", "mean_two_closest", "median")
    for rule in rules:
        val_dist, val_labels = scores_for_rule("val", embeddings, rule)
        eer, threshold = ns["eer_and_threshold"](val_dist, val_labels)
        test_dist, test_labels = scores_for_rule("test", embeddings, rule)
        metrics = ns["metrics_at"](test_dist, test_labels, threshold)
        oracle_eer, _ = ns["eer_and_threshold"](test_dist, test_labels)
        rows.append(
            {
                "rule": rule,
                "validation_eer": eer,
                "validation_threshold": threshold,
                "test_far_at_validation_threshold": metrics["far"],
                "test_frr_at_validation_threshold": metrics["frr"],
                "test_accuracy_at_validation_threshold": metrics["accuracy"],
                "test_auc": metrics["auc"],
                "test_eer_oracle_only": oracle_eer,
            }
        )
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "decision_rule_comparison.csv", index=False)
    return table


def app_simulation(
    embeddings: dict[str, np.ndarray], rule: str, threshold: float, repeats: int = 100
) -> pd.DataFrame:
    rng = np.random.default_rng(82017)
    writer_rows = []
    for writer in WRITERS["test"]:
        genuine = BY_WRITER[writer]["genuine"]
        skilled = BY_WRITER[writer]["forgery"]
        genuine_accepts, skilled_accepts, random_accepts = [], [], []
        for _ in range(repeats):
            ref_indices = rng.choice(len(genuine), CFG.n_refs, replace=False)
            refs = np.stack([embeddings[genuine[index]] for index in ref_indices])
            remaining = [i for i in range(len(genuine)) if i not in ref_indices]
            genuine_query = embeddings[genuine[int(rng.choice(remaining))]]
            skilled_query = embeddings[skilled[int(rng.integers(len(skilled)))]]
            other_writers = [item for item in WRITERS["test"] if item != writer]
            random_writer = str(rng.choice(other_writers))
            random_query_path = BY_WRITER[random_writer]["genuine"][
                int(rng.integers(len(BY_WRITER[random_writer]["genuine"])))
            ]

            def accepts(query: np.ndarray) -> bool:
                d = 1.0 - refs @ query
                return bool(aggregate_distances(d[None, :], rule)[0] <= threshold)

            genuine_accepts.append(accepts(genuine_query))
            skilled_accepts.append(accepts(skilled_query))
            random_accepts.append(accepts(embeddings[random_query_path]))
        writer_rows.append(
            {
                "writer": writer,
                "genuine_accept_rate": np.mean(genuine_accepts),
                "skilled_forgery_far": np.mean(skilled_accepts),
                "random_forgery_far": np.mean(random_accepts),
                "trials_per_class": repeats,
            }
        )
    frame = pd.DataFrame(writer_rows)
    frame.to_csv(OUT / "app_simulation_by_writer.csv", index=False)
    summary = frame.drop(columns="writer").mean().to_frame("writer_macro_mean")
    summary.to_csv(OUT / "app_simulation_summary.csv")
    return frame


def consistency_audit(embeddings: dict[str, np.ndarray]) -> pd.DataFrame:
    rng_validation = np.random.default_rng(47)
    rng_test = np.random.default_rng(48)

    def stats(refs: np.ndarray):
        distances = 1.0 - refs @ refs.T
        avg = distances.sum(axis=1) / (len(refs) - 1)
        upper = distances[np.triu_indices(len(refs), 1)]
        return float(upper.mean()), avg

    validation_maxima = []
    for writer in WRITERS["val"]:
        genuines = BY_WRITER[writer]["genuine"]
        for _ in range(100):
            indices = rng_validation.choice(len(genuines), CFG.n_refs, replace=False)
            paths = [genuines[int(index)] for index in indices]
            _, average = stats(np.stack([embeddings[path] for path in paths]))
            validation_maxima.append(float(average.max()))
    threshold = float(np.percentile(validation_maxima, CFG.consistency_percentile))

    clean_warning, wrong_detected, outlier_found = [], [], []
    for writer in WRITERS["test"]:
        genuines = BY_WRITER[writer]["genuine"]
        for _ in range(100):
            indices = rng_test.choice(len(genuines), CFG.n_refs, replace=False)
            paths = [genuines[int(index)] for index in indices]
            refs = np.stack([embeddings[path] for path in paths])
            _, average = stats(refs)
            clean_warning.append(average.max() > threshold)

            bad_index = int(rng_test.integers(CFG.n_refs))
            other_writer = str(rng_test.choice([w for w in WRITERS["test"] if w != writer]))
            other_path = BY_WRITER[other_writer]["genuine"][
                int(rng_test.integers(len(BY_WRITER[other_writer]["genuine"])))
            ]
            refs[bad_index] = embeddings[other_path]
            _, wrong_average = stats(refs)
            wrong_detected.append(wrong_average.max() > threshold)
            outlier_found.append(int(np.argmax(wrong_average)) == bad_index)

    report = pd.DataFrame(
        [
            {
                "validation_threshold_p95": threshold,
                "test_clean_false_warning_rate": float(np.mean(clean_warning)),
                "test_wrong_reference_detection_rate": float(np.mean(wrong_detected)),
                "test_outlier_identification_rate": float(np.mean(outlier_found)),
                "clean_sets": len(clean_warning),
                "wrong_reference_sets": len(wrong_detected),
            }
        ]
    )
    report.to_csv(OUT / "consistency_threshold_audit.csv", index=False)
    return report


def writer_fold_cv(embeddings: dict[str, np.ndarray], rule: str, folds: int = 5):
    """Fold threshold calibration across unseen validation/test writers.

    The encoder is fixed and trained only on the original 36 train writers.
    This cross-validation measures writer-level threshold generalization over
    the 19 unseen evaluation writers; it does not retrain the encoder.
    """
    writers = sorted(WRITERS["val"] + WRITERS["test"])
    rng = np.random.default_rng(20261130)
    order = list(rng.permutation(writers))
    fold_writers = [list(items) for items in np.array_split(order, folds)]

    def sample_writer_set(held_writers: list[str], salt: int):
        rng_trial = np.random.default_rng(salt)
        distance_batches, label_batches = [], []
        for writer in held_writers:
            genuine = BY_WRITER[writer]["genuine"]
            for _ in range(50):
                ref_indices = set(
                    rng_trial.choice(len(genuine), CFG.n_refs, replace=False).tolist()
                )
                refs = np.stack([embeddings[genuine[index]] for index in sorted(ref_indices)])
                queries = [
                    path for index, path in enumerate(genuine) if index not in ref_indices
                ] + BY_WRITER[writer]["forgery"]
                query_embeddings = np.stack([embeddings[path] for path in queries])
                distances = 1.0 - query_embeddings @ refs.T
                distance_batches.append(aggregate_distances(distances, rule))
                label_batches.append(
                    np.r_[
                        np.ones(len(genuine) - CFG.n_refs),
                        np.zeros(len(BY_WRITER[writer]["forgery"])),
                    ]
                )
        return np.concatenate(distance_batches), np.concatenate(label_batches).astype(int)

    rows = []
    for index, test_writers in enumerate(fold_writers):
        calibration_writers = [writer for j, group in enumerate(fold_writers) if j != index for writer in group]
        cal_dist, cal_labels = sample_writer_set(calibration_writers, 7000 + index)
        _, threshold = ns["eer_and_threshold"](cal_dist, cal_labels)
        fold_dist, fold_labels = sample_writer_set(test_writers, 8000 + index)
        metrics = ns["metrics_at"](fold_dist, fold_labels, threshold)
        fold_eer, _ = ns["eer_and_threshold"](fold_dist, fold_labels)
        rows.append(
            {
                "fold": index + 1,
                "writers": ",".join(test_writers),
                "writer_count": len(test_writers),
                "calibration_threshold": threshold,
                "eer_oracle_within_fold": fold_eer,
                "auc": metrics["auc"],
                "far_at_other_fold_threshold": metrics["far"],
                "frr_at_other_fold_threshold": metrics["frr"],
            }
        )
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "writer_fold_cv.csv", index=False)
    metrics = [
        "eer_oracle_within_fold",
        "auc",
        "far_at_other_fold_threshold",
        "frr_at_other_fold_threshold",
    ]
    summary = {
        "protocol": "5-fold threshold evaluation across 19 unseen writers; encoder frozen and trained only on the original 36 train writers",
        "folds": folds,
        "writers": len(writers),
        "metrics_mean_std": {
            key: {
                "mean": float(table[key].mean()),
                "std": float(table[key].std(ddof=1)),
            }
            for key in metrics
        },
    }
    (OUT / "writer_fold_cv_summary.json").write_text(json.dumps(summary, indent=2))
    return table, summary


def main() -> None:
    print("Running split, label, preprocessing and embedding audits...")
    audit, encoder, embeddings = audit_data()
    (OUT / "data_model_audit.json").write_text(json.dumps(audit, indent=2))
    print(json.dumps(audit, indent=2))

    print("Evaluating four three-reference decision rules...")
    rules = evaluate_rules(embeddings)
    print(rules.round(4).to_string(index=False))
    selected = rules.sort_values("validation_eer").iloc[0]
    rule = str(selected["rule"])
    threshold = float(selected["validation_threshold"])

    print("Running repeated test-writer app simulation for the validation winner...")
    simulation = app_simulation(embeddings, rule, threshold)
    print(simulation.round(4).to_string(index=False))
    print("Auditing the validation-calibrated consistency threshold...")
    consistency = consistency_audit(embeddings)
    print(consistency.round(4).to_string(index=False))
    print("Running 5-fold writer-held-out threshold evaluation on unseen writers...")
    cv_table, cv_summary = writer_fold_cv(embeddings, rule)
    print(cv_table.round(4).to_string(index=False))
    print(json.dumps(cv_summary["metrics_mean_std"], indent=2))
    decision = {
        "selected_on_validation_only": rule,
        "threshold": threshold,
        "validation_eer": float(selected["validation_eer"]),
        "test_metrics_at_validation_threshold": {
            key: float(selected[key])
            for key in (
                "test_far_at_validation_threshold",
                "test_frr_at_validation_threshold",
                "test_accuracy_at_validation_threshold",
                "test_auc",
            )
        },
        "test_oracle_eer_not_used_for_selection": float(
            selected["test_eer_oracle_only"]
        ),
        "app_simulation_macro_mean": simulation.drop(columns="writer")
        .mean()
        .to_dict(),
        "consistency": consistency.iloc[0].to_dict(),
        "writer_fold_cv": cv_summary,
    }
    (OUT / "decision_rule_summary.json").write_text(json.dumps(decision, indent=2))

    val_dist, val_labels = scores_for_rule("val", embeddings, rule)
    test_dist, test_labels = scores_for_rule("test", embeddings, rule)
    figure, axes = plt.subplots(1, 3, figsize=(16, 4))
    for labels, distances, name in (
        (val_labels, val_dist, "validation"),
        (test_labels, test_dist, "test"),
    ):
        fpr, tpr, _ = roc_curve(labels, -distances)
        axes[0].plot(fpr, tpr, label=f"{name} AUC={auc(fpr, tpr):.3f}")
    axes[0].plot([0, 1], [0, 1], "--", color="gray")
    axes[0].set(xlabel="FAR", ylabel="1 - FRR", title="ROC")
    axes[0].legend()
    axes[1].hist(test_dist[test_labels == 1], bins=30, alpha=0.65, label="genuine")
    axes[1].hist(test_dist[test_labels == 0], bins=30, alpha=0.65, label="skilled forgery")
    axes[1].axvline(threshold, color="black", linestyle="--", label=f"val threshold {threshold:.3f}")
    axes[1].set(xlabel="Distance (lower is closer)", ylabel="Trial queries", title="Test distances")
    axes[1].legend()
    thresholds = np.linspace(test_dist.min(), test_dist.max(), 300)
    far = [np.mean(test_dist[test_labels == 0] <= item) for item in thresholds]
    frr = [np.mean(test_dist[test_labels == 1] > item) for item in thresholds]
    axes[2].plot(thresholds, far, label="FAR")
    axes[2].plot(thresholds, frr, label="FRR")
    axes[2].axvline(threshold, color="black", linestyle="--", label="validation threshold")
    axes[2].set(xlabel="Distance threshold", ylabel="Error rate", title="FAR / FRR vs threshold")
    axes[2].legend()
    figure.tight_layout()
    figure.savefig(OUT / "decision_rule_evaluation.png", dpi=140)
    print(f"Saved Phase 2 evaluation artifacts to {OUT}")


if __name__ == "__main__":
    main()

"""Validation-only probe: fine-tune the current encoder at 160px resolution."""

from __future__ import annotations

import dataclasses
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

ROOT = Path(__file__).resolve().parents[1]
os.environ["MPLCONFIGDIR"] = str(ROOT / "outputs" / "phase2" / "mplconfig")

import numpy as np
import pandas as pd
import tensorflow as tf

sys.path.insert(0, str(ROOT / "scripts"))
import phase2_evaluate as bench  # noqa: E402

ns = bench.ns
CFG = ns["CFG"]
OUT = ROOT / "outputs" / "phase4"
OUT.mkdir(parents=True, exist_ok=True)

baseline = pd.read_csv(ROOT / "outputs" / "phase2" / "decision_rule_comparison.csv")
base_row = baseline.loc[baseline.rule == "min"].iloc[0]
baseline_eer = float(base_row.validation_eer)

# Keep the writer split and all trial sampling fixed. Only model input resolution
# and the amount of fine-tuning data change in this probe.
CFG.img_size = 160
CFG.triplets_per_epoch = 1024
CFG.val_triplets = 256
ns["PP"] = dataclasses.replace(ns["PP"], size=CFG.img_size)

print("Preprocessing CEDAR at 160px for a validation-only resolution probe.", flush=True)
images = {}
for sample in ns["SAMPLES"]:
    try:
        images[sample.path] = ns["preprocess_path"](sample.path)
    except ns["QualityError"]:
        pass
if len(images) != len(ns["SAMPLES"]):
    raise RuntimeError(f"Expected all source images to preprocess; got {len(images)}.")
ns["IMAGES"].clear()
ns["IMAGES"].update(images)

# Rebuild the dataset generator with the updated static input shape.
exec("".join(bench.cells[16]["source"]), ns)
sampler_code = "".join(bench.cells[18]["source"])
sampler_code = sampler_code.split("train_ds = make_dataset")[0]
exec(sampler_code, ns)
ns["_TRAIN_RNG"] = np.random.default_rng(7123)
train_sampler = ns["TripletSampler"](ns["WRITERS"]["train"])
val_sampler = ns["TripletSampler"](ns["WRITERS"]["val"])
train_ds = ns["make_dataset"](
    train_sampler, CFG.triplets_per_epoch, True, fixed_seed=7123
).repeat()
val_ds = ns["make_dataset"](
    val_sampler, CFG.val_triplets, False, fixed_seed=7124
)
steps = int(np.ceil(CFG.triplets_per_epoch / CFG.batch_size))

encoder_code = "".join(bench.cells[20]["source"]).split(
    "encoder, backbone = build_encoder()"
)[0]
exec(encoder_code, ns)
current = bench.keras.models.load_model(
    ROOT / "outputs" / "checkpoints" / "encoder.keras", compile=False
)
candidate, backbone = ns["build_encoder"]()
candidate.get_layer("MobileNetV3Small").set_weights(
    current.get_layer("MobileNetV3Small").get_weights()
)
for name in ("embedding_dense", "embedding"):
    candidate.get_layer(name).set_weights(current.get_layer(name).get_weights())

backbone.trainable = True
for index, layer in enumerate(backbone.layers):
    if isinstance(layer, bench.keras.layers.BatchNormalization) or index < (
        len(backbone.layers) - CFG.unfreeze_last_layers
    ):
        layer.trainable = False

triplet_model = ns["build_triplet_model"](candidate)
triplet_model.compile(
    optimizer=bench.keras.optimizers.Adam(5e-5),
    loss=ns["triplet_loss"],
    metrics=[ns["triplet_acc"]],
)
trials = ns["get_trials"]("val", repeats=50)
val_paths = sorted(
    {
        path
        for trial in trials
        for path in trial["refs"] + trial["genuine"] + trial["forgery"]
    }
)
rows = []


class ValidationEER(tf.keras.callbacks.Callback):
    best_eer = float("inf")
    best_weights = None

    def on_epoch_end(self, epoch, logs=None):
        values = ns["embed_arrays"](
            candidate, [ns["IMAGES"][path] for path in val_paths]
        )
        embeddings = dict(zip(val_paths, values))
        distances, labels = ns["score_trials"](trials, embeddings, "min")
        eer, threshold = ns["eer_and_threshold"](distances, labels)
        rows.append({"epoch": epoch + 1, "validation_eer": eer, "threshold": threshold})
        print(
            f"epoch={epoch + 1} validation_eer={eer:.4f} threshold={threshold:.4f}",
            flush=True,
        )
        if eer < self.best_eer:
            self.best_eer = eer
            self.best_weights = [value.copy() for value in candidate.get_weights()]


callback = ValidationEER()
triplet_model.fit(
    train_ds,
    steps_per_epoch=steps,
    validation_data=val_ds,
    epochs=4,
    callbacks=[callback],
    verbose=2,
)
if callback.best_weights is None:
    raise RuntimeError("No validation checkpoint was produced.")
candidate.set_weights(callback.best_weights)
best_row = min(rows, key=lambda row: row["validation_eer"])
summary = {
    "probe": "MobileNetV3Small 160px initialized from the current 128px encoder",
    "baseline_validation_eer": baseline_eer,
    "candidate_best_validation_eer": best_row["validation_eer"],
    "candidate_validation_threshold": best_row["threshold"],
    "epochs": rows,
    "test_evaluated": False,
    "promotion_gate": "At least 2 percentage points lower validation EER before one sealed test evaluation.",
}
(OUT / "resolution_probe.json").write_text(json.dumps(summary, indent=2))
pd.DataFrame(rows).to_csv(OUT / "resolution_probe_history.csv", index=False)

if best_row["validation_eer"] <= baseline_eer - 0.02:
    print("Validation gate passed; measuring the test set once.", flush=True)
    test_trials = ns["get_trials"]("test", repeats=50)
    test_paths = sorted(
        {
            path
            for trial in test_trials
            for path in trial["refs"] + trial["genuine"] + trial["forgery"]
        }
    )
    values = ns["embed_arrays"](
        candidate, [ns["IMAGES"][path] for path in test_paths]
    )
    embeddings = dict(zip(test_paths, values))
    test_distances, test_labels = ns["score_trials"](
        test_trials, embeddings, "min"
    )
    result = ns["metrics_at"](test_distances, test_labels, best_row["threshold"])
    result["test_oracle_eer_context_only"] = ns["eer_and_threshold"](
        test_distances, test_labels
    )[0]
    summary["test_evaluated"] = True
    summary["test_metrics_at_validation_threshold"] = result
    (OUT / "resolution_probe.json").write_text(json.dumps(summary, indent=2))
    candidate.save(OUT / "signature_encoder_160.keras")
    print(json.dumps(result, indent=2), flush=True)
else:
    print("Validation gate not passed; test set remains untouched.", flush=True)

print(json.dumps(summary, indent=2), flush=True)

"""Test mild photo-like augmentation without changing the current model."""

from __future__ import annotations

import json
import os

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import pandas as pd
import tensorflow as tf

import phase2_evaluate as bench

ns = bench.ns
CFG = ns["CFG"]
OUT = bench.OUT
np = ns["np"]
keras = ns["keras"]
cv2 = ns["cv2"]

exec("".join(bench.cells[16]["source"]), ns)
sampler_code = "".join(bench.cells[18]["source"])
sampler_code = sampler_code.replace(
    "def __init__(self, writers):",
    "def __init__(self, writers, hard_neg_prob=None):\n"
    "        self.hard_neg_prob = CFG.hard_neg_prob if hard_neg_prob is None else hard_neg_prob",
)
sampler_code = sampler_code.replace(
    "rng.random() < CFG.hard_neg_prob", "rng.random() < self.hard_neg_prob"
)
sampler_code = sampler_code.split("train_ds = make_dataset")[0]
exec(sampler_code, ns)

baseline = pd.read_csv(OUT / "decision_rule_comparison.csv")
base = baseline.loc[baseline.rule == "min"].iloc[0]
control = pd.read_csv(OUT / "hard_negative_experiment_summary.csv")
base_val_eer = float(base.validation_eer)
control_val_eer = float(
    control.loc[
        control.experiment == "continuation_hard_negative_0.50", "val_eer"
    ].iloc[0]
)
base_test = {
    "far": float(base.test_far_at_validation_threshold),
    "frr": float(base.test_frr_at_validation_threshold),
    "auc": float(base.test_auc),
}
trial_set = ns["get_trials"]("val", repeats=50)
steps = int(np.ceil(CFG.triplets_per_epoch / CFG.batch_size))


def photo_augment(image, rng):
    image = ns["augment_geometric_base"](image, rng)
    size = CFG.img_size
    if rng.random() < 0.5:
        source = np.float32([[0, 0], [size - 1, 0], [0, size - 1], [size - 1, size - 1]])
        jitter = size * 0.025
        destination = source + rng.uniform(-jitter, jitter, source.shape).astype(np.float32)
        matrix = cv2.getPerspectiveTransform(source, destination)
        image = cv2.warpPerspective(
            image, matrix, (size, size), flags=cv2.INTER_LINEAR, borderValue=255
        )
    if rng.random() < 0.35:
        image = cv2.GaussianBlur(image, (3, 3), 0)
    image = image.astype(np.float32)
    if rng.random() < 0.7:
        gain = rng.uniform(0.92, 1.08)
        offset = rng.uniform(-8.0, 8.0)
        image = image * gain + offset
    if rng.random() < 0.5:
        # Low-amplitude illumination gradient and paper texture; no horizontal or vertical flips.
        gradient = np.linspace(
            rng.uniform(-4.0, 0.0), rng.uniform(0.0, 4.0), size, dtype=np.float32
        )
        image += gradient[None, :]
        image += rng.normal(0.0, 2.0, image.shape).astype(np.float32)
    return np.clip(image, 0, 255).astype(np.uint8)


ns["augment_geometric_base"] = ns["augment"]
ns["augment"] = photo_augment
ns["CFG"].hard_neg_prob = 0.50
train_sampler = ns["TripletSampler"](ns["WRITERS"]["train"], 0.50)
val_sampler = ns["TripletSampler"](ns["WRITERS"]["val"], 0.50)
train_ds = ns["make_dataset"](
    train_sampler, CFG.triplets_per_epoch, True, fixed_seed=7123
).repeat()
encoder = keras.models.load_model(
    bench.ROOT / "outputs" / "checkpoints" / "encoder.keras", compile=False
)
backbone = encoder.get_layer("MobileNetV3Small")
backbone.trainable = True
for index, layer in enumerate(backbone.layers):
    if isinstance(layer, keras.layers.BatchNormalization) or index < (
        len(backbone.layers) - CFG.unfreeze_last_layers
    ):
        layer.trainable = False
triplet_model = ns["build_triplet_model"](encoder)
triplet_model.compile(
    optimizer=keras.optimizers.Adam(CFG.lr_finetune),
    loss=ns["triplet_loss"],
    metrics=[ns["triplet_acc"]],
)
ns["_TRAIN_RNG"] = np.random.default_rng(90210)


def validation_embeddings():
    paths = sorted(
        {
            path
            for writer in ns["WRITERS"]["val"]
            for label in ("genuine", "forgery")
            for path in ns["BY_WRITER"][writer][label]
        }
    )
    values = ns["embed_arrays"](encoder, [ns["IMAGES"][path] for path in paths])
    return dict(zip(paths, values))


history = []


class ValidationEerStop(keras.callbacks.Callback):
    def __init__(self):
        super().__init__()
        self.best_eer = float("inf")
        self.best_weights = None
        self.wait = 0

    def on_epoch_end(self, epoch, logs=None):
        embeddings = validation_embeddings()
        distances, labels = ns["score_trials"](trial_set, embeddings, "min")
        eer, threshold = ns["eer_and_threshold"](distances, labels)
        history.append({"epoch": epoch + 1, "val_eer": eer, "threshold": threshold})
        print(f"  epoch {epoch + 1}: val_eer={eer:.4f}, threshold={threshold:.4f}", flush=True)
        if eer < self.best_eer:
            self.best_eer = eer
            self.best_weights = [weight.copy() for weight in encoder.get_weights()]
            self.wait = 0
        else:
            self.wait += 1
            if self.wait >= 2:
                self.model.stop_training = True


callback = ValidationEerStop()
triplet_model.fit(
    train_ds,
    steps_per_epoch=steps,
    epochs=6,
    callbacks=[callback],
    verbose=0,
)
if callback.best_weights is not None:
    encoder.set_weights(callback.best_weights)
pd.DataFrame(history).to_csv(OUT / "photo_augmentation_history.csv", index=False)

val_embeddings = validation_embeddings()
val_distances, val_labels = ns["score_trials"](trial_set, val_embeddings, "min")
val_eer, threshold = ns["eer_and_threshold"](val_distances, val_labels)
row: dict[str, object] = {
    "experiment": "mild_perspective_blur_brightness_paper_texture",
    "val_eer": val_eer,
    "val_threshold": threshold,
    "test_evaluated": False,
}
if val_eer < min(base_val_eer, control_val_eer):
    all_embeddings = ns["embed_all"](encoder)
    test_distances, test_labels = bench.scores_for_rule("test", all_embeddings, "min")
    metrics = ns["metrics_at"](test_distances, test_labels, threshold)
    test_balanced = 1 - (metrics["far"] + metrics["frr"]) / 2
    base_balanced = 1 - (base_test["far"] + base_test["frr"]) / 2
    test_better = test_balanced > base_balanced and metrics["auc"] >= base_test["auc"]
    row.update(
        {
            "test_evaluated": True,
            "test_better_than_baseline": test_better,
            "test_far": metrics["far"],
            "test_frr": metrics["frr"],
            "test_accuracy": metrics["accuracy"],
            "test_auc": metrics["auc"],
            "test_balanced_accuracy": test_balanced,
            "test_eer_oracle_only": ns["eer_and_threshold"](test_distances, test_labels)[0],
        }
    )
    if test_better:
        encoder.save(OUT / "encoder_photo_augmentation.keras")
        print("Photo-augmentation candidate clears validation and test.", flush=True)
    else:
        print("Photo-augmentation candidate failed the test gate; current model remains selected.", flush=True)
else:
    print("Photo-augmentation candidate did not beat current and paired-control validation; test untouched.", flush=True)
pd.DataFrame([row]).to_csv(OUT / "photo_augmentation_summary.csv", index=False)
print(json.dumps(row, indent=2), flush=True)

"""Paired continuation experiment for a higher share of skilled hard negatives."""

from __future__ import annotations

import json
import os
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import pandas as pd
import tensorflow as tf

import phase2_evaluate as bench

ns = bench.ns
CFG = ns["CFG"]
OUT = bench.OUT
keras = ns["keras"]
np = ns["np"]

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

checkpoint = bench.ROOT / "outputs" / "checkpoints" / "encoder.keras"
base_evaluation = pd.read_csv(OUT / "decision_rule_comparison.csv")
base_row = base_evaluation.loc[base_evaluation.rule == "min"].iloc[0]
base_val_eer = float(base_row.validation_eer)
base_threshold = float(base_row.validation_threshold)
base_test = {
    "far": float(base_row.test_far_at_validation_threshold),
    "frr": float(base_row.test_frr_at_validation_threshold),
    "accuracy": float(base_row.test_accuracy_at_validation_threshold),
    "auc": float(base_row.test_auc),
}

train_steps = int(np.ceil(CFG.triplets_per_epoch / CFG.batch_size))
val_trials = ns["get_trials"]("val", repeats=50)
train_rows = []
models: dict[float, object] = {}


def validation_embedding_map(encoder):
    paths = sorted(
        {
            path
            for writer in ns["WRITERS"]["val"]
            for label in ("genuine", "forgery")
            for path in ns["BY_WRITER"][writer][label]
        }
    )
    embeddings = ns["embed_arrays"](encoder, [ns["IMAGES"][path] for path in paths])
    return dict(zip(paths, embeddings))


def fit_continuation(hard_negative_share: float):
    print(f"Starting paired continuation with hard-negative share={hard_negative_share:.2f}.", flush=True)
    ns["CFG"].hard_neg_prob = hard_negative_share
    train_sampler = ns["TripletSampler"](ns["WRITERS"]["train"], hard_negative_share)
    val_sampler = ns["TripletSampler"](ns["WRITERS"]["val"], 0.50)
    train_ds = ns["make_dataset"](
        train_sampler, CFG.triplets_per_epoch, True, fixed_seed=7123
    ).repeat()
    val_ds = ns["make_dataset"](
        val_sampler, CFG.val_triplets, False, fixed_seed=7124
    )

    encoder = keras.models.load_model(checkpoint, compile=False)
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

    class ValidationEerStop(keras.callbacks.Callback):
        def __init__(self):
            super().__init__()
            self.best_eer = float("inf")
            self.best_weights = None
            self.wait = 0
            self.epoch_rows = []

        def on_epoch_end(self, epoch, logs=None):
            embeddings = validation_embedding_map(encoder)
            distances, labels = ns["score_trials"](val_trials, embeddings, "min")
            eer, threshold = ns["eer_and_threshold"](distances, labels)
            logs["val_eer"] = eer
            self.epoch_rows.append(
                {
                    "hard_negative_share": hard_negative_share,
                    "epoch": epoch + 1,
                    "val_triplet_loss": float(logs.get("val_loss", float("nan"))),
                    "val_eer": eer,
                    "threshold": threshold,
                }
            )
            print(
                f"  epoch {epoch + 1}: val_loss={logs.get('val_loss', float('nan')):.4f}, "
                f"val_eer={eer:.4f}, threshold={threshold:.4f}",
                flush=True,
            )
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
        steps_per_epoch=train_steps,
        validation_data=val_ds,
        epochs=6,
        callbacks=[callback],
        verbose=0,
    )
    if callback.best_weights is not None:
        encoder.set_weights(callback.best_weights)
    best_map = validation_embedding_map(encoder)
    val_distances, val_labels = ns["score_trials"](val_trials, best_map, "min")
    val_eer, threshold = ns["eer_and_threshold"](val_distances, val_labels)
    del triplet_model, train_ds, val_ds
    return encoder, callback.epoch_rows, val_eer, threshold


for share in (0.50, 0.75):
    model, epochs, val_eer, threshold = fit_continuation(share)
    train_rows.extend(epochs)
    models[share] = model
    print(
        f"Best validation EER at share {share:.2f}: {val_eer:.4f} "
        f"(threshold {threshold:.4f})",
        flush=True,
    )
    del model

pd.DataFrame(train_rows).to_csv(OUT / "hard_negative_training_history.csv", index=False)

summary_rows = []
for share in (0.50, 0.75):
    model = models[share]
    val_map = validation_embedding_map(model)
    val_distances, val_labels = ns["score_trials"](val_trials, val_map, "min")
    val_eer, threshold = ns["eer_and_threshold"](val_distances, val_labels)
    summary_rows.append(
        {
            "experiment": f"continuation_hard_negative_{share:.2f}",
            "val_eer": val_eer,
            "val_threshold": threshold,
            "test_evaluated": False,
        }
    )

training_summary = pd.DataFrame(summary_rows)
training_summary.to_csv(OUT / "hard_negative_experiment_summary.csv", index=False)
print(training_summary.to_string(index=False), flush=True)

candidate_val = float(
    training_summary.loc[
        training_summary.experiment == "continuation_hard_negative_0.75", "val_eer"
    ].iloc[0]
)
control_val = float(
    training_summary.loc[
        training_summary.experiment == "continuation_hard_negative_0.50", "val_eer"
    ].iloc[0]
)
if candidate_val < min(base_val_eer, control_val):
    print("Candidate clears validation; evaluating test writers once at its val threshold.", flush=True)
    candidate = models[0.75]
    all_embeddings = ns["embed_all"](candidate)
    test_distances, test_labels = bench.scores_for_rule("test", all_embeddings, "min")
    test_metrics = ns["metrics_at"](test_distances, test_labels, float(
        training_summary.loc[
            training_summary.experiment == "continuation_hard_negative_0.75", "val_threshold"
        ].iloc[0]
    ))
    test_metrics["test_eer_oracle_only"] = ns["eer_and_threshold"](
        test_distances, test_labels
    )[0]
    test_balanced = 1.0 - (test_metrics["far"] + test_metrics["frr"]) / 2.0
    base_balanced = 1.0 - (base_test["far"] + base_test["frr"]) / 2.0
    test_better = test_balanced > base_balanced and test_metrics["auc"] >= base_test["auc"]
    training_summary.loc[
        training_summary.experiment == "continuation_hard_negative_0.75", "test_evaluated"
    ] = True
    training_summary.loc[
        training_summary.experiment == "continuation_hard_negative_0.75", "test_better_than_baseline"
    ] = test_better
    training_summary.loc[
        training_summary.experiment == "continuation_hard_negative_0.75", "test_far"
    ] = test_metrics["far"]
    training_summary.loc[
        training_summary.experiment == "continuation_hard_negative_0.75", "test_frr"
    ] = test_metrics["frr"]
    training_summary.loc[
        training_summary.experiment == "continuation_hard_negative_0.75", "test_accuracy"
    ] = test_metrics["accuracy"]
    training_summary.loc[
        training_summary.experiment == "continuation_hard_negative_0.75", "test_auc"
    ] = test_metrics["auc"]
    training_summary.loc[
        training_summary.experiment == "continuation_hard_negative_0.75", "test_eer_oracle_only"
    ] = test_metrics["test_eer_oracle_only"]
    training_summary.to_csv(OUT / "hard_negative_experiment_summary.csv", index=False)
    (OUT / "hard_negative_candidate_test.json").write_text(
        json.dumps({"metrics_at_validation_threshold": test_metrics, "test_better_than_baseline": test_better}, indent=2)
    )
    if test_better:
        candidate.save(OUT / "encoder_hard_negative_075.keras")
        print("Candidate improves the validation and test gates; candidate saved for export review.", flush=True)
    else:
        print("Candidate did not clear the test gate; current app model remains selected.", flush=True)
else:
    print("Candidate did not improve validation against both current and continuation control; test untouched.", flush=True)

print("Baseline test metrics at validation threshold:", base_test, flush=True)
print(f"Current validation EER: {base_val_eer:.4f} (threshold {base_threshold:.4f})", flush=True)

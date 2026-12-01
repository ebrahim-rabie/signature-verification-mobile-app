# Phase 2: model and evaluation review

## Decision

Keep the existing trained encoder and TFLite file. Three-reference `min` distance remains the selected decision rule. Recalibrate its threshold using 50 random enrollment draws per validation writer and set the app distance threshold to `0.2122002244`. The new training candidates did not beat the existing model on both validation and test, so none was promoted.

## Integrity checks

- CEDAR contains 2,640 parsed images: 1,320 genuine and 1,320 skilled forgeries.
- Writer splits are disjoint: 36 train, 11 validation, and 8 test writers. No exact file hashes repeat across the image set.
- The 128D output does not collapse: embedding norms range from 0.99999976 to 1.00000012.
- The saved encoder was initialized from ImageNet MobileNetV3Small weights: 82 weighted backbone layers still match the cached ImageNet file exactly. Four backbone layers changed during fine-tuning.
- Python preprocessing reproduces the five saved preprocessing images pixel-for-pixel. Re-encoding them differs from saved Python embeddings by at most `1.17e-6`. Android parity still needs the Phase 3 phone check.
- The notebook uses a staged freeze/unfreeze schedule and a `1e-4` fine-tuning learning rate with early stopping on validation loss. The completed continuation tests below also stop by validation EER.

## Three-reference decision rules

Each rule uses the same fixed encoder and writer split. For each validation and test writer, 50 random sets of three genuine references are drawn. The threshold is selected on validation writers. Test EER values are oracle estimates and do not select a rule.

| Rule | Validation EER | Validation threshold | Test FAR | Test FRR | Test accuracy | Test AUC | Test oracle EER |
|---|---:|---:|---:|---:|---:|---:|---:|
| Mean of 3 | 19.99% | 0.2886 | 20.66% | 24.58% | 77.51% | 0.8683 | 22.53% |
| Minimum | **17.34%** | **0.2122** | **20.24%** | **21.61%** | **79.12%** | **0.8819** | 21.00% |
| Mean of 2 closest | 18.18% | 0.2462 | 20.81% | 22.58% | 78.36% | 0.8777 | 21.71% |
| Median | 19.79% | 0.2813 | 21.41% | 23.95% | 77.41% | 0.8669 | 22.76% |

The test metrics above are measured at each rule’s validation-selected threshold. The test oracle EER is shown only for context.

## Repeated app-style test simulation

For each of the 8 test writers, the script drew 100 three-reference enrollment sets. Each set was checked against a different genuine sample, one skilled forgery, and one genuine sample from another writer. These are writer-macro averages across 800 trials per class:

- Genuine acceptance: **80.13%**
- Skilled-forgery FAR: **21.38%**
- Random-forgery FAR: **1.50%**

Per-writer results are in `app_simulation_by_writer.csv`. Outcomes vary widely by writer; the eight-writer test set is small.

## Consistency threshold

The 95th percentile of the validation writers’ maximum reference-to-other-reference mean distance is **0.50099**, matching the current configured value. On 800 clean test enrollment sets, the false-warning rate was **7.63%**. With one reference replaced by another test writer’s signature, detection was **90.00%** and the outlier was correctly identified **97.38%** of the time.

## Writer-held-out fold evaluation

This is a five-fold evaluation of the enrollment and threshold process across the 19 writers held out from encoder training. The encoder stays fixed and was trained only on the original 36 train writers. Each fold’s threshold is selected on its other four folds. It is **not** five retrainings of the encoder. EER is the oracle EER within each held-out fold; FAR and FRR use the threshold selected from the other folds.

| Metric | Mean | Std. dev. |
|---|---:|---:|
| Within-fold oracle EER | 17.67% | 4.74 pp |
| AUC | 0.9075 | 0.0394 |
| FAR at other-fold threshold | 18.74% | 7.30 pp |
| FRR at other-fold threshold | 18.35% | 10.28 pp |

Keep the original main result separate: the test result at the validation-selected threshold is the primary result. Fold-level oracle EER is not a threshold-selected test result.

## Training experiments

Both candidates start from the same saved encoder. They use the unchanged writer split, 128px inputs, and 50 validation reference draws per writer. Test results are only computed after a candidate beats both the current model and its paired validation control.

| Experiment | Validation result | Test result | Decision |
|---|---|---|---|
| Fixed-LR continuation control, same-writer skilled-negative share 0.50 | Best EER 16.11%, threshold 0.2200 | Not evaluated | Control only |
| Increase skilled-negative share from 0.50 to 0.75 | Best EER 16.00%, threshold 0.2109 | FAR 21.31%, FRR 22.00%, accuracy 78.37%, AUC 0.8807 | Rejected: test balanced accuracy and AUC were below the existing model |
| Cosine-decay fine-tuning, share held at 0.50 | Best EER 16.17%, threshold 0.2192 | Not evaluated | Rejected: did not beat the paired control |
| Mild perspective, blur, brightness, and paper-texture augmentation | Best EER 17.18%, threshold 0.2067 | Not evaluated | Rejected: did not beat the paired control |

The current model’s matching 50-draw baseline is validation EER **17.34%**, threshold **0.2122**, test FAR **20.24%**, FRR **21.61%**, accuracy **79.12%**, and AUC **0.8819**. The 75% negative-sampling run’s small validation gain did not generalize to test, so it was not exported or copied into the app.

## Not run in this phase

- No GPDS or BHSig260 images are present; all experiments use CEDAR.
- No EfficientNet-Lite or 160px model was trained. The tested continuations did not pass the promotion gate, so those broader architecture/input sweeps would not justify exposing the eight-writer test set to more candidate selection.
- The five-fold evaluation freezes the encoder; a full five-fold retraining study remains outstanding if the course requires cross-validation of model training itself.
- No new TFLite conversion was needed because the model was not replaced. The existing TFLite model remains in use.

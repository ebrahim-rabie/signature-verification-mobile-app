# Offline Handwritten Signature Verification

Academic / applied AI project: a shared writer-independent embedding model trained in Python/PyTorch and a fully offline Flutter Android app that enrolls three genuine signatures, verifies a fourth, and keeps all reference data in memory only.

## Repository layout

```
.
├── Signature_Verification_Model.ipynb   # all AI code (one notebook)
├── requirements.txt
├── datasets/                            # raw/processed/splits (not committed)
├── outputs/                             # figures, checkpoints, evaluation, export
├── documentation/                       # architecture, diagrams, experiments, report
└── mobile_app/                          # Flutter Android application
```

## Setup

### Python

Use a Python 3.13 environment:

```
python -m pip install -r requirements.txt
```

The notebook reads the CEDAR dataset from a configurable path. Set `DATASET_PATH` in section 3 to your authorized local copy. No dataset is bundled or downloaded by this repository.

Run the notebook top to bottom in Jupyter. Section 22 offers a `--smoke`-style synthetic path so the pipeline can be checked without CEDAR.

### Flutter

```
cd mobile_app
flutter pub get
flutter analyze
flutter test
flutter build apk --debug
```

Android SDK is expected at `C:\Android\Sdk` (or configured via `flutter config --android-sdk`).

## Privacy and offline behavior

The app has no login, account, database, backend, or network dependency. The Android manifest does not request `INTERNET`. Reference embeddings live only in RAM for the current session and are cleared on reset or app restart. No signature images or embeddings are written to persistent storage.

## Status

The notebook and app code implement the full pipeline. Model accuracy depends on training with a real, licensed CEDAR copy; until then `mobile_app/assets/models/` holds a contract placeholder rather than a trained model.

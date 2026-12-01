# Offline Handwritten Signature Verification

Academic / applied AI project for few-shot handwritten signature verification. The notebook trains a writer-independent TensorFlow/Keras Siamese encoder and exports a TFLite model for the Flutter Android app. Flutter owns the screens and enrollment flow; a native Android method channel runs LiteRT inference and OpenCV preprocessing locally.

## Repository layout

```
.
├── Signature_Verification_Siamese.ipynb # signature verification notebook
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

Use only the Kaggle dataset [`shreelakshmigp/cedardataset`](https://www.kaggle.com/datasets/shreelakshmigp/cedardataset). The notebook downloads and extracts it under `datasets/raw/CEDAR` when the folder is empty. Install the requirements and authenticate with the Kaggle CLI if prompted. You can also set `SIG_DATASET_PATH` to an already-extracted copy. The notebook does not substitute another dataset.

Run `Signature_Verification_Siamese.ipynb` top to bottom in Jupyter. It evaluates writer-independent splits, validation-calibrated decision thresholds, and the three-reference consistency warning, then writes TensorFlow Lite and preprocessing parity artifacts to `outputs/`.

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

The app now loads the selected CEDAR-trained TFLite model, applies its validation threshold and reference consistency threshold, and preprocesses images to the notebook's 128x128 grayscale input contract. The selected model's held-out FAR is about 19.8%, and the test split contains eight independent writers. Treat decisions as experimental support, not proof of identity.

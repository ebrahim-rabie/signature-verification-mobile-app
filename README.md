# Offline Handwritten Signature Verification (v3)

Academic / applied AI project for few-shot handwritten signature verification. A writer-independent TensorFlow/Keras Siamese encoder (`MobileNetV3Small`, `128×256` grayscale) is trained on multiple signature datasets and exported to TensorFlow Lite (`float16`) for an offline Flutter Android app. Flutter owns the UI, enrollment flow, crop/rotation editor, and on-screen drawing pad; a native Android Kotlin method channel runs Google LiteRT inference and OpenCV preprocessing locally.

## Repository layout

```text
.
├── Signature_Verification_Siamese_v3.ipynb  # Runnable & executed v3 notebook (model + app verification)
├── requirements.txt                         # Python 3.13 dependencies
├── scripts/
│   ├── train_v3.py                          # Standalone v3 training, evaluation, and TFLite export script
│   └── prepare_debug_parity.py              # Generates debug/profile OpenCV parity stage fixtures
├── deliverables/
│   ├── Signature_Verification_Siamese_v3.ipynb
│   ├── Signature_Verification_Final_Report.pdf
│   └── signature-verification-final-arm64-release.apk
├── documentation/final_report/
│   └── Signature_Verification_Final_Report.pdf
├── datasets/                                # Raw/splits (not committed; CEDAR, BHSig260, ICDAR 2011)
├── outputs/                                 # Active v3 checkpoint, evaluation metrics, figures, and TFLite exports
└── mobile_app/                              # Flutter + Android Kotlin application
```

## Setup

### Python (Notebook & Training)

Use a Python 3.13 environment:

```powershell
python -m pip install -r requirements.txt
```

Open and run [`Signature_Verification_Siamese_v3.ipynb`](Signature_Verification_Siamese_v3.ipynb) in Jupyter. By default (`TRAIN_FROM_SCRATCH = False`), it loads the trained v3 checkpoint (`outputs/runs/v3/checkpoints/encoder_v3.keras`) and executes full evaluation, plotting, 3-reference consistency checks, TFLite benchmarks, and mobile app asset/parity verification. Set `TRAIN_FROM_SCRATCH = True` (or run `python scripts/train_v3.py`) to retrain from scratch on CEDAR + BHSig260 + ICDAR 2011.

### Flutter (Android App)

```powershell
cd mobile_app
flutter pub get
flutter analyze
flutter test
flutter build apk --release --split-per-abi
```

## Privacy and offline behavior

The app has no login, account, database, backend, or network dependency. The release Android manifest does not request `INTERNET`. Reference embeddings and session history live only in RAM and clear on reset or app close. Temporary capture images are deleted after processing.

## Model & App Summary

- **Model (`v3`):** `128×256×1` grayscale float16 TFLite encoder (`1.95 MB`), trained on 329 writers (CEDAR + BHSig260 + ICDAR 2011), keeping CEDAR's 11 validation and 8 test writers strictly sealed.
- **Sealed CEDAR test metrics:** **17.94% oracle EER** (down from 20.72% in v1 and beating the 19.70% HOG baseline), **81.38% accuracy**, **80.76% F1**, and **0.8981 AUC** (**80.89% accuracy** on simulated phone photos).
- **App acceptance score:** Configured in `mobile_app/assets/config/verification_config.json` to accept at **0.50** cosine similarity (`distance <= 0.50`), with 3-reference consistency outlier detection (`0.4080` threshold). Treat decisions as experimental support, not legal proof of identity.

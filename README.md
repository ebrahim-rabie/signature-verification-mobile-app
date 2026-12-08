# Offline Handwritten Signature Verification (v3)

![Flutter](https://img.shields.io/badge/Flutter-3.x-02569B?logo=flutter&logoColor=white)
![Android Kotlin](https://img.shields.io/badge/Android-Kotlin%20%2B%20OpenCV%204.13-3DDC84?logo=android&logoColor=white)
![LiteRT](https://img.shields.io/badge/On--Device-Google%20LiteRT%20Float16-FF6F00?logo=tensorflow&logoColor=white)
![Offline](https://img.shields.io/badge/Privacy-100%25%20Offline%20%7C%20RAM--Only-2E7D32)
![CEDAR AUC](https://img.shields.io/badge/CEDAR%20Test%20AUC-0.8981-1565C0)
![CEDAR EER](https://img.shields.io/badge/CEDAR%20Oracle%20EER-17.94%25-1565C0)

An end-to-end **writer-independent, few-shot handwritten signature verification** system built with **TensorFlow/Keras** and deployed **100% offline on Android** using **Flutter**, **OpenCV 4.13**, and **Google LiteRT (TFLite `float16`)**.

Users enroll any new writer on-device using only **three reference signatures** (captured via camera, imported from gallery with interactive crop/rotation, or drawn directly on screen), automatically check reference consistency to detect outliers or bad photos, and verify query signatures locally with zero internet dependency.

---

## App Screenshots

<table>
  <tr>
    <td align="center" width="33%">
      <img src="documentation/screenshots/01_home_screen.png" width="240" alt="Home Screen" /><br/>
      <strong>1. Home &amp; Session History</strong><br/>
      <sub>Enrolled 3/3 thumbnails &amp; recent checks</sub>
    </td>
    <td align="center" width="33%">
      <img src="documentation/screenshots/02_enrollment_screen.png" width="240" alt="Enrollment Screen" /><br/>
      <strong>2. Reference Enrollment</strong><br/>
      <sub>Camera, on-screen pad, or gallery import</sub>
    </td>
    <td align="center" width="33%">
      <img src="documentation/screenshots/03_signature_pad_screen.png" width="240" alt="Signature Pad Screen" /><br/>
      <strong>3. On-Screen Signature Pad</strong><br/>
      <sub>Smooth finger/stylus drawing with stroke width</sub>
    </td>
  </tr>
  <tr>
    <td align="center" width="33%">
      <img src="documentation/screenshots/04_reference_review_screen.png" width="240" alt="Consistency Review Screen" /><br/>
      <strong>4. 3-Ref Consistency Review</strong><br/>
      <sub>Automatic outlier detection &amp; re-capture</sub>
    </td>
    <td align="center" width="33%">
      <img src="documentation/screenshots/05_result_accepted.png" width="240" alt="Accepted Result Screen" /><br/>
      <strong>5. Verification — Accepted</strong><br/>
      <sub>Similarity gauge (0.50 limit) &amp; AI input preview</sub>
    </td>
    <td align="center" width="33%">
      <img src="documentation/screenshots/06_result_rejected.png" width="240" alt="Rejected Result Screen" /><br/>
      <strong>6. Verification — Rejected</strong><br/>
      <sub>Clear non-match below 0.50 acceptance limit</sub>
    </td>
  </tr>
</table>

---

## Final Submission Deliverables

| Deliverable | File | Description |
|---|---|---|
| **Executed v3 Notebook** | [`Signature_Verification_Siamese_v3.ipynb`](Signature_Verification_Siamese_v3.ipynb) *(copy in [`deliverables/`](deliverables/Signature_Verification_Siamese_v3.ipynb))* | Complete runnable & executed pipeline: multi-dataset loading, `128×256` preprocessing, MobileNetV3Small Siamese architecture, training/evaluation, consistency check, TFLite benchmark, and mobile app asset verification. |
| **Final PDF Report** | [`deliverables/Signature_Verification_Final_Report.pdf`](deliverables/Signature_Verification_Final_Report.pdf) | 6-page academic report with architecture, methodology, v1→v3 progression, tables, plots, and mobile engineering verification. |
| **Final Release APK** | [`deliverables/signature-verification-final-arm64-release.apk`](deliverables/signature-verification-final-arm64-release.apk) | Signed release `arm64-v8a` Android APK (`46.7 MB`) bundling the v3 `float16` model (`1.95 MB`) and `0.50` acceptance score limit. |

---

## System Architecture

```mermaid
flowchart LR
    A["Flutter UI<br/>(Camera / Gallery Crop / Signature Pad)"] --> B["Android MethodChannel<br/>MainActivity.kt"]
    B --> C["OpenCV 4.13 Preprocessor<br/>Blur guard, Shadow div, Otsu,<br/>8-CC denoise, 128x256 canvas"]
    C --> D["Google LiteRT 1.4.2<br/>MobileNetV3Small Float16<br/>128D L2 Embedding"]
    D --> E["VerificationService (Dart)<br/>3-Ref Consistency + Mean Cosine<br/>Similarity vs 0.50 Limit"]
```

### Key Technical Highlights
- **Multi-Dataset Writer-Independent Training (`v3`):** Trained on **329 writers** across **CEDAR** (36 train), **BHSig260** (239 Bengali/Hindi train), and **ICDAR 2011** (54 Dutch train), while keeping CEDAR's **11 validation** and **8 test** writers strictly sealed and untouched.
- **Rectangular `128×256` OpenCV Contract:** Preserves wide horizontal signature strokes instead of squashing into a square, mirrored identically between Python and Android Kotlin ([`Preprocessor.kt`](mobile_app/android/app/src/main/kotlin/com/example/signature/signature_verification/Preprocessor.kt)).
- **Online Active Batch-All Triplet Loss:** Balanced multi-dataset PK mini-batches (`65%` same-writer skilled forgeries, `35%` random forgeries) with pre-preprocessing phone-camera degradation simulation (uneven lighting, shadow gradients, blur, sensor noise, JPEG compression).
- **100% Offline & Ephemeral Privacy:** Release manifest declares only `CAMERA` (**no `INTERNET` permission**). No accounts, backend, or database — reference embeddings and verification history live only in RAM and clear on reset or app close.

---

## Model Performance & Visual Results

### Sealed CEDAR Test Set (50 Random 3-Reference Draws per Writer)

| System / Test Condition | Aggregation | Dist. Thr | Val EER | Test Oracle EER | FAR | FRR | Accuracy | F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| HOG Baseline (`128×256`) | `min` | 0.3636 | 20.30% | 19.70% | 4.59% | 29.14% | 83.95% | 80.47% | 0.8829 |
| v1 Initial Model (`128×128`, CEDAR only) | `min` | 0.2122 | 17.34% | 20.72% | 20.24% | 21.61% | 79.12% | — | 0.8819 |
| **v3 Final (`128×256`) — CEDAR Clean** | **`mean`** | **0.2781** | **12.33%** | **17.94%** | **20.66%** | **16.29%** | **81.38%** | **80.76%** | **0.8981** |
| **v3 Final (`128×256`) — CEDAR Photo-Sim** | **`mean`** | **0.2808** | **12.59%** | **19.41%** | **17.50%** | **20.94%** | **80.89%** | **79.43%** | **0.8853** |
| v3 Final — ICDAR 2011 Held-Out (10 writers) | `mean` | 0.2781 | — | 22.41% | 35.75% | 12.11% | 75.11% | 76.44% | 0.8603 |
| v3 Final — BHSig260 Held-Out (20 writers) | `mean` | 0.2781 | — | 22.93% | 43.53% | 9.17% | 70.62% | 71.80% | 0.8551 |

> **App Acceptance Setting:** For practical interactive phone & finger-drawn pad usage, [`mobile_app/assets/config/verification_config.json`](mobile_app/assets/config/verification_config.json) configures the on-device acceptance limit to **0.50** cosine similarity (`accept_if_distance_leq = 0.50`), while preserving the validation-calibrated threshold (`0.2808`) as metadata.

### Preprocessing, Training, ROC & Quantization Figures

<p align="center">
  <img src="outputs/runs/v3/figures/v3_preprocessing_pipeline.png" width="96%" alt="128x256 Preprocessing Pipeline" /><br/>
  <em>Shared 128×256 OpenCV preprocessing on a clean scan vs. a degraded phone-photo simulation.</em>
</p>

<p align="center">
  <img src="outputs/runs/v3/figures/v3_training_curves.png" width="96%" alt="Stage 2 Training Curves" /><br/>
  <em>Stage 2 fine-tuning active triplet loss and CEDAR validation EER progression (clean vs. photo-sim).</em>
</p>

<p align="center">
  <img src="outputs/runs/v3/figures/v3_roc_and_distributions.png" width="96%" alt="ROC Curves and Similarity Distributions" /><br/>
  <em>Writer-independent 3-reference ROC curves across all test splits and CEDAR cosine similarity distributions.</em>
</p>

<p align="center">
  <img src="outputs/runs/v3/figures/v3_consistency_and_tflite.png" width="96%" alt="3-Ref Consistency and TFLite Quantization" /><br/>
  <em>3-reference consistency outlier detection (97.25% other-writer / 99.25% bad-photo) and TFLite quantization trade-offs (float16 selected: 1.95 MB, 2.44 ms desktop CPU).</em>
</p>

---

## Repository Layout

```text
.
├── Signature_Verification_Siamese_v3.ipynb  # Executed end-to-end v3 notebook (model + app verification)
├── requirements.txt                         # Python 3.13 dependencies
├── scripts/
│   ├── train_v3.py                          # Standalone v3 training, evaluation, and TFLite export script
│   └── prepare_debug_parity.py              # Generates debug/profile OpenCV parity stage fixtures
├── deliverables/
│   ├── Signature_Verification_Siamese_v3.ipynb
│   ├── Signature_Verification_Final_Report.pdf
│   └── signature-verification-final-arm64-release.apk
├── documentation/
│   ├── final_report/Signature_Verification_Final_Report.pdf
│   └── screenshots/                         # Flutter app UI screenshots
├── datasets/                                # Raw datasets (gitignored) & frozen CEDAR writer splits
├── outputs/                                 # Active v3 checkpoint, evaluation CSV/JSON, figures, TFLite exports
└── mobile_app/                              # Flutter (Dart/Riverpod) + Android Kotlin (OpenCV/LiteRT) app
```

---

## Getting Started

### 1. Run the ML Notebook (Python 3.13)
```powershell
python -m pip install -r requirements.txt
jupyter notebook Signature_Verification_Siamese_v3.ipynb
```
By default (`TRAIN_FROM_SCRATCH = False`), the notebook loads the trained v3 checkpoint (`outputs/runs/v3/checkpoints/encoder_v3.keras`) and runs full evaluation, plotting, consistency checks, TFLite benchmarks, and mobile app asset/parity verification in under a minute. Set `TRAIN_FROM_SCRATCH = True` (or run `python scripts/train_v3.py`) to retrain from scratch on CEDAR + BHSig260 + ICDAR 2011.

### 2. Build & Test the Flutter Android App
```powershell
cd mobile_app
flutter pub get
flutter analyze     # 0 issues
flutter test        # 18/18 unit & widget tests passing
flutter build apk --release --split-per-abi
```

---

## Disclaimer
Offline handwritten signature verification is an experimental decision-support tool and cannot serve as legal proof of identity or forgery.

# Offline Handwritten Signature Verification (v4)

![Flutter](https://img.shields.io/badge/Flutter-3.x-02569B?logo=flutter&logoColor=white)
![Android Kotlin](https://img.shields.io/badge/Android-Kotlin%20%2B%20OpenCV%204.13-3DDC84?logo=android&logoColor=white)
![LiteRT](https://img.shields.io/badge/On--Device-Google%20LiteRT%20Float16-FF6F00?logo=tensorflow&logoColor=white)
![Offline](https://img.shields.io/badge/Privacy-100%25%20Offline%20%7C%20No%20INTERNET-2E7D32)
![CEDAR Acc](https://img.shields.io/badge/CEDAR%20Accuracy-82.47%25-1565C0)
![Photo AUC](https://img.shields.io/badge/Phone--Photo%20AUC-0.8963-1565C0)

An end-to-end **writer-independent, few-shot handwritten signature verification** system trained with **TensorFlow/Keras** and deployed **100% offline on Android** using **Flutter**, **OpenCV 4.13**, and **Google LiteRT (TFLite `float16`)**.

Users enroll any unseen writer on-device with **three reference signatures** (guided camera capture, gallery photo import with interactive crop & 90° rotation, or an on-screen finger/stylus drawing pad), run an automatic 3-reference consistency check to detect outliers or blurry photos, and verify query signatures locally with **zero network permissions** and RAM-only session memory.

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
      <sub>Centroid similarity gauge (0.50 limit) &amp; AI preview</sub>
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
| **Executed v4 Notebook** | [`Signature_Verification_Siamese_v4.ipynb`](Signature_Verification_Siamese_v4.ipynb) *(copy in [`deliverables/`](deliverables/Signature_Verification_Siamese_v4.ipynb))* | Offline-ready runnable & executed pipeline: multi-dataset splits, `128×256` OpenCV contract, `MobileNetV3Small` + 1×4 Horizontal Spatial Pooling, Skilled-Weighted SupCon + Triplet, `centroid` scoring, TFLite benchmark, and Android parity audit. |
| **Final PDF Report** | [`deliverables/Signature_Verification_Final_Report.pdf`](deliverables/Signature_Verification_Final_Report.pdf) | 6-page academic report with v1→v4 progression, methodology, evaluation tables, plots, and offline mobile verification. |
| **Final Offline Release APK** | [`deliverables/signature-verification-final-arm64-release.apk`](deliverables/signature-verification-final-arm64-release.apk) | Release `arm64-v8a` Android APK (`47.1 MB`) bundling the v4 `float16` model (`2.37 MB`), `centroid` scoring, `0.50` acceptance limit, and verified **zero `INTERNET` permission** via `aapt2`. |

---

## System Architecture (100% Offline)

```mermaid
flowchart LR
    A["Flutter UI<br/>(Camera / Gallery Crop / Signature Pad)"] --> B["Android MethodChannel<br/>MainActivity.kt"]
    B --> C["OpenCV 4.13 Preprocessor<br/>Blur guard, Shadow div, Otsu,<br/>8-CC denoise, 128x256 canvas"]
    C --> D["Google LiteRT 1.4.2<br/>MobileNetV3Small + 1x4 Spatial Pool<br/>Float16 (2.37 MB) -> 128D L2"]
    D --> E["VerificationService (Dart)<br/>3-Ref Consistency + L2 Centroid<br/>Cosine Similarity vs 0.50 Limit"]
```

### Key Technical Highlights
- **1×4 Horizontal Spatial Pooling + Global Avg/Max Fusion (`v4`):** Preserves left-to-right signature stroke order instead of collapsing the feature map via global average pooling alone.
- **Skilled-Weighted SupCon + Active/Batch-Hard Triplet Loss:** Training-only dual metric loss weighting same-writer skilled forgeries `3×` stronger than random writers (`AdamW` + 2-epoch warmup + cosine decay) across **329 training writers** (**CEDAR** + **BHSig260** + **ICDAR 2011**), keeping CEDAR's **11 validation** and **8 test** writers strictly sealed.
- **L2-Normalized Centroid Scoring:** Compares each query against `normalize(r1 + r2 + r3)`, reaching **0.9521 CEDAR validation AUC** (`11.74%` EER).
- **Verified 100% Offline & Ephemeral Privacy:** Release APK audited with `aapt2 dump permissions` — requests **zero `INTERNET` or network permissions**. No accounts, backend, cloud SDK, or database; reference embeddings and history live strictly in RAM and clear when the app closes.

---

## Model Performance & Visual Results

### Sealed Writer-Independent Test Evaluation (50 Random 3-Ref Draws per Writer)

| System / Test Condition | Aggregation | Dist. Thr | Val EER | Test Oracle EER | FAR | FRR | Accuracy | F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| HOG Baseline (`128×256`) | `min` | 0.3636 | 20.30% | 19.70% | 4.59% | 29.14% | 83.95% | 80.47% | 0.8829 |
| v1 Initial (`128×128`, CEDAR only) | `min` | 0.2122 | 17.34% | 20.72% | 20.24% | 21.61% | 79.12% | — | 0.8819 |
| v3 GAP Triplet (`128×256`) — CEDAR Clean | `mean` | 0.2781 | 12.33% | 17.94% | 20.66% | 16.29% | 81.38% | 80.76% | 0.8981 |
| v3 GAP Triplet (`128×256`) — CEDAR Photo-Sim | `mean` | 0.2808 | 12.59% | 19.41% | 17.50% | 20.94% | 80.89% | 79.43% | 0.8853 |
| **v4 Spatial Pool + SupCon — CEDAR Clean** | **`centroid`** | **0.2735** | **11.74%** | **17.80%** | **16.97%** | **18.17%** | **82.47%** | **81.33%** | **0.8972** |
| **v4 Spatial Pool + SupCon — CEDAR Photo-Sim** | **`centroid`** | **0.2765** | **11.89%** | **18.02%** | **15.69%** | **19.68%** | **82.45%** | **81.03%** | **0.8963** |
| **v4 Spatial Pool + SupCon — BHSig260 Held-Out** | **`centroid`** | **0.2735** | — | **19.43%** | **22.79%** | **16.27%** | **79.89%** | **77.42%** | **0.8923** |
| **v4 Spatial Pool + SupCon — ICDAR 2011 Held-Out** | **`centroid`** | **0.2735** | — | **21.76%** | **34.83%** | **12.35%** | **75.50%** | **76.67%** | **0.8703** |

> **App Acceptance Setting:** For comfortable interactive phone & finger-drawn pad usage, [`mobile_app/assets/config/verification_config.json`](mobile_app/assets/config/verification_config.json) configures the on-device acceptance limit to **0.50** cosine similarity (`accept_if_distance_leq = 0.50`), while preserving the validation-calibrated threshold (`0.2765`) as metadata.

### Preprocessing, Training, ROC & Quantization Figures

<p align="center">
  <img src="outputs/runs/v4_supcon/figures/v4_preprocessing_pipeline.png" width="96%" alt="128x256 Preprocessing Pipeline" /><br/>
  <em>Shared 128×256 OpenCV preprocessing on a clean scan vs. a degraded phone-photo simulation.</em>
</p>

<p align="center">
  <img src="outputs/runs/v4_supcon/figures/v4_training_curves.png" width="96%" alt="v4 Stage 2 Training Curves" /><br/>
  <em>Stage 2 fine-tuning loss (SupCon + Triplet) and CEDAR validation ROC-AUC progression (0.9521 peak Val AUC).</em>
</p>

<p align="center">
  <img src="outputs/runs/v4_supcon/figures/v4_roc_and_distributions.png" width="96%" alt="v4 ROC Curves and Similarity Distributions" /><br/>
  <em>Writer-independent 3-reference centroid ROC curves across all test splits and CEDAR similarity distributions.</em>
</p>

<p align="center">
  <img src="outputs/runs/v4_supcon/figures/v4_consistency_and_tflite.png" width="96%" alt="v4 3-Ref Consistency and TFLite Quantization" /><br/>
  <em>3-reference consistency outlier detection and v4 TFLite quantization trade-offs (float16 selected: 2.37 MB, 2.63 ms desktop CPU).</em>
</p>

---

## Repository Layout

```text
.
├── Signature_Verification_Siamese_v4.ipynb  # Executed offline-ready v4 notebook (model + app verification)
├── requirements.txt                         # Python 3.13 dependencies
├── scripts/
│   ├── train_v4.py                          # Active v4 Spatial-Pooling + SupCon training & export script
│   ├── train_v3.py                          # Prior v3 baseline training script
│   └── prepare_debug_parity.py              # Generates debug/profile OpenCV parity stage fixtures
├── deliverables/
│   ├── Signature_Verification_Siamese_v4.ipynb
│   ├── Signature_Verification_Final_Report.pdf
│   └── signature-verification-final-arm64-release.apk
├── documentation/
│   ├── final_report/Signature_Verification_Final_Report.pdf
│   └── screenshots/                         # Flutter app UI screenshots
├── datasets/                                # Raw datasets (gitignored) & frozen CEDAR writer splits
├── outputs/                                 # Active v4 checkpoint, evaluation CSV/JSON, figures, TFLite exports
└── mobile_app/                              # 100% offline Flutter (Dart/Riverpod) + Android Kotlin (OpenCV/LiteRT) app
```

---

## Getting Started

### 1. Run the ML Notebook (Python 3.13)
```powershell
python -m pip install -r requirements.txt
jupyter notebook Signature_Verification_Siamese_v4.ipynb
```
By default (`TRAIN_FROM_SCRATCH = False`), the notebook runs **offline**, loading `outputs/runs/v4_supcon/checkpoints/encoder_v4_supcon.keras` and executing full evaluation, plotting, consistency checks, TFLite benchmarks, and Android asset/parity verification. Set `TRAIN_FROM_SCRATCH = True` (or run `python scripts/train_v4.py`) to retrain from scratch.

### 2. Build & Test the Offline Android App
```powershell
cd mobile_app
flutter pub get
flutter analyze     # 0 issues
flutter test        # 19/19 unit & widget tests passing
flutter build apk --release --split-per-abi
```

---

## Disclaimer
Offline handwritten signature verification is an experimental decision-support tool and cannot serve as legal proof of identity or forgery.

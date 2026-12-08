# Signature Verification Flutter App (100% Offline)

100% offline Android application for few-shot handwritten signature verification. Users enroll three reference signatures (via guided camera capture, gallery import with rotation-safe crop/rotate, or an on-screen drawing pad), review three-reference consistency with automatic outlier highlighting, and verify query signatures completely on-device.

The app loads the promoted **v4** multi-dataset `float16` TFLite model (`MobileNetV3Small` + 1×4 Horizontal Spatial Pooling + Global Avg/Max fusion) bundled at `assets/models/signature_encoder.tflite` (`2.37 MB`) and thresholds from `assets/config/verification_config.json` (**centroid** 3-reference aggregation, app acceptance similarity limit: **0.50**, consistency warning threshold: **0.4939**). On Android, a native Kotlin `MethodChannel` runs OpenCV `4.13` preprocessing (`128×256` grayscale NHWC normalized to `[-1, 1]`) and Google LiteRT `1.4.2` inference locally.

## Commands

```sh
flutter pub get
flutter analyze
flutter test
flutter build apk --release --split-per-abi
```

The app works completely offline (including Airplane Mode) with **zero `INTERNET` permission** in release builds. Reference embeddings live only in RAM for the current session.

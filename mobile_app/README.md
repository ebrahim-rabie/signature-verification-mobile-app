# Signature Verification Flutter App

Offline Android application for few-shot handwritten signature verification. Users enroll three reference signatures (via guided camera capture, gallery import with crop/rotate, or an on-screen drawing pad), review three-reference consistency with automatic outlier highlighting, and verify query signatures completely on-device.

The app loads the promoted **v3** multi-dataset `float16` TFLite model bundled at `assets/models/signature_encoder.tflite` and thresholds from `assets/config/verification_config.json` (app acceptance similarity limit: **0.50**, consistency warning threshold: **0.4080**). On Android, a native Kotlin `MethodChannel` runs OpenCV `4.13` preprocessing (`128×256` grayscale NHWC normalized to `[-1, 1]`) and Google LiteRT `1.4.2` inference locally.

## Commands

```sh
flutter pub get
flutter analyze
flutter test
flutter build apk --release --split-per-abi
```

The app works completely offline after installation with no `INTERNET` permission in release builds. Reference embeddings live only in RAM for the current session.

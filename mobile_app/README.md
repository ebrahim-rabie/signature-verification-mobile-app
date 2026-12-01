# Signature Verification Flutter App

The Flutter app captures or imports three reference signatures, checks their consistency, then verifies a fourth image against the CEDAR-trained embedding model. The references stay in memory for the current session.

The Flutter UI and session flow use the TFLite configuration in `assets/config/verification_config.json`. On Android, a method channel sends image paths to a native LiteRT interpreter and OpenCV preprocessor. The model expects grayscale 128x128 NHWC float32 inputs normalized to `[-1, 1]`.

## Run

```sh
flutter pub get
flutter run
```

The app works offline after installation. It uses the model bundled at `assets/models/signature_encoder.tflite`.

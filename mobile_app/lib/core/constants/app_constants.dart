class AppConstants {
  static const String appTitle = 'Offline Signature Verification';
  static const int requiredReferences = 3;
  static const int embeddingDimension = 128;
  static const int inputSize = 128;
  static const String modelAsset = 'assets/models/signature_encoder.tflite';
  static const String configAsset = 'assets/config/verification_config.json';
  static const String inferenceChannel =
      'com.example.signature.signature_verification/inference';

  static const double defaultDistanceThreshold = 0.21220022439956665;
  static const double defaultConsistencyThreshold = 0.5009900331497192;
}

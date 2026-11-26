class AppConstants {
  static const String appTitle = 'Offline Signature Verification';
  static const int requiredReferences = 3;
  static const int embeddingDimension = 128;
  static const int inputSize = 224;
  static const String modelAsset = 'assets/models/signature_model.onnx';
  static const String configAsset = 'assets/config/verification_config.json';
  static const String inferenceChannel =
      'com.example.signature.signature_verification/inference';

  static const double defaultAcceptThreshold = 0.80;
  static const double defaultRejectThreshold = 0.65;
  static const String defaultAggregation = 'mean';
}

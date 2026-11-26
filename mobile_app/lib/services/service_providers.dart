import 'package:flutter_riverpod/flutter_riverpod.dart';

import 'camera_service.dart';
import 'inference_service.dart';
import 'preprocessing_service.dart';
import 'verification_service.dart';

final cameraServiceProvider = Provider<CameraService>((ref) => CameraService());

final preprocessingServiceProvider =
    Provider<PreprocessingService>((ref) => PreprocessingService());

final embeddingServiceProvider = Provider<EmbeddingService>(
  (ref) => PlatformEmbeddingService(),
);

final verificationServiceProvider = FutureProvider<VerificationService>((ref) async {
  final config = await ref.watch(verificationConfigProvider.future);
  return VerificationService(config);
});

import 'package:flutter/services.dart';

import '../core/constants/app_constants.dart';
import '../models/signature_embedding.dart';

class EmbeddingException implements Exception {
  final String message;

  const EmbeddingException(this.message);

  @override
  String toString() => 'EmbeddingException: $message';
}

abstract class EmbeddingService {
  Future<void> initialize();
  Future<SignatureEmbedding> embed(String imagePath);
  Future<void> release();
}

class PlatformEmbeddingService implements EmbeddingService {
  final MethodChannel _channel;
  bool _initialized = false;

  PlatformEmbeddingService({MethodChannel? channel})
      : _channel = channel ?? const MethodChannel(AppConstants.inferenceChannel);

  @override
  Future<void> initialize() async {
    if (_initialized) {
      return;
    }
    try {
      final ok = await _channel.invokeMethod<bool>(
            'initialize',
            <String, dynamic>{'modelAsset': AppConstants.modelAsset},
          ) ??
          false;
      if (!ok) {
        throw const EmbeddingException(
          'The local model could not be loaded from app assets.',
        );
      }
      _initialized = true;
    } on PlatformException catch (error) {
      throw EmbeddingException(error.message ?? 'Model initialization failed.');
    }
  }

  @override
  Future<SignatureEmbedding> embed(String imagePath) async {
    await initialize();
    try {
      final dynamic raw = await _channel.invokeMethod<dynamic>(
        'infer',
        <String, dynamic>{'path': imagePath},
      );
      if (raw is! Map) {
        throw const EmbeddingException('Unexpected inference response.');
      }
      final qualityError = raw['qualityError'] as String?;
      if (qualityError != null && qualityError.isNotEmpty) {
        throw EmbeddingException(qualityError);
      }
      final values = (raw['embedding'] as List<dynamic>?)
              ?.map((value) => (value as num).toDouble())
              .toList() ??
          const <double>[];
      if (values.length != AppConstants.embeddingDimension) {
        throw EmbeddingException(
          'Expected ${AppConstants.embeddingDimension} dimensions, got ${values.length}.',
        );
      }
      return SignatureEmbedding(values);
    } on PlatformException catch (error) {
      throw EmbeddingException(error.message ?? 'Local inference failed.');
    }
  }

  @override
  Future<void> release() async {
    if (!_initialized) {
      return;
    }
    await _channel.invokeMethod<void>('release');
    _initialized = false;
  }
}

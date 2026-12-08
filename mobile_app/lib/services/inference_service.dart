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
  Future<DeviceBenchmark> benchmark(String imagePath, {int runs = 50});
  Future<DeviceParityReport> runParity();
  Future<void> release();
}

class DeviceBenchmark {
  final int runs;
  final double preprocessAverageMs;
  final double inferenceAverageMs;
  final double totalAverageMs;
  final int memoryPssKb;
  final int memoryPrivateDirtyKb;

  const DeviceBenchmark({
    required this.runs,
    required this.preprocessAverageMs,
    required this.inferenceAverageMs,
    required this.totalAverageMs,
    required this.memoryPssKb,
    required this.memoryPrivateDirtyKb,
  });

  factory DeviceBenchmark.fromMap(Map<dynamic, dynamic> data) =>
      DeviceBenchmark(
        runs: (data['runs'] as num).toInt(),
        preprocessAverageMs: (data['preprocess_avg_ms'] as num).toDouble(),
        inferenceAverageMs: (data['inference_avg_ms'] as num).toDouble(),
        totalAverageMs: (data['total_avg_ms'] as num).toDouble(),
        memoryPssKb: (data['memory_pss_kb'] as num).toInt(),
        memoryPrivateDirtyKb: (data['memory_private_dirty_kb'] as num).toInt(),
      );

  String format() => [
    'Runs: $runs (after one warm-up)',
    'Preprocessing average: ${preprocessAverageMs.toStringAsFixed(2)} ms',
    'Encoding average: ${inferenceAverageMs.toStringAsFixed(2)} ms',
    'Total average: ${totalAverageMs.toStringAsFixed(2)} ms',
    'Process memory (PSS): $memoryPssKb KB',
    'Private dirty memory: $memoryPrivateDirtyKb KB',
  ].join('\n');
}

class DeviceParitySample {
  final String file;
  final double maxAbsoluteDifference;
  final double meanAbsoluteDifference;
  final double cosineSimilarity;
  final double cosineDistance;
  final double maxPixelDifference;
  final double meanPixelDifference;
  final int differentPixels;
  final int pixelCount;
  final String firstDifferentStage;
  final String appPreprocessedPng;
  final String pythonPreprocessedPng;

  const DeviceParitySample({
    required this.file,
    required this.maxAbsoluteDifference,
    required this.meanAbsoluteDifference,
    required this.cosineSimilarity,
    required this.cosineDistance,
    required this.maxPixelDifference,
    required this.meanPixelDifference,
    required this.differentPixels,
    required this.pixelCount,
    required this.firstDifferentStage,
    required this.appPreprocessedPng,
    required this.pythonPreprocessedPng,
  });

  factory DeviceParitySample.fromMap(Map<dynamic, dynamic> data) {
    final pixels = data['pixel_difference'] as Map<dynamic, dynamic>;
    return DeviceParitySample(
      file: data['file'] as String,
      maxAbsoluteDifference: (data['max_abs_difference'] as num).toDouble(),
      meanAbsoluteDifference: (data['mean_abs_difference'] as num).toDouble(),
      cosineSimilarity: (data['cosine_similarity'] as num).toDouble(),
      cosineDistance: (data['cosine_distance'] as num).toDouble(),
      maxPixelDifference: (pixels['max_abs_difference'] as num).toDouble(),
      meanPixelDifference: (pixels['mean_abs_difference'] as num).toDouble(),
      differentPixels: (pixels['different_pixels'] as num).toInt(),
      pixelCount: (pixels['pixel_count'] as num).toInt(),
      firstDifferentStage: data['first_different_stage'] as String,
      appPreprocessedPng: data['app_preprocessed_png'] as String,
      pythonPreprocessedPng: data['python_preprocessed_png'] as String,
    );
  }

  String format() =>
      '$file\n  max |delta|: ${maxAbsoluteDifference.toStringAsExponential(4)}'
      '\n  mean |delta|: ${meanAbsoluteDifference.toStringAsExponential(4)}'
      '\n  cosine distance: ${cosineDistance.toStringAsExponential(4)}'
      '\n  cosine similarity: ${cosineSimilarity.toStringAsFixed(7)}'
      '\n  input pixel difference: $differentPixels/$pixelCount pixels; '
      'max ${maxPixelDifference.toStringAsFixed(0)}, '
      'mean ${meanPixelDifference.toStringAsFixed(6)}'
      '\n  first different stage: $firstDifferentStage'
      '\n  app PNG: $appPreprocessedPng'
      '\n  Python PNG: $pythonPreprocessedPng';
}

class DeviceParityReport {
  final List<DeviceParitySample> samples;
  final double maximumAbsoluteDifference;
  final String jsonPath;

  const DeviceParityReport({
    required this.samples,
    required this.maximumAbsoluteDifference,
    required this.jsonPath,
  });

  factory DeviceParityReport.fromMap(Map<dynamic, dynamic> data) =>
      DeviceParityReport(
        samples: (data['samples'] as List<dynamic>)
            .map(
              (sample) =>
                  DeviceParitySample.fromMap(sample as Map<dynamic, dynamic>),
            )
            .toList(),
        maximumAbsoluteDifference: (data['max_abs_difference'] as num)
            .toDouble(),
        jsonPath: data['json_path'] as String,
      );

  String format() => [
    'Android vs saved Python embeddings',
    'Overall maximum |delta|: '
        '${maximumAbsoluteDifference.toStringAsExponential(4)}',
    ...samples.map((sample) => sample.format()),
    'Full JSON: $jsonPath',
  ].join('\n');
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
      final ok =
          await _channel.invokeMethod<bool>('initialize', <String, dynamic>{
            'modelAsset': AppConstants.modelAsset,
          }) ??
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
      final values =
          (raw['embedding'] as List<dynamic>?)
              ?.map((value) => (value as num).toDouble())
              .toList() ??
          const <double>[];
      if (values.length != AppConstants.embeddingDimension) {
        throw EmbeddingException(
          'Expected ${AppConstants.embeddingDimension} dimensions, got ${values.length}.',
        );
      }
      final rawPreview = raw['previewPng'];
      final previewPng = rawPreview is Uint8List ? rawPreview : null;
      return SignatureEmbedding(values, previewPng: previewPng);
    } on PlatformException catch (error) {
      throw EmbeddingException(error.message ?? 'Local inference failed.');
    }
  }

  @override
  Future<DeviceBenchmark> benchmark(String imagePath, {int runs = 50}) async {
    await initialize();
    try {
      final data = await _channel.invokeMapMethod<dynamic, dynamic>(
        'benchmark',
        <String, dynamic>{'path': imagePath, 'runs': runs},
      );
      if (data == null) {
        throw const EmbeddingException('No benchmark result was returned.');
      }
      return DeviceBenchmark.fromMap(data);
    } on PlatformException catch (error) {
      throw EmbeddingException(error.message ?? 'Device benchmark failed.');
    }
  }

  @override
  Future<DeviceParityReport> runParity() async {
    await initialize();
    try {
      final data = await _channel.invokeMapMethod<dynamic, dynamic>(
        'runParity',
      );
      if (data == null) {
        throw const EmbeddingException('No parity result was returned.');
      }
      return DeviceParityReport.fromMap(data);
    } on PlatformException catch (error) {
      throw EmbeddingException(error.message ?? 'Android parity test failed.');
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

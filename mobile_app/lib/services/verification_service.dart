import 'dart:convert';

import 'package:flutter/foundation.dart';
import 'package:flutter/services.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../core/constants/app_constants.dart';
import '../models/signature_embedding.dart';
import '../models/verification_result.dart';

enum AggregationStrategy { min, mean, median, centroid }

class VerificationConfig {
  final double distanceThreshold;
  final double consistencyThreshold;
  final AggregationStrategy aggregation;

  const VerificationConfig({
    required this.distanceThreshold,
    required this.consistencyThreshold,
    required this.aggregation,
  });

  factory VerificationConfig.defaults() => const VerificationConfig(
    distanceThreshold: AppConstants.defaultDistanceThreshold,
    consistencyThreshold: AppConstants.defaultConsistencyThreshold,
    aggregation: AggregationStrategy.centroid,
  );
}

final verificationConfigProvider = FutureProvider<VerificationConfig>((
  ref,
) async {
  try {
    final text = await rootBundle.loadString(AppConstants.configAsset);
    final data = jsonDecode(text) as Map<String, dynamic>;
    final decision = data['decision'] as Map<String, dynamic>? ?? const {};
    final consistency =
        data['consistency_check'] as Map<String, dynamic>? ?? const {};
    final aggregationName = data['aggregation'] as String? ?? '';
    return VerificationConfig(
      distanceThreshold:
          (decision['accept_if_distance_leq'] as num?)?.toDouble() ??
          AppConstants.defaultDistanceThreshold,
      consistencyThreshold:
          (consistency['warn_if_max_avg_distance_gt'] as num?)?.toDouble() ??
          AppConstants.defaultConsistencyThreshold,
      aggregation: AggregationStrategy.values.firstWhere(
        (value) => value.name == aggregationName,
        orElse: () => AggregationStrategy.centroid,
      ),
    );
  } on Exception catch (error) {
    debugPrint(
      'Warning: Failed to load ${AppConstants.configAsset} ($error); '
      'using built-in default verification thresholds.',
    );
    return VerificationConfig.defaults();
  }
});

class VerificationService {
  final VerificationConfig config;

  const VerificationService(this.config);

  List<double> similarities(
    SignatureEmbedding query,
    List<SignatureEmbedding> references,
  ) {
    return references.map((reference) => query.dot(reference)).toList();
  }

  bool isDuplicateReference(
    SignatureEmbedding candidate,
    List<SignatureEmbedding> references, {
    double similarityThreshold = 0.9995,
  }) => references.any(
    (reference) => candidate.dot(reference) >= similarityThreshold,
  );

  List<double> distances(
    SignatureEmbedding query,
    List<SignatureEmbedding> references,
  ) {
    return similarities(
      query,
      references,
    ).map((similarity) => 1.0 - similarity).toList();
  }

  double aggregateDistance(
    SignatureEmbedding query,
    List<SignatureEmbedding> references,
  ) {
    if (references.isEmpty) {
      throw ArgumentError('At least one reference embedding is required.');
    }
    switch (config.aggregation) {
      case AggregationStrategy.min:
        final values = distances(query, references);
        return values.reduce((a, b) => a < b ? a : b);
      case AggregationStrategy.mean:
        final values = distances(query, references);
        return values.reduce((a, b) => a + b) / values.length;
      case AggregationStrategy.median:
        final values = distances(query, references);
        final sorted = List<double>.of(values)..sort();
        final middle = sorted.length ~/ 2;
        return sorted.length.isOdd
            ? sorted[middle]
            : (sorted[middle - 1] + sorted[middle]) / 2.0;
      case AggregationStrategy.centroid:
        final dim = references.first.values.length;
        final sum = List<double>.filled(dim, 0.0);
        for (final reference in references) {
          for (var i = 0; i < dim; i++) {
            sum[i] += reference.values[i];
          }
        }
        final centroid = SignatureEmbedding.normalized(sum);
        return 1.0 - query.dot(centroid);
    }
  }

  VerificationResult verify(
    SignatureEmbedding query,
    List<SignatureEmbedding> references,
  ) {
    if (references.length != AppConstants.requiredReferences) {
      throw ArgumentError(
        'Exactly ${AppConstants.requiredReferences} reference embeddings are required.',
      );
    }
    final distance = aggregateDistance(query, references);
    return VerificationResult(
      decision: distance <= config.distanceThreshold
          ? VerificationDecision.genuine
          : VerificationDecision.rejected,
      distance: distance,
      distanceThreshold: config.distanceThreshold,
      similarity: 1.0 - distance,
      similarities: similarities(query, references),
      queryPreviewPng: query.previewPng,
    );
  }

  ReferenceConsistency checkReferenceConsistency(
    List<SignatureEmbedding> references,
  ) {
    if (references.length < 2 ||
        references.length > AppConstants.requiredReferences) {
      throw ArgumentError('Two or three reference embeddings are required.');
    }
    final pairwiseDistances = <double>[];
    final averageDistances = List<double>.filled(references.length, 0.0);
    for (var i = 0; i < references.length; i++) {
      for (var j = i + 1; j < references.length; j++) {
        final distance = 1.0 - references[i].dot(references[j]);
        pairwiseDistances.add(distance);
        final contribution = distance / (references.length - 1);
        averageDistances[i] += contribution;
        averageDistances[j] += contribution;
      }
    }
    final consistencyScore =
        pairwiseDistances.reduce((a, b) => a + b) / pairwiseDistances.length;
    var outlier = 0;
    for (var index = 1; index < averageDistances.length; index++) {
      if (averageDistances[index] > averageDistances[outlier]) {
        outlier = index;
      }
    }
    final maximumAverageDistance = averageDistances[outlier];
    return ReferenceConsistency(
      pairwiseDistances: pairwiseDistances,
      averageDistances: averageDistances,
      consistencyScore: consistencyScore,
      maximumAverageDistance: maximumAverageDistance,
      outlierIndex:
          references.length == AppConstants.requiredReferences &&
              maximumAverageDistance > config.consistencyThreshold
          ? outlier
          : null,
      threshold: config.consistencyThreshold,
    );
  }
}

class ReferenceConsistency {
  final List<double> pairwiseDistances;
  final List<double> averageDistances;
  final double consistencyScore;
  final double maximumAverageDistance;
  final int? outlierIndex;
  final double threshold;

  const ReferenceConsistency({
    required this.pairwiseDistances,
    required this.averageDistances,
    required this.consistencyScore,
    required this.maximumAverageDistance,
    required this.outlierIndex,
    required this.threshold,
  });

  bool get hasWarning => outlierIndex != null;
}

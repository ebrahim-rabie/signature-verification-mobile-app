import 'dart:convert';

import 'package:flutter/services.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../core/constants/app_constants.dart';
import '../models/signature_embedding.dart';
import '../models/verification_result.dart';

enum AggregationStrategy { max, mean, meanTemplate, consistencyAware }

class VerificationConfig {
  final double acceptThreshold;
  final double rejectThreshold;
  final AggregationStrategy aggregation;

  const VerificationConfig({
    required this.acceptThreshold,
    required this.rejectThreshold,
    required this.aggregation,
  });

  factory VerificationConfig.defaults() => const VerificationConfig(
        acceptThreshold: AppConstants.defaultAcceptThreshold,
        rejectThreshold: AppConstants.defaultRejectThreshold,
        aggregation: AggregationStrategy.mean,
      );
}

final verificationConfigProvider = FutureProvider<VerificationConfig>((ref) async {
  try {
    final text = await rootBundle.loadString(AppConstants.configAsset);
    final data = jsonDecode(text) as Map<String, dynamic>;
    final aggregationName = data['aggregation'] as String? ?? '';
    return VerificationConfig(
      acceptThreshold:
          (data['acceptThreshold'] as num?)?.toDouble() ??
              AppConstants.defaultAcceptThreshold,
      rejectThreshold:
          (data['rejectThreshold'] as num?)?.toDouble() ??
              AppConstants.defaultRejectThreshold,
      aggregation: AggregationStrategy.values.firstWhere(
        (value) => value.name == aggregationName,
        orElse: () => AggregationStrategy.mean,
      ),
    );
  } on Exception {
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

  double aggregate(
    SignatureEmbedding query,
    List<SignatureEmbedding> references,
  ) {
    final scores = similarities(query, references);
    if (scores.isEmpty) {
      return 0.0;
    }
    switch (config.aggregation) {
      case AggregationStrategy.max:
        return scores.reduce((a, b) => a > b ? a : b);
      case AggregationStrategy.mean:
        return scores.reduce((a, b) => a + b) / scores.length;
      case AggregationStrategy.meanTemplate:
        final template = _meanTemplate(references);
        return template == null ? 0.0 : query.dot(template);
      case AggregationStrategy.consistencyAware:
        final mean = scores.reduce((a, b) => a + b) / scores.length;
        final consistency = _referenceConsistency(references);
        return mean * (0.5 + 0.5 * consistency);
    }
  }

  VerificationResult verify(
    SignatureEmbedding query,
    List<SignatureEmbedding> references,
  ) {
    final score = aggregate(query, references);
    final decision = score >= config.acceptThreshold
        ? VerificationDecision.genuine
        : score < config.rejectThreshold
            ? VerificationDecision.rejected
            : VerificationDecision.review;
    return VerificationResult(
      decision: decision,
      score: score,
      similarities: similarities(query, references),
    );
  }

  SignatureEmbedding? _meanTemplate(List<SignatureEmbedding> references) {
    if (references.isEmpty) {
      return null;
    }
    final length = references.first.dimension;
    final sum = List<double>.filled(length, 0.0);
    for (final reference in references) {
      for (var i = 0; i < length && i < reference.dimension; i++) {
        sum[i] += reference.values[i];
      }
    }
    return SignatureEmbedding.normalized(sum);
  }

  double _referenceConsistency(List<SignatureEmbedding> references) {
    if (references.length < 2) {
      return 1.0;
    }
    var total = 0.0;
    var pairs = 0;
    for (var i = 0; i < references.length; i++) {
      for (var j = i + 1; j < references.length; j++) {
        total += references[i].dot(references[j]);
        pairs++;
      }
    }
    final average = pairs == 0 ? 0.0 : total / pairs;
    return average.clamp(0.0, 1.0);
  }
}

import 'dart:typed_data';

enum VerificationDecision { genuine, rejected }

class VerificationResult {
  final VerificationDecision decision;
  final double distance;
  final double distanceThreshold;
  final double similarity;
  final List<double> similarities;
  final Uint8List? queryPreviewPng;
  final DateTime checkedAt;

  VerificationResult({
    required this.decision,
    required this.distance,
    required this.distanceThreshold,
    required this.similarity,
    required this.similarities,
    this.queryPreviewPng,
    DateTime? checkedAt,
  }) : checkedAt = checkedAt ?? DateTime.now();

  double get score => similarity;

  double get similarityThreshold => 1.0 - distanceThreshold;

  String get strengthLabel {
    final margin = distanceThreshold - distance;
    if (decision == VerificationDecision.genuine) {
      return margin >= 0.06 ? 'Strong match' : 'Borderline match';
    }
    return (-margin) >= 0.06 ? 'Clear non-match' : 'Borderline non-match';
  }

  String get decisionLabel => switch (decision) {
        VerificationDecision.genuine => 'Model match',
        VerificationDecision.rejected => 'Model non-match',
      };

  String get explanation => switch (decision) {
        VerificationDecision.genuine =>
          'The measured distance is within the model threshold. This is not proof of identity.',
        VerificationDecision.rejected =>
          'The measured distance is outside the model threshold. This is not proof of forgery.',
      };
}

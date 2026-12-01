enum VerificationDecision { genuine, rejected }

class VerificationResult {
  final VerificationDecision decision;
  final double distance;
  final double distanceThreshold;
  final double similarity;
  final List<double> similarities;

  const VerificationResult({
    required this.decision,
    required this.distance,
    required this.distanceThreshold,
    required this.similarity,
    required this.similarities,
  });

  double get score => similarity;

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

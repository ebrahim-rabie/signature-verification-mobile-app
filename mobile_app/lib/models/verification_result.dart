enum VerificationDecision { genuine, rejected, review }

class VerificationResult {
  final VerificationDecision decision;
  final double score;
  final List<double> similarities;

  const VerificationResult({
    required this.decision,
    required this.score,
    required this.similarities,
  });

  String get decisionLabel => switch (decision) {
        VerificationDecision.genuine => 'Genuine',
        VerificationDecision.rejected => 'Rejected',
        VerificationDecision.review => 'Review',
      };

  String get explanation => switch (decision) {
        VerificationDecision.genuine =>
          'The signature is sufficiently similar to the enrolled references.',
        VerificationDecision.rejected =>
          'The signature is not similar enough to the enrolled references.',
        VerificationDecision.review =>
          'The similarity is inconclusive. Consider capturing another sample.',
      };
}

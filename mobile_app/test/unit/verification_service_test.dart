import 'package:flutter_test/flutter_test.dart';
import 'package:signature_verification/models/signature_embedding.dart';
import 'package:signature_verification/models/verification_result.dart';
import 'package:signature_verification/services/verification_service.dart';

VerificationService _service({
  double accept = 0.8,
  double reject = 0.6,
  AggregationStrategy aggregation = AggregationStrategy.mean,
}) {
  return VerificationService(
    VerificationConfig(
      acceptThreshold: accept,
      rejectThreshold: reject,
      aggregation: aggregation,
    ),
  );
}

List<double> _axis(int index) =>
    List<double>.generate(128, (i) => i == index ? 1.0 : 0.0);

void main() {
  test('normalized embeddings keep unit length', () {
    final embedding = SignatureEmbedding.normalized(List<double>.filled(128, 2));
    expect(embedding.dot(embedding), closeTo(1.0, 1e-5));
  });

  test('identical references yield a genuine decision', () {
    final service = _service();
    final reference = SignatureEmbedding(_axis(0));
    final result = service.verify(reference, [reference, reference, reference]);
    expect(result.decision, VerificationDecision.genuine);
    expect(result.score, closeTo(1.0, 1e-6));
  });

  test('orthogonal samples yield a rejected decision', () {
    final service = _service();
    final reference = SignatureEmbedding(_axis(0));
    final query = SignatureEmbedding(_axis(1));
    expect(service.verify(query, [reference, reference, reference]).decision,
        VerificationDecision.rejected);
  });

  test('intermediate similarity yields a review decision', () {
    final service = _service();
    final reference = SignatureEmbedding(_axis(0));
    final query = SignatureEmbedding.normalized([
      1.0,
      1.0,
      ...List<double>.filled(126, 0.0),
    ]);
    final result = service.verify(query, [reference, reference, reference]);
    expect(result.decision, VerificationDecision.review);
  });

  test('aggregation strategies use the same reference set', () {
    final references = [
      SignatureEmbedding(_axis(0)),
      SignatureEmbedding(_axis(1)),
      SignatureEmbedding(_axis(2)),
    ];
    final query = SignatureEmbedding(_axis(0));
    final max = _service(aggregation: AggregationStrategy.max)
        .aggregate(query, references);
    final mean = _service(aggregation: AggregationStrategy.mean)
        .aggregate(query, references);
    expect(max, closeTo(1.0, 1e-6));
    expect(mean, closeTo(1.0 / 3.0, 1e-6));
  });
}

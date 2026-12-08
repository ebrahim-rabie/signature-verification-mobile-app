import 'package:flutter_test/flutter_test.dart';
import 'package:signature_verification/models/signature_embedding.dart';
import 'package:signature_verification/models/verification_result.dart';
import 'package:signature_verification/services/verification_service.dart';

VerificationService _service({
  double threshold = 0.21,
  double consistencyThreshold = 0.50,
  AggregationStrategy aggregation = AggregationStrategy.min,
}) {
  return VerificationService(
    VerificationConfig(
      distanceThreshold: threshold,
      consistencyThreshold: consistencyThreshold,
      aggregation: aggregation,
    ),
  );
}

List<double> _axis(int index) =>
    List<double>.generate(128, (i) => i == index ? 1.0 : 0.0);

void main() {
  test('normalized embeddings keep unit length', () {
    final embedding = SignatureEmbedding.normalized(
      List<double>.filled(128, 2),
    );
    expect(embedding.dot(embedding), closeTo(1.0, 1e-5));
  });

  test('identical references yield a genuine decision at zero distance', () {
    final service = _service();
    final reference = SignatureEmbedding(_axis(0));
    final result = service.verify(reference, [reference, reference, reference]);
    expect(result.decision, VerificationDecision.genuine);
    expect(result.distance, closeTo(0.0, 1e-6));
    expect(result.similarity, closeTo(1.0, 1e-6));
  });

  test(
    'orthogonal query is rejected above the calibrated distance threshold',
    () {
      final service = _service();
      final reference = SignatureEmbedding(_axis(0));
      final query = SignatureEmbedding(_axis(1));
      final result = service.verify(query, [reference, reference, reference]);
      expect(result.decision, VerificationDecision.rejected);
      expect(result.distance, closeTo(1.0, 1e-6));
    },
  );

  test('a distance equal to the threshold is accepted', () {
    final reference = SignatureEmbedding(_axis(0));
    final query = SignatureEmbedding(<double>[
      0.8,
      0.6,
      ...List<double>.filled(126, 0),
    ]);
    final boundary = _service().aggregateDistance(query, [
      reference,
      reference,
      reference,
    ]);
    final service = _service(threshold: boundary);
    final result = service.verify(query, [reference, reference, reference]);
    expect(result.distance, boundary);
    expect(result.decision, VerificationDecision.genuine);
  });

  test('minimum distance aggregation works as expected', () {
    final references = [
      SignatureEmbedding(_axis(0)),
      SignatureEmbedding(_axis(1)),
      SignatureEmbedding(_axis(2)),
    ];
    final query = SignatureEmbedding(_axis(0));
    expect(_service(aggregation: AggregationStrategy.min).aggregateDistance(query, references), closeTo(0.0, 1e-6));
  });

  test('mean distance aggregation matches the exported v3 config', () {
    final references = [
      SignatureEmbedding(_axis(0)),
      SignatureEmbedding(_axis(1)),
      SignatureEmbedding(_axis(2)),
    ];
    final query = SignatureEmbedding(_axis(0));
    expect(
      _service(aggregation: AggregationStrategy.mean).aggregateDistance(query, references),
      closeTo(2.0 / 3.0, 1e-6),
    );
  });

  test('centroid distance aggregation matches L2-normalized reference mean', () {
    final references = [
      SignatureEmbedding(_axis(0)),
      SignatureEmbedding(_axis(0)),
      SignatureEmbedding(_axis(1)),
    ];
    // sum = (2, 1, 0, ...), norm = sqrt(5) -> centroid = (2/sqrt(5), 1/sqrt(5), ...)
    final query = SignatureEmbedding(_axis(0));
    final expectedDistance = 1.0 - (2.0 / 2.23606797749979);
    expect(
      _service(
        aggregation: AggregationStrategy.centroid,
      ).aggregateDistance(query, references),
      closeTo(expectedDistance, 1e-6),
    );
  });

  test('consistency check identifies the reference unlike the other two', () {
    final service = _service(consistencyThreshold: 0.8);
    final references = [
      SignatureEmbedding(_axis(0)),
      SignatureEmbedding(_axis(0)),
      SignatureEmbedding(_axis(1)),
    ];
    final result = service.checkReferenceConsistency(references);
    expect(result.hasWarning, isTrue);
    expect(result.outlierIndex, 2);
    expect(result.consistencyScore, closeTo(2.0 / 3.0, 1e-6));
  });

  test('consistency score works with two references', () {
    final result = _service().checkReferenceConsistency([
      SignatureEmbedding(_axis(0)),
      SignatureEmbedding(_axis(1)),
    ]);
    expect(result.consistencyScore, closeTo(1.0, 1e-6));
    expect(result.averageDistances, everyElement(closeTo(1.0, 1e-6)));
    expect(result.hasWarning, isFalse);
  });

  test('default config accepts similarity >= 0.50 and rejects below 0.50', () {
    final service = VerificationService(VerificationConfig.defaults());
    expect(service.config.distanceThreshold, closeTo(0.5, 1e-6));
    final reference = SignatureEmbedding(_axis(0));

    // dot product = 0.50 -> similarity = 0.50, distance = 0.50 (accepted)
    final atBoundary = SignatureEmbedding(<double>[
      0.5,
      0.8660254037844386,
      ...List<double>.filled(126, 0),
    ]);
    final accepted = service.verify(atBoundary, [
      reference,
      reference,
      reference,
    ]);
    expect(accepted.similarity, closeTo(0.5, 1e-6));
    expect(accepted.decision, VerificationDecision.genuine);

    // dot product = 0.49 -> similarity = 0.49, distance = 0.51 (rejected)
    final belowBoundary = SignatureEmbedding(<double>[
      0.49,
      0.8717224328878993,
      ...List<double>.filled(126, 0),
    ]);
    final rejected = service.verify(belowBoundary, [
      reference,
      reference,
      reference,
    ]);
    expect(rejected.similarity, closeTo(0.49, 1e-6));
    expect(rejected.decision, VerificationDecision.rejected);
  });

  test('near-identical embedding is detected as a duplicate reference', () {
    final reference = SignatureEmbedding(_axis(0));
    expect(_service().isDuplicateReference(reference, [reference]), isTrue);
    expect(
      _service().isDuplicateReference(SignatureEmbedding(_axis(1)), [
        reference,
      ]),
      isFalse,
    );
  });
}

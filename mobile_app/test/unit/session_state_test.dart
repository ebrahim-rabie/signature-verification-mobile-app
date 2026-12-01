import 'package:flutter_test/flutter_test.dart';
import 'package:signature_verification/models/signature_embedding.dart';
import 'package:signature_verification/state/enrollment_session.dart';

void main() {
  test('session requires exactly three references', () {
    final controller = SessionController();
    final embedding = SignatureEmbedding(List<double>.filled(128, 0.1));

    expect(controller.state.isComplete, isFalse);
    for (var index = 0; index < 3; index++) {
      controller.addReference(embedding);
    }
    expect(controller.state.isComplete, isTrue);
    controller.addReference(embedding);
    expect(controller.state.referenceCount, 3);
  });

  test('reset clears references and result', () {
    final controller = SessionController();
    controller.addReference(SignatureEmbedding(List<double>.filled(128, 0.2)));
    controller.reset();
    expect(controller.state.referenceCount, 0);
    expect(controller.state.lastResult, isNull);
  });

  test(
    'reset clears references and photo tips state for a fresh enrollment',
    () {
      final controller = SessionController();
      controller.markPhotoTipsSeen();
      controller.addReference(
        SignatureEmbedding(List<double>.filled(128, 0.2)),
      );
      controller.reset();
      expect(controller.state.referenceCount, 0);
      expect(controller.state.hasSeenPhotoTips, isFalse);
    },
  );
}

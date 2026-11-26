import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../core/constants/app_constants.dart';
import '../models/signature_embedding.dart';
import '../models/verification_result.dart';

class EnrollmentSession {
  final List<SignatureEmbedding> references;
  final VerificationResult? lastResult;

  const EnrollmentSession({
    this.references = const <SignatureEmbedding>[],
    this.lastResult,
  });

  bool get isComplete => references.length == AppConstants.requiredReferences;
  int get referenceCount => references.length;
  int get captureIndex => (references.length + 1).clamp(1, AppConstants.requiredReferences);
}

class SessionController extends StateNotifier<EnrollmentSession> {
  SessionController() : super(const EnrollmentSession());

  void addReference(SignatureEmbedding embedding) {
    if (state.isComplete) {
      return;
    }
    state = EnrollmentSession(
      references: <SignatureEmbedding>[...state.references, embedding],
    );
  }

  void removeLastReference() {
    if (state.references.isEmpty) {
      return;
    }
    state = EnrollmentSession(
      references: List<SignatureEmbedding>.of(state.references)
        ..removeLast(),
    );
  }

  void setResult(VerificationResult result) {
    state = EnrollmentSession(
      references: state.references,
      lastResult: result,
    );
  }

  void clearResult() {
    state = EnrollmentSession(references: state.references);
  }

  void reset() {
    state = const EnrollmentSession();
  }
}

final sessionControllerProvider =
    StateNotifierProvider<SessionController, EnrollmentSession>(
  (ref) => SessionController(),
);

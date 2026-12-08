import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../core/constants/app_constants.dart';
import '../models/signature_embedding.dart';
import '../models/verification_result.dart';

class EnrollmentSession {
  final List<SignatureEmbedding> references;
  final VerificationResult? lastResult;
  final List<VerificationResult> history;
  final bool hasSeenPhotoTips;

  const EnrollmentSession({
    this.references = const <SignatureEmbedding>[],
    this.lastResult,
    this.history = const <VerificationResult>[],
    this.hasSeenPhotoTips = false,
  });

  bool get isComplete => references.length == AppConstants.requiredReferences;
  int get referenceCount => references.length;
  int get captureIndex =>
      (references.length + 1).clamp(1, AppConstants.requiredReferences);
}

class SessionController extends StateNotifier<EnrollmentSession> {
  SessionController() : super(const EnrollmentSession());

  void addReference(SignatureEmbedding embedding) {
    if (state.isComplete) {
      return;
    }
    state = EnrollmentSession(
      references: <SignatureEmbedding>[...state.references, embedding],
      history: state.history,
      hasSeenPhotoTips: state.hasSeenPhotoTips,
    );
  }

  void replaceReferenceAt(int index, SignatureEmbedding embedding) {
    if (index < 0 || index >= state.references.length) {
      return;
    }
    final updated = List<SignatureEmbedding>.of(state.references);
    updated[index] = embedding;
    state = EnrollmentSession(
      references: updated,
      hasSeenPhotoTips: state.hasSeenPhotoTips,
    );
  }

  void removeLastReference() {
    if (state.references.isEmpty) {
      return;
    }
    state = EnrollmentSession(
      references: List<SignatureEmbedding>.of(state.references)..removeLast(),
      hasSeenPhotoTips: state.hasSeenPhotoTips,
    );
  }

  void removeReferenceAt(int index) {
    if (index < 0 || index >= state.references.length) {
      return;
    }
    final references = List<SignatureEmbedding>.of(state.references)
      ..removeAt(index);
    state = EnrollmentSession(
      references: references,
      hasSeenPhotoTips: state.hasSeenPhotoTips,
    );
  }

  void setResult(VerificationResult result) {
    final updatedHistory = <VerificationResult>[
      result,
      ...state.history,
    ].take(10).toList();
    state = EnrollmentSession(
      references: state.references,
      lastResult: result,
      history: updatedHistory,
      hasSeenPhotoTips: state.hasSeenPhotoTips,
    );
  }

  void clearResult() {
    state = EnrollmentSession(
      references: state.references,
      history: state.history,
      hasSeenPhotoTips: state.hasSeenPhotoTips,
    );
  }

  void markPhotoTipsSeen() {
    if (state.hasSeenPhotoTips) return;
    state = EnrollmentSession(
      references: state.references,
      lastResult: state.lastResult,
      history: state.history,
      hasSeenPhotoTips: true,
    );
  }

  void reset() {
    state = const EnrollmentSession();
  }
}

final sessionControllerProvider =
    StateNotifierProvider<SessionController, EnrollmentSession>(
      (ref) => SessionController(),
    );

import 'dart:async';

import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../core/constants/app_constants.dart';
import '../services/camera_service.dart';
import '../services/inference_service.dart';
import '../services/service_providers.dart';
import '../services/verification_service.dart';
import '../state/enrollment_session.dart';
import '../widgets/session_actions.dart';
import '../widgets/signature_flow_components.dart';
import 'photo_resize_screen.dart';
import 'photo_tips_screen.dart';
import 'reference_review_screen.dart';
import 'signature_pad_screen.dart';

class EnrollmentScreen extends ConsumerStatefulWidget {
  const EnrollmentScreen({super.key});

  @override
  ConsumerState<EnrollmentScreen> createState() => _EnrollmentScreenState();
}

class _EnrollmentScreenState extends ConsumerState<EnrollmentScreen> {
  String? _path;
  bool _busy = false;
  bool _permissionDenied = false;
  String? _message;
  String? _bannerTitle;
  bool _bannerIsGood = false;
  String? _busyMessage;
  bool _completed = false;
  ReferenceConsistency? _consistency;
  late final CameraService _cameraService;

  @override
  void initState() {
    super.initState();
    _cameraService = ref.read(cameraServiceProvider);
  }

  @override
  void dispose() {
    final pendingPath = _path;
    if (pendingPath != null) {
      unawaited(_cameraService.deleteTemporary(pendingPath));
    }
    super.dispose();
  }

  Future<bool> _showPhotoTips() async {
    final session = ref.read(sessionControllerProvider);
    if (session.hasSeenPhotoTips) return true;
    final accepted = await Navigator.of(context).push<bool>(
      MaterialPageRoute<bool>(builder: (_) => const PhotoTipsScreen()),
    );
    if (accepted == true && mounted) {
      ref.read(sessionControllerProvider.notifier).markPhotoTipsSeen();
      return true;
    }
    return false;
  }

  Future<void> _pick({required bool fromCamera}) async {
    if (_busy || _completed) return;
    if (fromCamera && !await _showPhotoTips()) return;
    if (!mounted) return;
    setState(() {
      _busy = true;
      _busyMessage = fromCamera ? 'Opening camera…' : 'Opening gallery…';
      _permissionDenied = false;
      _message = null;
      _bannerTitle = null;
      _bannerIsGood = false;
    });
    final service = ref.read(cameraServiceProvider);
    final navigator = Navigator.of(context);
    final outcome = fromCamera
        ? await service.capture(
            navigator,
            step: ref.read(sessionControllerProvider).captureIndex,
          )
        : await service.importImage();
    final result = outcome.result;
    String? selectedPath = result?.path;
    if (result != null && mounted) {
      selectedPath = await Navigator.of(context).push<String>(
        MaterialPageRoute<String>(
          builder: (_) => PhotoResizeScreen(imagePath: result.path),
        ),
      );
      await service.deleteTemporary(result.path);
    }
    if (!mounted) {
      if (selectedPath != null) await service.deleteTemporary(selectedPath);
      return;
    }
    if (selectedPath != null && _path != null && _path != selectedPath) {
      await service.deleteTemporary(_path!);
      if (!mounted) return;
    }
    setState(() {
      _busy = false;
      _busyMessage = null;
      if (selectedPath != null) {
        _path = selectedPath;
      } else {
        _permissionDenied = outcome.status == CaptureStatus.permissionDenied;
        _bannerIsGood = false;
        _bannerTitle = _permissionDenied
            ? 'Permission needed'
            : 'Check this photo';
        _message = switch (outcome.status) {
          CaptureStatus.cancelled when result != null =>
            'Photo adjustment cancelled.',
          CaptureStatus.cancelled => 'Capture cancelled. No image was added.',
          CaptureStatus.permissionDenied => outcome.message,
          CaptureStatus.failed => outcome.message,
          CaptureStatus.success => 'Photo adjustment cancelled.',
        };
      }
    });
  }

  Future<void> _drawSignature() async {
    if (_busy || _completed) return;
    final drawnPath = await Navigator.of(context).push<String>(
      MaterialPageRoute<String>(
        builder: (_) => SignaturePadScreen(
          step: ref.read(sessionControllerProvider).captureIndex,
          total: AppConstants.requiredReferences,
          stepLabel: 'Reference',
        ),
      ),
    );
    if (!mounted) {
      if (drawnPath != null) {
        await ref.read(cameraServiceProvider).deleteTemporary(drawnPath);
      }
      return;
    }
    if (drawnPath != null) {
      if (_path != null && _path != drawnPath) {
        await ref.read(cameraServiceProvider).deleteTemporary(_path!);
      }
      if (!mounted) return;
      setState(() {
        _path = drawnPath;
        _permissionDenied = false;
        _message = null;
        _bannerTitle = null;
        _bannerIsGood = false;
      });
    }
  }

  Future<void> _useSignature() async {
    if (_busy) return;
    final path = _path;
    if (path == null) return;
    setState(() {
      _busy = true;
      _busyMessage = 'Checking the photo on this phone…';
      _message = null;
      _bannerTitle = null;
      _bannerIsGood = false;
    });

    final issue = await ref
        .read(preprocessingServiceProvider)
        .checkQuality(path);
    if (issue != null) {
      if (!mounted) return;
      setState(() {
        _busy = false;
        _busyMessage = null;
        _bannerTitle = 'Check this photo';
        _bannerIsGood = false;
        _message = issue;
      });
      return;
    }

    try {
      final embedding = await ref.read(embeddingServiceProvider).embed(path);
      final verifier = await ref.read(verificationServiceProvider.future);
      final sessionController = ref.read(sessionControllerProvider.notifier);
      final current = ref.read(sessionControllerProvider);
      final duplicate = verifier.isDuplicateReference(
        embedding,
        current.references,
      );
      if (duplicate) {
        if (!mounted) return;
        setState(() {
          _busy = false;
          _busyMessage = null;
          _bannerTitle = 'Check this photo';
          _bannerIsGood = false;
          _message =
              'This image is almost identical to a saved reference. Retake it.';
        });
        return;
      }

      sessionController.addReference(embedding);
      final session = ref.read(sessionControllerProvider);
      if (session.referenceCount >= 2) {
        _consistency = verifier.checkReferenceConsistency(session.references);
      }
      var completed = session.isComplete;
      String? message =
          'Reference ${session.referenceCount} of '
          '${AppConstants.requiredReferences} saved.';
      String? bannerTitle = 'Reference saved';
      var bannerIsGood = true;

      final consistency = _consistency;
      if (session.isComplete && consistency != null) {
        if (!mounted) return;
        final action = await Navigator.of(context).push<ReferenceReviewAction>(
          MaterialPageRoute<ReferenceReviewAction>(
            builder: (_) => ReferenceReviewScreen(
              consistency: consistency,
              previews: session.references.map((r) => r.previewPng).toList(),
            ),
          ),
        );
        if (!mounted) return;
        if (action == ReferenceReviewAction.recaptureOutlier) {
          final outlier = consistency.outlierIndex;
          if (outlier == null) return;
          sessionController.removeReferenceAt(outlier);
          completed = false;
          _consistency = verifier.checkReferenceConsistency(
            ref.read(sessionControllerProvider).references,
          );
          bannerTitle = 'Reference removed';
          bannerIsGood = false;
          message = 'Reference ${outlier + 1} removed. Capture a replacement.';
        } else if (action == ReferenceReviewAction.continueAnyway) {
          bannerTitle = 'Consistency warning';
          bannerIsGood = false;
          message = 'Saved with a consistency warning.';
        } else if (action == ReferenceReviewAction.finish) {
          bannerTitle = null;
          bannerIsGood = true;
          message = null;
        } else {
          sessionController.removeLastReference();
          completed = false;
          _consistency = ref.read(sessionControllerProvider).referenceCount >= 2
              ? verifier.checkReferenceConsistency(
                  ref.read(sessionControllerProvider).references,
                )
              : null;
          bannerTitle = 'Review cancelled';
          bannerIsGood = false;
          message = 'Review cancelled. Capture the last reference again.';
        }
      } else if (session.isComplete) {
        bannerTitle = null;
        bannerIsGood = true;
        message = null;
      }

      await ref.read(cameraServiceProvider).deleteTemporary(path);
      if (!mounted) return;
      setState(() {
        _busy = false;
        _busyMessage = null;
        _path = null;
        _completed = completed;
        _bannerTitle = bannerTitle;
        _bannerIsGood = bannerIsGood;
        _message = message;
      });
    } on EmbeddingException catch (error) {
      if (!mounted) return;
      setState(() {
        _busy = false;
        _busyMessage = null;
        _bannerTitle = 'Check this photo';
        _bannerIsGood = false;
        _message = error.message;
      });
    }
  }

  Future<void> _replaceReference(int index) async {
    if (_busy) return;
    final confirmed = await showDialog<bool>(
      context: context,
      builder: (context) => AlertDialog(
        title: Text('Replace reference ${index + 1}?'),
        content: const Text(
          'This removes the saved reference so you can capture or import a clearer photo.',
        ),
        actions: <Widget>[
          TextButton(
            onPressed: () => Navigator.of(context).pop(false),
            child: const Text('Cancel'),
          ),
          FilledButton(
            onPressed: () => Navigator.of(context).pop(true),
            child: const Text('Replace'),
          ),
        ],
      ),
    );
    if (confirmed != true || !mounted) return;
    final controller = ref.read(sessionControllerProvider.notifier);
    controller.removeReferenceAt(index);
    final updated = ref.read(sessionControllerProvider);
    ReferenceConsistency? nextConsistency;
    if (updated.referenceCount >= 2) {
      final verifier = await ref.read(verificationServiceProvider.future);
      nextConsistency = verifier.checkReferenceConsistency(updated.references);
    }
    if (!mounted) return;
    setState(() {
      _completed = false;
      _consistency = nextConsistency;
      _bannerTitle = 'Reference removed';
      _bannerIsGood = false;
      _message =
          'Reference ${index + 1} removed. Capture or import a replacement.';
    });
  }

  Future<void> _retake() async {
    final path = _path;
    if (path != null) {
      await ref.read(cameraServiceProvider).deleteTemporary(path);
    }
    if (!mounted) return;
    setState(() {
      _path = null;
      _message = null;
      _bannerTitle = null;
      _bannerIsGood = false;
    });
  }

  @override
  Widget build(BuildContext context) {
    final session = ref.watch(sessionControllerProvider);
    final consistency = _consistency;
    final isConsistent = consistency == null || !consistency.hasWarning;

    return Scaffold(
      appBar: AppBar(
        title: const Text('Add references'),
        actions: const <Widget>[SessionActions()],
      ),
      body: SafeArea(
        child: ListView(
          padding: const EdgeInsets.fromLTRB(18, 8, 18, 24),
          children: <Widget>[
            FlowProgress(
              step: session.captureIndex,
              total: AppConstants.requiredReferences,
              label:
                  'Reference ${session.captureIndex} of ${AppConstants.requiredReferences}',
            ),
            const SizedBox(height: 12),
            Text(
              'Add three genuine signatures from the same person.',
              style: Theme.of(context).textTheme.bodyLarge,
            ),
            const SizedBox(height: 16),
            ReferenceTiles(
              count: session.referenceCount,
              previews: session.references.map((r) => r.previewPng).toList(),
              onTapReference: _busy ? null : _replaceReference,
            ),
            const SizedBox(height: 16),
            SignaturePreview(
              imagePath: _path,
              placeholder: 'Your signature will appear here',
              height: 240,
            ),
            if (_message != null) ...<Widget>[
              const SizedBox(height: 14),
              StatusBanner(
                title:
                    _bannerTitle ??
                    (_permissionDenied
                        ? 'Permission needed'
                        : _bannerIsGood
                        ? 'Reference saved'
                        : 'Check this photo'),
                message: _message!,
                isGood: _bannerIsGood,
                icon: _permissionDenied
                    ? Icons.lock_outline
                    : _bannerIsGood
                    ? Icons.check_circle_outline
                    : Icons.photo_camera_back_outlined,
              ),
            ],
            if (_permissionDenied && !_busy)
              TextButton.icon(
                onPressed: () => ref.read(cameraServiceProvider).openSettings(),
                icon: const Icon(Icons.settings_outlined),
                label: const Text('Open Settings'),
              ),
            if (consistency != null && !session.isComplete) ...<Widget>[
              const SizedBox(height: 14),
              StatusBanner(
                title:
                    'Consistency ${consistency.consistencyScore.toStringAsFixed(2)} · ${isConsistent ? 'Good' : 'Check'}',
                message:
                    'Early check from ${session.referenceCount} references. The final check uses all three.',
                isGood: isConsistent,
              ),
            ],
            if (_completed) ...<Widget>[
              const SizedBox(height: 14),
              StatusBanner(
                title: 'References ready',
                message:
                    'Your three reference embeddings are ready on this phone.',
                isGood: true,
              ),
            ],
            if (_busy) ...<Widget>[
              const SizedBox(height: 18),
              const LinearProgressIndicator(),
              const SizedBox(height: 8),
              Text(
                _busyMessage ?? 'Working on this phone…',
                textAlign: TextAlign.center,
              ),
            ] else if (_completed) ...<Widget>[
              const SizedBox(height: 16),
              FilledButton(
                onPressed: () => Navigator.of(context).pop(),
                child: const Text('Finish'),
              ),
            ] else if (_path != null) ...<Widget>[
              const SizedBox(height: 16),
              FilledButton.icon(
                onPressed: _useSignature,
                icon: const Icon(Icons.check),
                label: const Text('Use this signature'),
              ),
              const SizedBox(height: 8),
              OutlinedButton.icon(
                onPressed: _retake,
                icon: const Icon(Icons.refresh),
                label: const Text('Re-capture'),
              ),
              TextButton.icon(
                onPressed: () => _pick(fromCamera: false),
                icon: const Icon(Icons.photo_library_outlined),
                label: const Text('Choose from gallery'),
              ),
            ] else ...<Widget>[
              const SizedBox(height: 16),
              FilledButton.icon(
                onPressed: () => _pick(fromCamera: true),
                icon: const Icon(Icons.camera_alt_outlined),
                label: const Text('Capture signature'),
              ),
              const SizedBox(height: 9),
              OutlinedButton.icon(
                onPressed: _drawSignature,
                icon: const Icon(Icons.draw_outlined),
                label: const Text('Draw on screen'),
              ),
              const SizedBox(height: 9),
              OutlinedButton.icon(
                onPressed: () => _pick(fromCamera: false),
                icon: const Icon(Icons.photo_library_outlined),
                label: const Text('Choose from gallery'),
              ),
            ],
          ],
        ),
      ),
    );
  }
}

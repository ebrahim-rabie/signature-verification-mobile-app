import 'dart:async';

import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../services/camera_service.dart';
import '../services/inference_service.dart';
import '../services/service_providers.dart';
import '../state/enrollment_session.dart';
import '../widgets/session_actions.dart';
import '../widgets/signature_flow_components.dart';
import 'photo_resize_screen.dart';
import 'photo_tips_screen.dart';
import 'result_screen.dart';
import 'signature_pad_screen.dart';

class VerificationScreen extends ConsumerStatefulWidget {
  const VerificationScreen({super.key});

  @override
  ConsumerState<VerificationScreen> createState() => _VerificationScreenState();
}

class _VerificationScreenState extends ConsumerState<VerificationScreen> {
  String? _path;
  bool _busy = false;
  bool _permissionDenied = false;
  String? _message;
  String? _busyMessage;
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
    if (ref.read(sessionControllerProvider).hasSeenPhotoTips) return true;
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
    if (_busy) return;
    if (fromCamera && !await _showPhotoTips()) return;
    if (!mounted) return;
    setState(() {
      _busy = true;
      _busyMessage = fromCamera ? 'Opening camera…' : 'Opening gallery…';
      _permissionDenied = false;
      _message = null;
    });
    final service = ref.read(cameraServiceProvider);
    final navigator = Navigator.of(context);
    final outcome = fromCamera
        ? await service.capture(navigator, step: 4, total: 4, stepLabel: 'Step')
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
        _message = switch (outcome.status) {
          CaptureStatus.cancelled when result != null =>
            'Photo adjustment cancelled.',
          CaptureStatus.cancelled =>
            'Capture cancelled. No image was selected.',
          CaptureStatus.permissionDenied => outcome.message,
          CaptureStatus.failed => outcome.message,
          CaptureStatus.success => 'Photo adjustment cancelled.',
        };
      }
    });
  }

  Future<void> _drawSignature() async {
    if (_busy) return;
    final drawnPath = await Navigator.of(context).push<String>(
      MaterialPageRoute<String>(
        builder: (_) => const SignaturePadScreen(
          step: 4,
          total: 4,
          stepLabel: 'Signature',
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
      });
    }
  }

  Future<void> _verify() async {
    if (_busy) return;
    final path = _path;
    if (path == null) return;
    setState(() {
      _busy = true;
      _busyMessage = 'Checking the signature on this phone…';
      _message = null;
    });

    final issue = await ref
        .read(preprocessingServiceProvider)
        .checkQuality(path);
    if (issue != null) {
      if (!mounted) return;
      setState(() {
        _busy = false;
        _busyMessage = null;
        _message = issue;
      });
      return;
    }

    try {
      final query = await ref.read(embeddingServiceProvider).embed(path);
      final service = await ref.read(verificationServiceProvider.future);
      final session = ref.read(sessionControllerProvider);
      final result = service.verify(query, session.references);
      await ref.read(cameraServiceProvider).deleteTemporary(path);
      ref.read(sessionControllerProvider.notifier).setResult(result);
      if (!mounted) return;
      setState(() {
        _busy = false;
        _busyMessage = null;
        _path = null;
      });
      await Navigator.of(
        context,
      ).push(MaterialPageRoute<void>(builder: (_) => const ResultScreen()));
    } on EmbeddingException catch (error) {
      if (!mounted) return;
      setState(() {
        _busy = false;
        _busyMessage = null;
        _message = error.message;
      });
    }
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
    });
  }

  @override
  Widget build(BuildContext context) {
    final session = ref.watch(sessionControllerProvider);
    return Scaffold(
      appBar: AppBar(
        title: const Text('Verify signature'),
        actions: const <Widget>[SessionActions()],
      ),
      body: SafeArea(
        child: ListView(
          padding: const EdgeInsets.fromLTRB(18, 8, 18, 24),
          children: <Widget>[
            const FlowProgress(step: 4, total: 4, label: 'New signature'),
            const SizedBox(height: 12),
            Text(
              'Compare a new signature with your three saved references.',
              style: Theme.of(context).textTheme.bodyLarge,
            ),
            const SizedBox(height: 16),
            ReferenceTiles(
              count: session.referenceCount,
              previews: session.references.map((r) => r.previewPng).toList(),
            ),
          const SizedBox(height: 16),
          SignaturePreview(
            imagePath: _path,
            placeholder: 'New signature preview',
            height: 250,
          ),
          if (_message != null) ...<Widget>[
            const SizedBox(height: 14),
            StatusBanner(
              title: _permissionDenied
                  ? 'Permission needed'
                  : 'Check this photo',
              message: _message!,
              isGood: false,
              icon: _permissionDenied
                  ? Icons.lock_outline
                  : Icons.photo_camera_back_outlined,
            ),
          ],
          if (_permissionDenied && !_busy)
            TextButton.icon(
              onPressed: () => ref.read(cameraServiceProvider).openSettings(),
              icon: const Icon(Icons.settings_outlined),
              label: const Text('Open Settings'),
            ),
          if (_busy) ...<Widget>[
            const SizedBox(height: 18),
            const LinearProgressIndicator(),
            const SizedBox(height: 8),
            Text(
              _busyMessage ?? 'Working on this phone…',
              textAlign: TextAlign.center,
            ),
          ] else if (_path != null) ...<Widget>[
            const SizedBox(height: 16),
            FilledButton.icon(
              onPressed: _verify,
              icon: const Icon(Icons.fact_check_outlined),
              label: const Text('Verify signature'),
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
              label: const Text('Choose another photo'),
            ),
          ] else ...<Widget>[
            const SizedBox(height: 16),
            FilledButton.icon(
              onPressed: () => _pick(fromCamera: true),
              icon: const Icon(Icons.camera_alt_outlined),
              label: const Text('Take photo'),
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

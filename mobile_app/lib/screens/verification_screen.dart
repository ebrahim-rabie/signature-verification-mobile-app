import 'dart:io';

import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../services/inference_service.dart';
import '../services/service_providers.dart';
import '../state/enrollment_session.dart';
import 'result_screen.dart';

class VerificationScreen extends ConsumerStatefulWidget {
  const VerificationScreen({super.key});

  @override
  ConsumerState<VerificationScreen> createState() => _VerificationScreenState();
}

class _VerificationScreenState extends ConsumerState<VerificationScreen> {
  String? _path;
  bool _busy = false;
  String? _message;

  Future<void> _pick({required bool fromCamera}) async {
    setState(() {
      _busy = true;
      _message = null;
    });
    final service = ref.read(cameraServiceProvider);
    final result = fromCamera
        ? await service.capture()
        : await service.importImage();
    if (!mounted) {
      return;
    }
    setState(() {
      _busy = false;
      if (result != null) {
        _path = result.path;
      } else {
        _message = 'No image was selected.';
      }
    });
  }

  Future<void> _verify() async {
    final path = _path;
    if (path == null) {
      return;
    }
    setState(() {
      _busy = true;
      _message = null;
    });

    final issue = await ref.read(preprocessingServiceProvider).checkQuality(path);
    if (issue != null) {
      if (!mounted) return;
      setState(() {
        _busy = false;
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
      if (!mounted) {
        return;
      }
      setState(() {
        _busy = false;
        _path = null;
      });
      await Navigator.of(context).push(
        MaterialPageRoute<void>(builder: (_) => const ResultScreen()),
      );
    } on EmbeddingException catch (error) {
      if (!mounted) return;
      setState(() {
        _busy = false;
        _message = error.message;
      });
    }
  }

  Future<void> _retake() async {
    final path = _path;
    if (path != null) {
      await ref.read(cameraServiceProvider).deleteTemporary(path);
    }
    setState(() {
      _path = null;
      _message = null;
    });
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      appBar: AppBar(title: const Text('Verify Signature')),
      body: SafeArea(
        child: SingleChildScrollView(
          padding: const EdgeInsets.all(20),
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.stretch,
            children: <Widget>[
              const Text(
                'Provide a new signature to compare with your three enrolled references.',
                style: TextStyle(fontSize: 16),
              ),
              const SizedBox(height: 20),
              if (_path != null)
                ClipRRect(
                  borderRadius: BorderRadius.circular(12),
                  child: Image.file(File(_path!), height: 220, fit: BoxFit.contain),
                )
              else
                Container(
                  height: 220,
                  decoration: BoxDecoration(
                    color: Theme.of(context).colorScheme.surfaceContainerLow,
                    borderRadius: BorderRadius.circular(12),
                  ),
                  child: const Center(
                    child: Icon(Icons.draw, size: 64, color: Colors.grey),
                  ),
                ),
              const SizedBox(height: 16),
              if (_message != null)
                Padding(
                  padding: const EdgeInsets.only(bottom: 12),
                  child: Text(
                    _message!,
                    textAlign: TextAlign.center,
                    style: TextStyle(color: Theme.of(context).colorScheme.error),
                  ),
                ),
              if (_busy)
                const Padding(
                  padding: EdgeInsets.symmetric(vertical: 20),
                  child: Center(child: CircularProgressIndicator()),
                )
              else ...<Widget>[
                FilledButton.icon(
                  onPressed: () => _pick(fromCamera: true),
                  icon: const Icon(Icons.camera_alt),
                  label: const Text('Capture Signature'),
                ),
                const SizedBox(height: 10),
                OutlinedButton.icon(
                  onPressed: () => _pick(fromCamera: false),
                  icon: const Icon(Icons.photo_library_outlined),
                  label: const Text('Import Image'),
                ),
                if (_path != null) ...<Widget>[
                  const SizedBox(height: 10),
                  FilledButton(
                    onPressed: _verify,
                    child: const Text('Verify'),
                  ),
                  const SizedBox(height: 10),
                  TextButton(onPressed: _retake, child: const Text('Retake')),
                ],
              ],
            ],
          ),
        ),
      ),
    );
  }
}

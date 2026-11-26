import 'dart:io';

import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../core/constants/app_constants.dart';
import '../services/inference_service.dart';
import '../services/service_providers.dart';
import '../state/enrollment_session.dart';

class EnrollmentScreen extends ConsumerStatefulWidget {
  const EnrollmentScreen({super.key});

  @override
  ConsumerState<EnrollmentScreen> createState() => _EnrollmentScreenState();
}

class _EnrollmentScreenState extends ConsumerState<EnrollmentScreen> {
  String? _path;
  bool _busy = false;
  String? _message;
  bool _completed = false;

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

  Future<void> _useSignature() async {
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
      final embedding = await ref.read(embeddingServiceProvider).embed(path);
      ref.read(sessionControllerProvider.notifier).addReference(embedding);
      final session = ref.read(sessionControllerProvider);
      await ref.read(cameraServiceProvider).deleteTemporary(path);
      if (!mounted) {
        return;
      }
      setState(() {
        _busy = false;
        _path = null;
        _completed = session.isComplete;
        _message = session.isComplete
            ? 'Enrollment complete. You can now verify a signature.'
            : 'Reference ${session.referenceCount} of '
                '${AppConstants.requiredReferences} saved.';
      });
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
    final session = ref.watch(sessionControllerProvider);

    return Scaffold(
      appBar: AppBar(title: const Text('Enrollment')),
      body: SafeArea(
        child: SingleChildScrollView(
          padding: const EdgeInsets.all(20),
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.stretch,
            children: <Widget>[
              Text(
                'Provide three genuine signatures from the same writer '
                '(${session.referenceCount}/${AppConstants.requiredReferences} captured)',
                style: Theme.of(context).textTheme.titleMedium,
              ),
              const SizedBox(height: 12),
              Row(
                children: List<Widget>.generate(
                  AppConstants.requiredReferences,
                  (index) => Expanded(
                    child: Container(
                      height: 8,
                      margin: const EdgeInsets.symmetric(horizontal: 3),
                      decoration: BoxDecoration(
                        color: index < session.referenceCount
                            ? Theme.of(context).colorScheme.primary
                            : Theme.of(context).colorScheme.surfaceContainerHighest,
                        borderRadius: BorderRadius.circular(4),
                      ),
                    ),
                  ),
                ),
              ),
              const SizedBox(height: 20),
              if (_path != null)
                ClipRRect(
                  borderRadius: BorderRadius.circular(12),
                  child: Image.file(
                    File(_path!),
                    height: 220,
                    fit: BoxFit.contain,
                  ),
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
                    style: TextStyle(
                      color: _message!.contains('complete') ||
                              _message!.contains('saved')
                          ? Theme.of(context).colorScheme.primary
                          : Theme.of(context).colorScheme.error,
                    ),
                  ),
                ),
              if (_busy)
                const Padding(
                  padding: EdgeInsets.symmetric(vertical: 20),
                  child: Center(child: CircularProgressIndicator()),
                )
              else ...<Widget>[
                FilledButton.icon(
                  onPressed: _completed
                      ? null
                      : () => _pick(fromCamera: true),
                  icon: const Icon(Icons.camera_alt),
                  label: const Text('Capture Signature'),
                ),
                const SizedBox(height: 10),
                OutlinedButton.icon(
                  onPressed: _completed ? null : () => _pick(fromCamera: false),
                  icon: const Icon(Icons.photo_library_outlined),
                  label: const Text('Import Image'),
                ),
                if (_path != null) ...<Widget>[
                  const SizedBox(height: 10),
                  FilledButton(
                    onPressed: _useSignature,
                    child: const Text('Use This Signature'),
                  ),
                  const SizedBox(height: 10),
                  TextButton(onPressed: _retake, child: const Text('Retake')),
                ],
                if (_completed)
                  Padding(
                    padding: const EdgeInsets.only(top: 16),
                    child: FilledButton(
                      onPressed: () => Navigator.of(context).pop(),
                      child: const Text('Finish'),
                    ),
                  ),
              ],
            ],
          ),
        ),
      ),
    );
  }
}

import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../services/camera_service.dart';
import '../services/service_providers.dart';
import '../widgets/session_actions.dart';

class DeviceDiagnosticsScreen extends ConsumerStatefulWidget {
  const DeviceDiagnosticsScreen({super.key});

  @override
  ConsumerState<DeviceDiagnosticsScreen> createState() =>
      _DeviceDiagnosticsScreenState();
}

class _DeviceDiagnosticsScreenState
    extends ConsumerState<DeviceDiagnosticsScreen> {
  bool _busy = false;
  String _output = 'Choose a check to run.';

  Future<void> _runParity() async {
    setState(() {
      _busy = true;
      _output = 'Running the five saved image cases through Android...';
    });
    try {
      final report = await ref.read(embeddingServiceProvider).runParity();
      if (mounted) setState(() => _output = report.format());
    } on Exception catch (error) {
      if (mounted) setState(() => _output = 'Parity check failed:\n$error');
    } finally {
      if (mounted) setState(() => _busy = false);
    }
  }

  Future<void> _runBenchmark() async {
    final camera = ref.read(cameraServiceProvider);
    final outcome = await camera.importImage();
    if (!mounted) return;
    if (outcome.status == CaptureStatus.cancelled) return;
    if (outcome.status != CaptureStatus.success) {
      setState(() => _output = outcome.message ?? 'Could not choose a photo.');
      return;
    }

    final path = outcome.result!.path;
    setState(() {
      _busy = true;
      _output = 'Running 50 warm-device measurements on the chosen image...';
    });
    try {
      final result = await ref
          .read(embeddingServiceProvider)
          .benchmark(path, runs: 50);
      if (mounted) setState(() => _output = result.format());
    } on Exception catch (error) {
      if (mounted) setState(() => _output = 'Benchmark failed:\n$error');
    } finally {
      await camera.deleteTemporary(path);
      if (mounted) setState(() => _busy = false);
    }
  }

  Future<void> _copyOutput() async {
    await Clipboard.setData(ClipboardData(text: _output));
    if (!mounted) return;
    ScaffoldMessenger.of(context).showSnackBar(
      const SnackBar(content: Text('Diagnostics copied to clipboard.')),
    );
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      appBar: AppBar(
        title: const Text('Device diagnostics'),
        actions: const <Widget>[SessionActions()],
      ),
      body: SafeArea(
        child: ListView(
          padding: const EdgeInsets.all(20),
          children: [
            const Text(
              'Parity runs five debug-only sample signatures through Android '
              'preprocessing and the TFLite model, then compares embeddings '
              'with the saved Python results.',
            ),
            const SizedBox(height: 12),
            FilledButton.icon(
              onPressed: _busy ? null : _runParity,
              icon: const Icon(Icons.compare_arrows),
              label: const Text('Run Android parity check'),
            ),
            const SizedBox(height: 12),
            const Text(
              'Choose a photo to measure preprocessing and encoding over 50 '
              'runs. The image is processed locally and is not saved as an '
              'enrollment reference.',
            ),
            const SizedBox(height: 8),
            OutlinedButton.icon(
              onPressed: _busy ? null : _runBenchmark,
              icon: const Icon(Icons.speed),
              label: const Text('Run 50-run device benchmark'),
            ),
            const SizedBox(height: 16),
            if (_busy) const LinearProgressIndicator(),
            Card(
              child: Padding(
                padding: const EdgeInsets.all(16),
                child: SelectableText(_output),
              ),
            ),
            Align(
              alignment: Alignment.centerRight,
              child: TextButton.icon(
                onPressed: _busy ? null : _copyOutput,
                icon: const Icon(Icons.copy),
                label: const Text('Copy result'),
              ),
            ),
            const Text(
              'App startup and process memory are also written to Android '
              'logcat with the tag SignaturePerf.',
              style: TextStyle(fontSize: 12),
            ),
          ],
        ),
      ),
    );
  }
}

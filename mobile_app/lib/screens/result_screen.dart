import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../models/verification_result.dart';
import '../state/enrollment_session.dart';
import '../widgets/session_actions.dart';
import 'home_screen.dart';
import 'verification_screen.dart';

class ResultScreen extends ConsumerStatefulWidget {
  const ResultScreen({super.key});

  @override
  ConsumerState<ResultScreen> createState() => _ResultScreenState();
}

class _ResultScreenState extends ConsumerState<ResultScreen> {
  @override
  void initState() {
    super.initState();
    final result = ref.read(sessionControllerProvider).lastResult;
    if (result != null) {
      if (result.decision == VerificationDecision.genuine) {
        HapticFeedback.lightImpact();
      } else {
        HapticFeedback.heavyImpact();
      }
    }
  }

  @override
  Widget build(BuildContext context) {
    final session = ref.watch(sessionControllerProvider);
    final result = session.lastResult;
    if (result == null) {
      return Scaffold(
        appBar: AppBar(
          title: const Text('Result'),
          actions: const [SessionActions()],
        ),
        body: const Center(child: Text('No result is available.')),
      );
    }

    final accepted = result.decision == VerificationDecision.genuine;
    final colors = Theme.of(context).colorScheme;
    final accent = accepted ? const Color(0xFF35A36E) : colors.error;
    final similarityLimit = 1.0 - result.distanceThreshold;

    return Scaffold(
      appBar: AppBar(
        title: const Text('Verification result'),
        actions: const <Widget>[SessionActions()],
      ),
      body: SafeArea(
        child: ListView(
          padding: const EdgeInsets.fromLTRB(20, 12, 20, 28),
          children: <Widget>[
            Container(
              padding: const EdgeInsets.fromLTRB(22, 26, 22, 22),
              decoration: BoxDecoration(
                color: accent.withValues(alpha: 0.1),
                borderRadius: BorderRadius.circular(26),
                border: Border.all(color: accent.withValues(alpha: 0.32)),
              ),
              child: Column(
                children: <Widget>[
                  Container(
                    width: 72,
                    height: 72,
                    decoration: BoxDecoration(
                      color: accent.withValues(alpha: 0.16),
                      shape: BoxShape.circle,
                    ),
                    child: Icon(
                      accepted ? Icons.check_rounded : Icons.close_rounded,
                      color: accent,
                      size: 42,
                    ),
                  ),
                  const SizedBox(height: 14),
                  Text(
                    accepted ? 'Accepted' : 'Rejected',
                    style: Theme.of(
                      context,
                    ).textTheme.headlineSmall?.copyWith(color: accent),
                  ),
                  const SizedBox(height: 6),
                  Container(
                    padding: const EdgeInsets.symmetric(
                      horizontal: 12,
                      vertical: 4,
                    ),
                    decoration: BoxDecoration(
                      color: accent.withValues(alpha: 0.16),
                      borderRadius: BorderRadius.circular(99),
                    ),
                    child: Text(
                      result.strengthLabel,
                      style: Theme.of(context).textTheme.labelMedium?.copyWith(
                        color: accent,
                        fontWeight: FontWeight.w700,
                      ),
                    ),
                  ),
                  const SizedBox(height: 8),
                  Text(
                    accepted
                        ? 'This signature is close enough to your saved references.'
                        : 'This signature is not close enough to the saved references.',
                    textAlign: TextAlign.center,
                  ),
                ],
              ),
            ),
            const SizedBox(height: 18),
            Card(
              child: Padding(
                padding: const EdgeInsets.all(20),
                child: Column(
                  children: <Widget>[
                    Text(
                      'Similarity score',
                      style: Theme.of(context).textTheme.titleMedium,
                    ),
                    const SizedBox(height: 8),
                    Text(
                      result.similarity.toStringAsFixed(2),
                      style: Theme.of(context).textTheme.displaySmall?.copyWith(
                        color: accent,
                        fontWeight: FontWeight.w700,
                      ),
                    ),
                    const SizedBox(height: 12),
                    _SimilarityGauge(
                      value: result.similarity,
                      threshold: similarityLimit,
                      accent: accent,
                    ),
                    const SizedBox(height: 10),
                    const Text(
                      'Marker shows the acceptance limit. Higher means more similar.',
                      textAlign: TextAlign.center,
                    ),
                    const SizedBox(height: 16),
                    const Divider(),
                    const SizedBox(height: 8),
                    _ScoreLine(
                      label: 'Similarity acceptance limit',
                      value: similarityLimit.toStringAsFixed(2),
                    ),
                    const SizedBox(height: 8),
                    _ScoreLine(
                      label: 'Measured distance / limit',
                      value:
                          '${result.distance.toStringAsFixed(3)} / ${result.distanceThreshold.toStringAsFixed(3)}',
                    ),
                  ],
                ),
              ),
            ),
            if (result.queryPreviewPng != null) ...<Widget>[
              const SizedBox(height: 12),
              Card(
                child: Padding(
                  padding: const EdgeInsets.all(16),
                  child: Column(
                    crossAxisAlignment: CrossAxisAlignment.start,
                    children: <Widget>[
                      Text(
                        'What the AI saw (query)',
                        style: Theme.of(context).textTheme.titleSmall,
                      ),
                      const SizedBox(height: 10),
                      _CleanedPreviewBox(
                        bytes: result.queryPreviewPng!,
                        height: 88,
                      ),
                    ],
                  ),
                ),
              ),
            ],
            const SizedBox(height: 12),
            Container(
              padding: const EdgeInsets.all(15),
              decoration: BoxDecoration(
                color: colors.surfaceContainerLow,
                borderRadius: BorderRadius.circular(18),
                border: Border.all(color: colors.outlineVariant),
              ),
              child: const Row(
                crossAxisAlignment: CrossAxisAlignment.start,
                children: <Widget>[
                  Icon(Icons.info_outline),
                  SizedBox(width: 10),
                  Expanded(
                    child: Text(
                      'This experimental check can make mistakes. It does not prove identity or prove forgery.',
                    ),
                  ),
                ],
              ),
            ),
            const SizedBox(height: 8),
            ExpansionTile(
              tilePadding: const EdgeInsets.symmetric(horizontal: 8),
              title: const Text('Compare with each reference'),
              children: <Widget>[
                for (var i = 0; i < result.similarities.length; i++)
                  ListTile(
                    dense: true,
                    leading: i < session.references.length &&
                            session.references[i].previewPng != null
                        ? SizedBox(
                            width: 64,
                            height: 36,
                            child: _CleanedPreviewBox(
                              bytes: session.references[i].previewPng!,
                              height: 36,
                            ),
                          )
                        : CircleAvatar(
                            radius: 14,
                            child: Text(
                              '${i + 1}',
                              style: const TextStyle(fontSize: 12),
                            ),
                          ),
                    title: Text('Reference ${i + 1}'),
                    trailing: Text(
                      result.similarities[i].toStringAsFixed(3),
                      style: const TextStyle(fontWeight: FontWeight.w600),
                    ),
                  ),
              ],
            ),
            const SizedBox(height: 14),
            FilledButton.icon(
              onPressed: () {
                ref.read(sessionControllerProvider.notifier).clearResult();
                Navigator.of(context).pushReplacement(
                  MaterialPageRoute<void>(
                    builder: (_) => const VerificationScreen(),
                  ),
                );
              },
              icon: const Icon(Icons.replay),
              label: const Text('Verify another signature'),
            ),
            const SizedBox(height: 8),
            OutlinedButton.icon(
              onPressed: () {
                ref.read(sessionControllerProvider.notifier).reset();
                Navigator.of(context).pushAndRemoveUntil(
                  MaterialPageRoute<void>(builder: (_) => const HomeScreen()),
                  (route) => false,
                );
              },
              icon: const Icon(Icons.restart_alt),
              label: const Text('Start over'),
            ),
          ],
        ),
      ),
    );
  }
}

class _SimilarityGauge extends StatelessWidget {
  final double value;
  final double threshold;
  final Color accent;

  const _SimilarityGauge({
    required this.value,
    required this.threshold,
    required this.accent,
  });

  @override
  Widget build(BuildContext context) {
    final colors = Theme.of(context).colorScheme;
    final clampedVal = value.clamp(0.0, 1.0);
    final clampedThr = threshold.clamp(0.0, 1.0);
    return LayoutBuilder(
      builder: (context, constraints) {
        final width = constraints.maxWidth;
        final markerLeft = (width * clampedThr - 1.5).clamp(0.0, width - 3.0);
        return SizedBox(
          height: 22,
          child: Stack(
            alignment: Alignment.centerLeft,
            children: <Widget>[
              ClipRRect(
                borderRadius: BorderRadius.circular(99),
                child: LinearProgressIndicator(
                  value: clampedVal,
                  minHeight: 10,
                  color: accent,
                  backgroundColor: colors.surfaceContainerHighest,
                ),
              ),
              Positioned(
                left: markerLeft,
                top: 1,
                bottom: 1,
                child: Container(
                  width: 3,
                  decoration: BoxDecoration(
                    color: colors.onSurface,
                    borderRadius: BorderRadius.circular(2),
                  ),
                ),
              ),
            ],
          ),
        );
      },
    );
  }
}

class _CleanedPreviewBox extends StatelessWidget {
  final Uint8List bytes;
  final double height;

  const _CleanedPreviewBox({required this.bytes, required this.height});

  @override
  Widget build(BuildContext context) {
    final colors = Theme.of(context).colorScheme;
    return Container(
      height: height,
      width: double.infinity,
      padding: const EdgeInsets.all(4),
      decoration: BoxDecoration(
        color: Colors.white,
        borderRadius: BorderRadius.circular(10),
        border: Border.all(color: colors.outlineVariant),
      ),
      child: Image.memory(bytes, fit: BoxFit.contain, gaplessPlayback: true),
    );
  }
}

class _ScoreLine extends StatelessWidget {
  final String label;
  final String value;

  const _ScoreLine({required this.label, required this.value});

  @override
  Widget build(BuildContext context) => Row(
    crossAxisAlignment: CrossAxisAlignment.start,
    children: <Widget>[
      Expanded(child: Text(label)),
      const SizedBox(width: 12),
      Text(value, style: const TextStyle(fontWeight: FontWeight.w700)),
    ],
  );
}

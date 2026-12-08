import 'dart:typed_data';

import 'package:flutter/material.dart';

import '../services/verification_service.dart';
import '../widgets/session_actions.dart';
import '../widgets/signature_flow_components.dart';

enum ReferenceReviewAction { finish, recaptureOutlier, continueAnyway }

class ReferenceReviewScreen extends StatelessWidget {
  final ReferenceConsistency consistency;
  final List<Uint8List?> previews;

  const ReferenceReviewScreen({
    super.key,
    required this.consistency,
    this.previews = const <Uint8List?>[],
  });

  @override
  Widget build(BuildContext context) {
    final hasWarning = consistency.hasWarning;
    final outlier = consistency.outlierIndex;
    final colors = Theme.of(context).colorScheme;

    return Scaffold(
      appBar: AppBar(
        title: Text(hasWarning ? 'Check your references' : 'References ready'),
        actions: const <Widget>[SessionActions()],
      ),
      body: SafeArea(
        child: ListView(
          padding: const EdgeInsets.fromLTRB(18, 8, 18, 24),
          children: <Widget>[
            Text(
              'Compare your references',
              style: Theme.of(context).textTheme.titleLarge,
            ),
            const SizedBox(height: 16),
            ReferenceTiles(
              count: 3,
              highlightedIndex: outlier,
              previews: previews,
            ),
            const SizedBox(height: 20),
            Text(
              'Distance between each pair',
              style: Theme.of(context).textTheme.titleMedium,
            ),
            const SizedBox(height: 8),
            Card(
              child: Column(
                children: <Widget>[
                  _PairRow('1 and 2', consistency.pairwiseDistances[0]),
                  const Divider(height: 1),
                  _PairRow('1 and 3', consistency.pairwiseDistances[1]),
                  const Divider(height: 1),
                  _PairRow('2 and 3', consistency.pairwiseDistances[2]),
                ],
              ),
            ),
            const SizedBox(height: 20),
            Text(
              'Average distance to the other two',
              style: Theme.of(context).textTheme.titleMedium,
            ),
            const SizedBox(height: 8),
            Card(
              child: Padding(
                padding: const EdgeInsets.all(16),
                child: Column(
                  children: <Widget>[
                    ...List.generate(
                      3,
                      (index) => _AverageDistanceRow(
                        index: index,
                        value: consistency.averageDistances[index],
                        threshold: consistency.threshold,
                        isOutlier: index == outlier,
                      ),
                    ),
                    const SizedBox(height: 8),
                    Align(
                      alignment: Alignment.centerLeft,
                      child: Text(
                        'Marker = consistency limit (${consistency.threshold.toStringAsFixed(2)})',
                        style: Theme.of(context).textTheme.bodySmall?.copyWith(
                          color: colors.onSurfaceVariant,
                        ),
                      ),
                    ),
                  ],
                ),
              ),
            ),
            const SizedBox(height: 16),
            StatusBanner(
              title:
                  'Consistency ${consistency.consistencyScore.toStringAsFixed(2)}  ·  ${hasWarning ? 'Check' : 'Good'}',
              message: hasWarning
                  ? 'Reference ${outlier! + 1} is farther from the other two. You can retake it or continue.'
                  : 'All three references look consistent with each other.',
              isGood: !hasWarning,
            ),
            const SizedBox(height: 8),
            Text(
              'Score is the mean of the three pairwise distances. Lower means more consistent.',
              style: Theme.of(
                context,
              ).textTheme.bodySmall?.copyWith(color: colors.onSurfaceVariant),
            ),
            const SizedBox(height: 20),
            if (hasWarning) ...<Widget>[
              FilledButton(
                onPressed: () => Navigator.of(
                  context,
                ).pop(ReferenceReviewAction.recaptureOutlier),
                child: Text('Re-capture reference ${outlier! + 1}'),
              ),
              const SizedBox(height: 10),
              OutlinedButton(
                onPressed: () => Navigator.of(
                  context,
                ).pop(ReferenceReviewAction.continueAnyway),
                child: const Text('Continue anyway'),
              ),
            ] else
              FilledButton(
                onPressed: () =>
                    Navigator.of(context).pop(ReferenceReviewAction.finish),
                child: const Text('Finish enrollment'),
              ),
          ],
        ),
      ),
    );
  }
}

class _PairRow extends StatelessWidget {
  final String label;
  final double value;
  const _PairRow(this.label, this.value);

  @override
  Widget build(BuildContext context) => Padding(
    padding: const EdgeInsets.symmetric(horizontal: 16, vertical: 12),
    child: Row(
      children: <Widget>[
        Expanded(child: Text(label)),
        Text(
          value.toStringAsFixed(2),
          style: const TextStyle(fontWeight: FontWeight.w700),
        ),
      ],
    ),
  );
}

class _AverageDistanceRow extends StatelessWidget {
  final int index;
  final double value;
  final double threshold;
  final bool isOutlier;

  const _AverageDistanceRow({
    required this.index,
    required this.value,
    required this.threshold,
    required this.isOutlier,
  });

  @override
  Widget build(BuildContext context) {
    final colors = Theme.of(context).colorScheme;
    final maxScale = (threshold * 1.6).clamp(0.5, 1.0);
    final progress = (value / maxScale).clamp(0.0, 1.0);
    final thresholdPosition = (threshold / maxScale).clamp(0.0, 1.0);
    final color = isOutlier ? colors.error : const Color(0xFF38A169);

    return Padding(
      padding: const EdgeInsets.symmetric(vertical: 8),
      child: Row(
        children: <Widget>[
          SizedBox(width: 24, child: Text('${index + 1}')),
          const SizedBox(width: 8),
          Expanded(
            child: LayoutBuilder(
              builder: (context, constraints) => Stack(
                alignment: Alignment.centerLeft,
                children: <Widget>[
                  Container(
                    height: 12,
                    decoration: BoxDecoration(
                      color: colors.surfaceContainerHighest,
                      borderRadius: BorderRadius.circular(99),
                    ),
                  ),
                  FractionallySizedBox(
                    widthFactor: progress,
                    child: Container(
                      height: 12,
                      decoration: BoxDecoration(
                        color: color,
                        borderRadius: BorderRadius.circular(99),
                      ),
                    ),
                  ),
                  Positioned(
                    left: (constraints.maxWidth * thresholdPosition).clamp(
                      0.0,
                      constraints.maxWidth - 2,
                    ),
                    child: Container(
                      width: 2,
                      height: 20,
                      color: colors.onSurface,
                    ),
                  ),
                ],
              ),
            ),
          ),
          const SizedBox(width: 10),
          SizedBox(
            width: 44,
            child: Text(
              value.toStringAsFixed(2),
              textAlign: TextAlign.end,
              style: TextStyle(
                color: isOutlier ? colors.error : colors.onSurface,
              ),
            ),
          ),
        ],
      ),
    );
  }
}

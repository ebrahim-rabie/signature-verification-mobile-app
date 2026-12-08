import 'package:flutter/foundation.dart';
import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../core/constants/app_constants.dart';
import '../models/verification_result.dart';
import '../state/enrollment_session.dart';
import '../widgets/session_actions.dart';
import '../widgets/signature_flow_components.dart';
import 'device_diagnostics_screen.dart';
import 'enrollment_screen.dart';
import 'verification_screen.dart';

class HomeScreen extends ConsumerWidget {
  const HomeScreen({super.key});

  void _openDiagnostics(BuildContext context) => Navigator.of(context).push(
    MaterialPageRoute<void>(builder: (_) => const DeviceDiagnosticsScreen()),
  );

  @override
  Widget build(BuildContext context, WidgetRef ref) {
    final session = ref.watch(sessionControllerProvider);
    final colors = Theme.of(context).colorScheme;

    return Scaffold(
      appBar: AppBar(
        title: const Text('Signature check'),
        actions: <Widget>[
          if (!kReleaseMode)
            IconButton(
              tooltip: 'Device diagnostics',
              icon: const Icon(Icons.developer_mode),
              onPressed: () => _openDiagnostics(context),
            ),
          const SessionActions(),
        ],
      ),
      body: SafeArea(
        child: ListView(
          padding: const EdgeInsets.fromLTRB(20, 12, 20, 28),
          children: <Widget>[
            Text(
              'Enroll three references',
              style: Theme.of(context).textTheme.headlineSmall,
            ),
            const SizedBox(height: 8),
            Text(
              'Enroll three references, then compare a new signature.',
              style: Theme.of(
                context,
              ).textTheme.bodyLarge?.copyWith(color: colors.onSurfaceVariant),
            ),
            const SizedBox(height: 20),
            Container(
              padding: const EdgeInsets.all(16),
              decoration: BoxDecoration(
                color: colors.primaryContainer.withValues(alpha: 0.5),
                borderRadius: BorderRadius.circular(20),
                border: Border.all(
                  color: colors.primary.withValues(alpha: 0.22),
                ),
              ),
              child: Row(
                crossAxisAlignment: CrossAxisAlignment.start,
                children: <Widget>[
                  Icon(Icons.shield_outlined, color: colors.primary),
                  const SizedBox(width: 12),
                  const Expanded(
                    child: Text(
                      'Everything stays on this phone. No internet. References '
                      'are kept in memory and clear when the app closes.',
                    ),
                  ),
                ],
              ),
            ),
            const SizedBox(height: 18),
            Card(
              child: Padding(
                padding: const EdgeInsets.all(16),
                child: Column(
                  crossAxisAlignment: CrossAxisAlignment.start,
                  children: <Widget>[
                    Row(
                      children: <Widget>[
                        Expanded(
                          child: Text(
                            session.isComplete
                                ? 'References ready'
                                : 'Your references',
                            style: Theme.of(context).textTheme.titleMedium,
                          ),
                        ),
                        Text(
                          '${session.referenceCount}/${AppConstants.requiredReferences}',
                          style: Theme.of(context).textTheme.labelLarge
                              ?.copyWith(color: colors.onSurfaceVariant),
                        ),
                      ],
                    ),
                    const SizedBox(height: 16),
                    ReferenceTiles(
                      count: session.referenceCount,
                      previews: session.references
                          .map((r) => r.previewPng)
                          .toList(),
                    ),
                    const SizedBox(height: 14),
                    Text(
                      session.isComplete
                          ? 'Three reference embeddings are ready on this phone.'
                          : 'Not enrolled (${session.referenceCount}/3 references). Add three genuine signatures from one person.',
                      style: Theme.of(context).textTheme.bodyMedium?.copyWith(
                        color: colors.onSurfaceVariant,
                      ),
                    ),
                  ],
                ),
              ),
            ),
            const SizedBox(height: 20),
            FilledButton.icon(
              onPressed: () {
                if (session.isComplete) {
                  ref.read(sessionControllerProvider.notifier).reset();
                }
                Navigator.of(context).push(
                  MaterialPageRoute<void>(
                    builder: (_) => const EnrollmentScreen(),
                  ),
                );
              },
              icon: const Icon(Icons.draw_outlined),
              label: Text(
                session.isComplete ? 'Re-enroll' : 'Start enrollment',
              ),
            ),
            const SizedBox(height: 10),
            OutlinedButton.icon(
              onPressed: session.isComplete
                  ? () => Navigator.of(context).push(
                      MaterialPageRoute<void>(
                        builder: (_) => const VerificationScreen(),
                      ),
                    )
                  : null,
              icon: const Icon(Icons.fact_check_outlined),
              label: const Text('Verify signature'),
            ),
            const SizedBox(height: 6),
            TextButton.icon(
              onPressed:
                  session.referenceCount == 0 &&
                      session.lastResult == null &&
                      session.history.isEmpty
                  ? null
                  : () {
                      ref.read(sessionControllerProvider.notifier).reset();
                      ScaffoldMessenger.of(context).showSnackBar(
                        const SnackBar(
                          content: Text(
                            'Session cleared. Start a new enrollment.',
                          ),
                        ),
                      );
                    },
              icon: const Icon(Icons.restart_alt),
              label: const Text('Start over'),
            ),
            if (session.history.isNotEmpty) ...<Widget>[
              const SizedBox(height: 16),
              Card(
                child: Padding(
                  padding: const EdgeInsets.fromLTRB(16, 14, 16, 8),
                  child: Column(
                    crossAxisAlignment: CrossAxisAlignment.start,
                    children: <Widget>[
                      Text(
                        'Recent checks (this session only)',
                        style: Theme.of(context).textTheme.titleSmall,
                      ),
                      const SizedBox(height: 6),
                      for (var i = 0; i < session.history.length; i++)
                        ListTile(
                          dense: true,
                          contentPadding: EdgeInsets.zero,
                          leading: Icon(
                            session.history[i].decision ==
                                    VerificationDecision.genuine
                                ? Icons.check_circle_outline
                                : Icons.cancel_outlined,
                            color:
                                session.history[i].decision ==
                                    VerificationDecision.genuine
                                ? const Color(0xFF35A36E)
                                : colors.error,
                          ),
                          title: Text(session.history[i].strengthLabel),
                          subtitle: Text(
                            'Check #${session.history.length - i}',
                          ),
                          trailing: Text(
                            '${(session.history[i].similarity * 100).clamp(0, 100).toStringAsFixed(0)}%',
                            style: const TextStyle(fontWeight: FontWeight.w700),
                          ),
                        ),
                    ],
                  ),
                ),
              ),
            ],
          ],
        ),
      ),
    );
  }
}

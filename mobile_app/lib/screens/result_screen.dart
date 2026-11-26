import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../models/verification_result.dart';
import '../state/enrollment_session.dart';
import 'home_screen.dart';
import 'verification_screen.dart';

class ResultScreen extends ConsumerWidget {
  const ResultScreen({super.key});

  @override
  Widget build(BuildContext context, WidgetRef ref) {
    final result = ref.watch(sessionControllerProvider).lastResult;
    if (result == null) {
      return Scaffold(
        appBar: AppBar(title: const Text('Result')),
        body: const Center(child: Text('No verification result available.')),
      );
    }

    final color = switch (result.decision) {
      VerificationDecision.genuine => Colors.green,
      VerificationDecision.rejected => Colors.red,
      VerificationDecision.review => Colors.orange,
    };

    return Scaffold(
      appBar: AppBar(title: const Text('Verification Result')),
      body: SafeArea(
        child: SingleChildScrollView(
          padding: const EdgeInsets.all(24),
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.stretch,
            children: <Widget>[
              const SizedBox(height: 24),
              Icon(Icons.fact_check_outlined, size: 72, color: color),
              const SizedBox(height: 16),
              Text(
                result.decisionLabel,
                textAlign: TextAlign.center,
                style: Theme.of(context)
                    .textTheme
                    .headlineMedium
                    ?.copyWith(color: color, fontWeight: FontWeight.bold),
              ),
              const SizedBox(height: 24),
              Card(
                child: Padding(
                  padding: const EdgeInsets.all(16),
                  child: Column(
                    crossAxisAlignment: CrossAxisAlignment.start,
                    children: <Widget>[
                      const Text(
                        'Similarity score',
                        style: TextStyle(fontWeight: FontWeight.bold),
                      ),
                      const SizedBox(height: 8),
                      Text(
                        result.score.toStringAsFixed(4),
                        style: Theme.of(context).textTheme.headlineSmall,
                      ),
                      const SizedBox(height: 4),
                      const Text(
                        'Cosine similarity, not a probability.',
                        style: TextStyle(fontSize: 12),
                      ),
                      const SizedBox(height: 16),
                      const Text('Reference similarities'),
                      const SizedBox(height: 4),
                      ...result.similarities.asMap().entries.map(
                            (entry) => Text(
                              'Reference ${entry.key + 1}: '
                              '${entry.value.toStringAsFixed(4)}',
                            ),
                          ),
                    ],
                  ),
                ),
              ),
              const SizedBox(height: 16),
              Text(result.explanation, textAlign: TextAlign.center),
              const SizedBox(height: 32),
              FilledButton(
                onPressed: () {
                  ref.read(sessionControllerProvider.notifier).clearResult();
                  Navigator.of(context).pushReplacement(
                    MaterialPageRoute<void>(
                      builder: (_) => const VerificationScreen(),
                    ),
                  );
                },
                child: const Text('Try Another Signature'),
              ),
              const SizedBox(height: 12),
              OutlinedButton(
                onPressed: () {
                  ref.read(sessionControllerProvider.notifier).reset();
                  Navigator.of(context).pushAndRemoveUntil(
                    MaterialPageRoute<void>(builder: (_) => const HomeScreen()),
                    (route) => false,
                  );
                },
                child: const Text('Reset Session'),
              ),
            ],
          ),
        ),
      ),
    );
  }
}

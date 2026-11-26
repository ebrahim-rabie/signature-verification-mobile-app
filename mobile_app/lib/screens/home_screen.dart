import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../core/constants/app_constants.dart';
import '../state/enrollment_session.dart';
import 'enrollment_screen.dart';
import 'verification_screen.dart';

class HomeScreen extends ConsumerWidget {
  const HomeScreen({super.key});

  @override
  Widget build(BuildContext context, WidgetRef ref) {
    final session = ref.watch(sessionControllerProvider);

    return Scaffold(
      appBar: AppBar(title: const Text(AppConstants.appTitle)),
      body: SafeArea(
        child: SingleChildScrollView(
          padding: const EdgeInsets.all(24),
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.stretch,
            children: <Widget>[
              const Icon(Icons.draw_outlined, size: 72),
              const SizedBox(height: 16),
              Text(
                'Offline handwritten signature verification',
                style: Theme.of(context).textTheme.headlineSmall,
                textAlign: TextAlign.center,
              ),
              const SizedBox(height: 12),
              const Text(
                'Enroll three genuine signatures, then verify a fourth. '
                'Everything runs on this device. No account, no internet, '
                'and no saved signature data.',
                textAlign: TextAlign.center,
              ),
              const SizedBox(height: 24),
              Card(
                child: Padding(
                  padding: const EdgeInsets.all(16),
                  child: Column(
                    crossAxisAlignment: CrossAxisAlignment.start,
                    children: <Widget>[
                      const Text(
                        'Current session',
                        style: TextStyle(fontWeight: FontWeight.bold),
                      ),
                      const SizedBox(height: 8),
                      Text(
                        session.isComplete
                            ? 'Enrollment complete (3/3 references ready)'
                            : 'Not enrolled (${session.referenceCount}/3 references)',
                      ),
                      const SizedBox(height: 4),
                      const Text(
                        'References are held in memory only and are lost '
                        'when the app restarts.',
                        style: TextStyle(fontSize: 12),
                      ),
                    ],
                  ),
                ),
              ),
              const SizedBox(height: 24),
              FilledButton(
                onPressed: () => Navigator.of(context).push(
                  MaterialPageRoute<void>(
                    builder: (_) => const EnrollmentScreen(),
                  ),
                ),
                child: Text(
                  session.isComplete ? 'Re-enroll' : 'Start Enrollment',
                ),
              ),
              const SizedBox(height: 12),
              FilledButton.tonal(
                onPressed: session.isComplete
                    ? () => Navigator.of(context).push(
                        MaterialPageRoute<void>(
                          builder: (_) => const VerificationScreen(),
                        ),
                      )
                    : null,
                child: const Text('Verify Signature'),
              ),
              const SizedBox(height: 12),
              OutlinedButton(
                onPressed: session.referenceCount == 0 &&
                        session.lastResult == null
                    ? null
                    : () {
                        ref.read(sessionControllerProvider.notifier).reset();
                        ScaffoldMessenger.of(context).showSnackBar(
                          const SnackBar(
                            content: Text('Session cleared. Enroll again to verify.'),
                          ),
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

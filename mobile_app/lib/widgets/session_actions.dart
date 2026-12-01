import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../state/enrollment_session.dart';

class SessionActions extends ConsumerWidget {
  const SessionActions({super.key});

  Future<void> _clear(
    BuildContext context,
    WidgetRef ref,
    String action,
  ) async {
    final confirmed = await showDialog<bool>(
      context: context,
      builder: (dialogContext) => AlertDialog(
        title: Text(action),
        content: const Text(
          'This clears the saved references and current result from this session.',
        ),
        actions: <Widget>[
          TextButton(
            onPressed: () => Navigator.of(dialogContext).pop(false),
            child: const Text('Cancel'),
          ),
          FilledButton(
            onPressed: () => Navigator.of(dialogContext).pop(true),
            child: Text(action),
          ),
        ],
      ),
    );
    if (confirmed != true || !context.mounted) return;

    ref.read(sessionControllerProvider.notifier).reset();
    Navigator.of(context).popUntil((route) => route.isFirst);
    ScaffoldMessenger.of(context).showSnackBar(
      const SnackBar(
        content: Text('References deleted. Start a new enrollment.'),
      ),
    );
  }

  @override
  Widget build(BuildContext context, WidgetRef ref) => PopupMenuButton<String>(
    tooltip: 'Session options',
    onSelected: (action) => _clear(context, ref, action),
    itemBuilder: (context) => const <PopupMenuEntry<String>>[
      PopupMenuItem<String>(
        value: 'Delete references',
        child: Text('Delete references'),
      ),
      PopupMenuItem<String>(value: 'Start over', child: Text('Start over')),
    ],
  );
}

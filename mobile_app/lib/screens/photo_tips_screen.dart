import 'package:flutter/material.dart';

import '../widgets/session_actions.dart';

class PhotoTipsScreen extends StatelessWidget {
  const PhotoTipsScreen({super.key});

  @override
  Widget build(BuildContext context) => Scaffold(
    appBar: AppBar(
      title: const Text('Before you start'),
      actions: const <Widget>[SessionActions()],
    ),
    body: SafeArea(
      child: ListView(
        padding: const EdgeInsets.fromLTRB(20, 10, 20, 24),
        children: <Widget>[
          Container(
            padding: const EdgeInsets.all(18),
            decoration: BoxDecoration(
              color: Theme.of(
                context,
              ).colorScheme.primaryContainer.withValues(alpha: 0.42),
              borderRadius: BorderRadius.circular(22),
            ),
            child: Row(
              children: <Widget>[
                Icon(
                  Icons.light_mode_outlined,
                  size: 36,
                  color: Theme.of(context).colorScheme.primary,
                ),
                const SizedBox(width: 14),
                Expanded(
                  child: Text(
                    'A clear photo helps the model compare the pen strokes.',
                    style: Theme.of(context).textTheme.titleMedium,
                  ),
                ),
              ],
            ),
          ),
          const SizedBox(height: 20),
          Text(
            'For a clear photo',
            style: Theme.of(context).textTheme.titleLarge,
          ),
          const SizedBox(height: 10),
          const _Tip(
            number: '1',
            icon: Icons.table_restaurant_outlined,
            text: 'Put the paper on a flat, plain surface.',
          ),
          const _Tip(
            number: '2',
            icon: Icons.wb_sunny_outlined,
            text: 'Use even light and avoid shadows.',
          ),
          const _Tip(
            number: '3',
            icon: Icons.edit_outlined,
            text: 'Sign with a dark pen.',
          ),
          const _Tip(
            number: '4',
            icon: Icons.fit_screen_outlined,
            text: 'Fit the whole signature inside the guide.',
          ),
          const _Tip(
            number: '5',
            icon: Icons.person_outline,
            text: 'Use a real signature from one person.',
          ),
          const SizedBox(height: 14),
          FilledButton(
            onPressed: () => Navigator.of(context).pop(true),
            child: const Text('Got it'),
          ),
          TextButton(
            onPressed: () => Navigator.of(context).pop(false),
            child: const Text('Cancel'),
          ),
        ],
      ),
    ),
  );
}

class _Tip extends StatelessWidget {
  final String number;
  final IconData icon;
  final String text;

  const _Tip({required this.number, required this.icon, required this.text});

  @override
  Widget build(BuildContext context) => Card(
    child: Padding(
      padding: const EdgeInsets.all(14),
      child: Row(
        children: <Widget>[
          CircleAvatar(
            radius: 20,
            backgroundColor: Theme.of(context).colorScheme.primaryContainer,
            child: Text(
              number,
              style: TextStyle(
                color: Theme.of(context).colorScheme.onPrimaryContainer,
              ),
            ),
          ),
          const SizedBox(width: 14),
          Icon(icon, color: Theme.of(context).colorScheme.primary),
          const SizedBox(width: 12),
          Expanded(child: Text(text)),
        ],
      ),
    ),
  );
}

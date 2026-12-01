import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:signature_verification/core/constants/app_constants.dart';
import 'package:signature_verification/models/signature_embedding.dart';
import 'package:signature_verification/screens/home_screen.dart';
import 'package:signature_verification/state/enrollment_session.dart';

void main() {
  testWidgets('home reflects enrollment state without persisting it', (
    WidgetTester tester,
  ) async {
    final container = ProviderContainer();
    addTearDown(container.dispose);

    await tester.pumpWidget(
      UncontrolledProviderScope(
        container: container,
        child: const MaterialApp(home: HomeScreen()),
      ),
    );

    expect(find.text(AppConstants.appTitle), findsOneWidget);
    expect(find.textContaining('Not enrolled (0/3 references)'), findsOneWidget);

    for (var index = 0; index < 3; index++) {
      container
          .read(sessionControllerProvider.notifier)
          .addReference(SignatureEmbedding(List<double>.filled(128, 0.5)));
    }
    await tester.pump();
    expect(
      find.text('Three reference embeddings are ready on this phone.'),
      findsOneWidget,
    );

    final freshContainer = ProviderContainer();
    addTearDown(freshContainer.dispose);
    expect(freshContainer.read(sessionControllerProvider).referenceCount, 0);
  });

  testWidgets('re-enroll clears old references before opening enrollment', (
    WidgetTester tester,
  ) async {
    final container = ProviderContainer();
    addTearDown(container.dispose);
    final controller = container.read(sessionControllerProvider.notifier);
    for (var index = 0; index < 3; index++) {
      controller.addReference(
        SignatureEmbedding(List<double>.filled(128, 0.5)),
      );
    }

    await tester.pumpWidget(
      UncontrolledProviderScope(
        container: container,
        child: const MaterialApp(home: HomeScreen()),
      ),
    );
    await tester.tap(find.text('Re-enroll'));
    await tester.pumpAndSettle();

    expect(container.read(sessionControllerProvider).referenceCount, 0);
    expect(find.text('Add references'), findsOneWidget);
  });

  testWidgets('the diagnostics button opens device diagnostics', (
    WidgetTester tester,
  ) async {
    await tester.pumpWidget(
      const ProviderScope(child: MaterialApp(home: HomeScreen())),
    );

    await tester.tap(find.byTooltip('Device diagnostics'));
    await tester.pumpAndSettle();

    expect(find.text('Device diagnostics'), findsOneWidget);
    expect(find.text('Run Android parity check'), findsOneWidget);
    expect(find.text('Run 50-run device benchmark'), findsOneWidget);
  });
}

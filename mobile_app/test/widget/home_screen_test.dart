import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:signature_verification/core/constants/app_constants.dart';
import 'package:signature_verification/models/signature_embedding.dart';
import 'package:signature_verification/screens/home_screen.dart';
import 'package:signature_verification/state/enrollment_session.dart';

void main() {
  testWidgets('home reflects enrollment state without persisting it',
      (WidgetTester tester) async {
    final container = ProviderContainer();
    addTearDown(container.dispose);

    await tester.pumpWidget(
      UncontrolledProviderScope(
        container: container,
        child: const MaterialApp(home: HomeScreen()),
      ),
    );

    expect(find.text(AppConstants.appTitle), findsOneWidget);
    expect(find.text('Not enrolled (0/3 references)'), findsOneWidget);

    for (var index = 0; index < 3; index++) {
      container.read(sessionControllerProvider.notifier).addReference(
            SignatureEmbedding(List<double>.filled(128, 0.5)),
          );
    }
    await tester.pump();
    expect(
      find.text('Enrollment complete (3/3 references ready)'),
      findsOneWidget,
    );

    final freshContainer = ProviderContainer();
    addTearDown(freshContainer.dispose);
    expect(
      freshContainer.read(sessionControllerProvider).referenceCount,
      0,
    );
  });
}

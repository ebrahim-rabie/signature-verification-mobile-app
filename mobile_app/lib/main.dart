import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';

import 'core/theme/app_theme.dart';
import 'screens/home_screen.dart';

void main() {
  WidgetsFlutterBinding.ensureInitialized();
  runApp(const ProviderScope(child: SignatureVerificationApp()));
}

class SignatureVerificationApp extends StatelessWidget {
  const SignatureVerificationApp({super.key});

  @override
  Widget build(BuildContext context) {
    return MaterialApp(
      title: 'Offline Signature Verification',
      theme: AppTheme.light(),
      home: const HomeScreen(),
      debugShowCheckedModeBanner: false,
    );
  }
}

import 'dart:io';

import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';

import 'core/constants/app_constants.dart';
import 'core/theme/app_theme.dart';
import 'screens/home_screen.dart';

void main() {
  WidgetsFlutterBinding.ensureInitialized();
  runApp(const ProviderScope(child: SignatureVerificationApp()));
  WidgetsBinding.instance.addPostFrameCallback((_) {
    if (Platform.isAndroid) {
      const MethodChannel(
        AppConstants.inferenceChannel,
      ).invokeMethod<void>('reportFirstFrame').catchError((Object _) {});
    }
  });
}

class SignatureVerificationApp extends StatelessWidget {
  const SignatureVerificationApp({super.key});

  @override
  Widget build(BuildContext context) {
    return MaterialApp(
      title: 'Offline Signature Verification',
      theme: AppTheme.light(),
      darkTheme: AppTheme.dark(),
      themeMode: ThemeMode.system,
      home: const HomeScreen(),
      debugShowCheckedModeBanner: false,
    );
  }
}

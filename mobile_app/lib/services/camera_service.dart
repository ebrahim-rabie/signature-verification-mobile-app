import 'dart:io';

import 'package:camera/camera.dart';
import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:image_picker/image_picker.dart';
import 'package:permission_handler/permission_handler.dart';

import '../screens/camera_capture_screen.dart';

enum CaptureStatus { success, cancelled, permissionDenied, failed }

class CaptureOutcome {
  final CaptureStatus status;
  final CaptureResult? result;
  final String? message;

  const CaptureOutcome._(this.status, {this.result, this.message});

  const CaptureOutcome.success(CaptureResult result)
    : this._(CaptureStatus.success, result: result);
  const CaptureOutcome.cancelled() : this._(CaptureStatus.cancelled);
  const CaptureOutcome.permissionDenied([String? message])
    : this._(
        CaptureStatus.permissionDenied,
        message: message ?? 'Camera permission is needed to take a photo.',
      );
  const CaptureOutcome.failed(String message)
    : this._(CaptureStatus.failed, message: message);
}

class CaptureResult {
  final String path;
  final int byteLength;

  const CaptureResult({required this.path, required this.byteLength});
}

class CameraService {
  final ImagePicker _picker;

  CameraService({ImagePicker? picker}) : _picker = picker ?? ImagePicker();

  Future<CaptureOutcome> capture(
    NavigatorState navigator, {
    int step = 1,
    int total = 3,
    String stepLabel = 'Reference',
  }) async {
    try {
      var permission = await Permission.camera.status;
      if (!permission.isGranted) permission = await Permission.camera.request();
      if (!permission.isGranted) {
        return const CaptureOutcome.permissionDenied();
      }
      if (!navigator.mounted) return const CaptureOutcome.cancelled();
      final path = await navigator.push<String>(
        MaterialPageRoute<String>(
          builder: (_) => CameraCaptureScreen(
            step: step,
            total: total,
            stepLabel: stepLabel,
          ),
        ),
      );
      if (path == null) return const CaptureOutcome.cancelled();
      return _fileOutcome(path);
    } on CameraException catch (error) {
      return CaptureOutcome.failed(
        error.description ??
            'Camera could not start. Try again or import a photo.',
      );
    } on PlatformException catch (error) {
      return CaptureOutcome.failed(
        error.message ?? 'Camera failed. Try again or import a photo.',
      );
    } on Exception catch (error) {
      return CaptureOutcome.failed('Camera failed: $error');
    }
  }

  Future<CaptureOutcome> importImage() async {
    try {
      final file = await _picker.pickImage(
        source: ImageSource.gallery,
        imageQuality: 92,
        maxWidth: 1600,
        maxHeight: 1600,
      );
      if (file == null) return const CaptureOutcome.cancelled();
      return _fileOutcome(file.path);
    } on PlatformException catch (error) {
      final code = error.code.toLowerCase();
      if (code.contains('denied') || code.contains('permission')) {
        return CaptureOutcome.permissionDenied(
          'Photo access was denied. Allow photo access in app Settings.',
        );
      }
      return CaptureOutcome.failed(
        error.message ?? 'Photo import failed. Try another image.',
      );
    } on Exception catch (error) {
      return CaptureOutcome.failed('Photo import failed: $error');
    }
  }

  Future<CaptureOutcome> _fileOutcome(String path) async {
    try {
      final length = await File(path).length();
      return CaptureOutcome.success(
        CaptureResult(path: path, byteLength: length),
      );
    } on Exception catch (error) {
      return CaptureOutcome.failed('The photo could not be opened: $error');
    }
  }

  Future<void> openSettings() => openAppSettings();

  Future<void> deleteTemporary(String path) async {
    try {
      final file = File(path);
      if (await file.exists()) await file.delete();
    } on Exception {
      // The temporary image is app-private; failure to delete is non-fatal.
    }
  }
}

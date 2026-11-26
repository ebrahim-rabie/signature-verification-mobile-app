import 'dart:io';

import 'package:image_picker/image_picker.dart';

class CaptureResult {
  final String path;
  final int byteLength;

  const CaptureResult({required this.path, required this.byteLength});
}

class CameraService {
  final ImagePicker _picker;

  CameraService({ImagePicker? picker}) : _picker = picker ?? ImagePicker();

  Future<CaptureResult?> capture() => _pick(ImageSource.camera);

  Future<CaptureResult?> importImage() => _pick(ImageSource.gallery);

  Future<CaptureResult?> _pick(ImageSource source) async {
    try {
      final file = await _picker.pickImage(
        source: source,
        imageQuality: 92,
        maxWidth: 1600,
        maxHeight: 1600,
      );
      if (file == null) {
        return null;
      }
      final length = await File(file.path).length();
      return CaptureResult(path: file.path, byteLength: length);
    } on Exception {
      return null;
    }
  }

  Future<void> deleteTemporary(String path) async {
    try {
      final file = File(path);
      if (await file.exists()) {
        await file.delete();
      }
    } on Exception {
      // Temporary files are app-private; failure to delete is non-fatal.
    }
  }
}

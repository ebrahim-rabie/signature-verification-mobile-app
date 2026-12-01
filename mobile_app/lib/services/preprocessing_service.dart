import 'dart:io';
import 'dart:ui' as ui;

class PreprocessingService {
  static const int minimumBytes = 2048;
  static const int minimumDimension = 48;

  Future<String?> checkQuality(String path) async {
    final file = File(path);
    if (!await file.exists()) {
      return 'The captured image could not be found. Please try again.';
    }
    if (await file.length() < minimumBytes) {
      return 'The image appears empty or too small. Please recapture.';
    }
    try {
      final bytes = await file.readAsBytes();
      final codec = await ui.instantiateImageCodec(bytes);
      final frame = await codec.getNextFrame();
      final width = frame.image.width;
      final height = frame.image.height;
      frame.image.dispose();
      codec.dispose();
      if (width < minimumDimension || height < minimumDimension) {
        return 'The image resolution is too low. Please recapture.';
      }
      return null;
    } on Exception {
      return 'The image could not be read. Please recapture.';
    }
  }
}

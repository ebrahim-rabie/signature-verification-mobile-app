import 'dart:io';

import 'package:flutter_test/flutter_test.dart';
import 'package:signature_verification/services/preprocessing_service.dart';

void main() {
  late Directory tempDirectory;
  late PreprocessingService service;

  setUp(() async {
    tempDirectory = await Directory.systemTemp.createTemp(
      'signature-preprocessing-test-',
    );
    service = PreprocessingService();
  });

  tearDown(() async {
    if (await tempDirectory.exists()) {
      await tempDirectory.delete(recursive: true);
    }
  });

  test('reports an image file that no longer exists', () async {
    final message = await service.checkQuality(
      '${tempDirectory.path}${Platform.pathSeparator}missing.png',
    );
    expect(message, 'The captured image could not be found. Please try again.');
  });

  test('rejects a too-small image file before decoding', () async {
    final file = File(
      '${tempDirectory.path}${Platform.pathSeparator}empty.png',
    );
    await file.writeAsBytes(List<int>.filled(128, 0));

    final message = await service.checkQuality(file.path);
    expect(message, 'The image appears empty or too small. Please recapture.');
  });
}

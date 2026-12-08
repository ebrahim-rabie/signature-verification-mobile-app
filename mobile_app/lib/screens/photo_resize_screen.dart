import 'dart:io';
import 'dart:math' as math;
import 'dart:ui' as ui;

import 'package:flutter/material.dart';
import '../widgets/session_actions.dart';

class PhotoResizeScreen extends StatefulWidget {
  final String imagePath;

  const PhotoResizeScreen({super.key, required this.imagePath});

  @override
  State<PhotoResizeScreen> createState() => _PhotoResizeScreenState();
}

enum _CropDragMode { move, topLeft, topRight, bottomLeft, bottomRight }

class _PhotoResizeScreenState extends State<PhotoResizeScreen> {
  static const double _minimumCropSide = 48;
  static const double _handleRadius = 28;

  ui.Image? _image;
  Rect? _normalizedCropRect;
  Rect? _imageRect;
  Rect? _currentCropRect;
  Offset? _dragStart;
  Rect? _cropAtDragStart;
  _CropDragMode? _dragMode;
  bool _saving = false;
  String? _error;

  @override
  void initState() {
    super.initState();
    _loadImage();
  }

  Future<void> _loadImage() async {
    try {
      final bytes = await File(widget.imagePath).readAsBytes();
      final codec = await ui.instantiateImageCodec(bytes);
      final frame = await codec.getNextFrame();
      codec.dispose();
      if (!mounted) {
        frame.image.dispose();
        return;
      }
      setState(() {
        _image = frame.image;
      });
    } on Exception catch (error) {
      if (mounted) {
        setState(() {
          _error = 'Could not open this photo: $error';
        });
      }
    }
  }

  Rect _denormalizeCrop(Rect normalized, Rect imageRect) {
    final minSide = math.min(
      _minimumCropSide,
      math.min(imageRect.width, imageRect.height),
    );
    var left = (imageRect.left + normalized.left * imageRect.width)
        .clamp(imageRect.left, imageRect.right - minSide)
        .toDouble();
    var top = (imageRect.top + normalized.top * imageRect.height)
        .clamp(imageRect.top, imageRect.bottom - minSide)
        .toDouble();
    var right = (imageRect.left + normalized.right * imageRect.width)
        .clamp(left + minSide, imageRect.right)
        .toDouble();
    var bottom = (imageRect.top + normalized.bottom * imageRect.height)
        .clamp(top + minSide, imageRect.bottom)
        .toDouble();
    return Rect.fromLTRB(left, top, right, bottom);
  }

  Rect _normalizeCrop(Rect crop, Rect imageRect) => Rect.fromLTRB(
    ((crop.left - imageRect.left) / imageRect.width).clamp(0.0, 1.0).toDouble(),
    ((crop.top - imageRect.top) / imageRect.height).clamp(0.0, 1.0).toDouble(),
    ((crop.right - imageRect.left) / imageRect.width)
        .clamp(0.0, 1.0)
        .toDouble(),
    ((crop.bottom - imageRect.top) / imageRect.height)
        .clamp(0.0, 1.0)
        .toDouble(),
  );

  Rect _initialCrop(Rect imageRect) {
    final maxWidth = imageRect.width * 0.88;
    final maxHeight = imageRect.height * 0.84;
    var cropWidth = maxWidth;
    var cropHeight = cropWidth / 2.0;
    if (cropHeight > maxHeight) {
      cropHeight = maxHeight;
      cropWidth = math.min(maxWidth, cropHeight * 2.0);
    }
    return Rect.fromCenter(
      center: imageRect.center,
      width: cropWidth,
      height: cropHeight,
    );
  }

  Future<void> _rotate90() async {
    final current = _image;
    if (current == null || _saving) return;
    setState(() => _saving = true);
    try {
      final newWidth = current.height;
      final newHeight = current.width;
      final recorder = ui.PictureRecorder();
      final canvas = Canvas(recorder);
      canvas.translate(newWidth.toDouble(), 0);
      canvas.rotate(math.pi / 2.0);
      canvas.drawImage(
        current,
        Offset.zero,
        Paint()..filterQuality = FilterQuality.high,
      );
      final picture = recorder.endRecording();
      final rotated = await picture.toImage(newWidth, newHeight);
      picture.dispose();
      if (!mounted) {
        rotated.dispose();
        return;
      }
      setState(() {
        _image = rotated;
        _normalizedCropRect = null;
        _currentCropRect = null;
        _saving = false;
      });
      current.dispose();
    } on Exception catch (error) {
      if (mounted) {
        setState(() {
          _saving = false;
          _error = 'Could not rotate this photo: $error';
        });
      }
    }
  }

  _CropDragMode _modeFor(Offset point, Rect crop) {
    if ((point - crop.topLeft).distance <= _handleRadius) {
      return _CropDragMode.topLeft;
    }
    if ((point - crop.topRight).distance <= _handleRadius) {
      return _CropDragMode.topRight;
    }
    if ((point - crop.bottomLeft).distance <= _handleRadius) {
      return _CropDragMode.bottomLeft;
    }
    if ((point - crop.bottomRight).distance <= _handleRadius) {
      return _CropDragMode.bottomRight;
    }
    return _CropDragMode.move;
  }

  void _onPanStart(DragStartDetails details) {
    final crop = _currentCropRect;
    if (crop == null) return;
    _dragStart = details.localPosition;
    _cropAtDragStart = crop;
    _dragMode = _modeFor(details.localPosition, crop);
  }

  void _onPanUpdate(DragUpdateDetails details, Rect imageRect) {
    final start = _dragStart;
    final crop = _cropAtDragStart;
    final mode = _dragMode;
    if (start == null || crop == null || mode == null) return;

    final dx = details.localPosition.dx - start.dx;
    final dy = details.localPosition.dy - start.dy;
    final minSide = math.min(
      _minimumCropSide,
      math.min(imageRect.width, imageRect.height),
    );
    late final Rect updated;

    switch (mode) {
      case _CropDragMode.move:
        final left = (crop.left + dx)
            .clamp(imageRect.left, imageRect.right - crop.width)
            .toDouble();
        final top = (crop.top + dy)
            .clamp(imageRect.top, imageRect.bottom - crop.height)
            .toDouble();
        updated = Rect.fromLTWH(left, top, crop.width, crop.height);
      case _CropDragMode.topLeft:
        updated = Rect.fromLTRB(
          (crop.left + dx)
              .clamp(imageRect.left, crop.right - minSide)
              .toDouble(),
          (crop.top + dy)
              .clamp(imageRect.top, crop.bottom - minSide)
              .toDouble(),
          crop.right,
          crop.bottom,
        );
      case _CropDragMode.topRight:
        updated = Rect.fromLTRB(
          crop.left,
          (crop.top + dy)
              .clamp(imageRect.top, crop.bottom - minSide)
              .toDouble(),
          (crop.right + dx)
              .clamp(crop.left + minSide, imageRect.right)
              .toDouble(),
          crop.bottom,
        );
      case _CropDragMode.bottomLeft:
        updated = Rect.fromLTRB(
          (crop.left + dx)
              .clamp(imageRect.left, crop.right - minSide)
              .toDouble(),
          crop.top,
          crop.right,
          (crop.bottom + dy)
              .clamp(crop.top + minSide, imageRect.bottom)
              .toDouble(),
        );
      case _CropDragMode.bottomRight:
        updated = Rect.fromLTRB(
          crop.left,
          crop.top,
          (crop.right + dx)
              .clamp(crop.left + minSide, imageRect.right)
              .toDouble(),
          (crop.bottom + dy)
              .clamp(crop.top + minSide, imageRect.bottom)
              .toDouble(),
        );
    }

    setState(() {
      _normalizedCropRect = _normalizeCrop(updated, imageRect);
      _currentCropRect = updated;
    });
  }

  Future<void> _useCrop() async {
    final image = _image;
    final imageRect = _imageRect;
    final cropRect = _currentCropRect;
    if (image == null || imageRect == null || cropRect == null) return;

    setState(() {
      _saving = true;
      _error = null;
    });

    ui.Image? croppedImage;
    try {
      final sourceRect = Rect.fromLTRB(
        ((cropRect.left - imageRect.left) / imageRect.width * image.width)
            .clamp(0, image.width.toDouble())
            .toDouble(),
        ((cropRect.top - imageRect.top) / imageRect.height * image.height)
            .clamp(0, image.height.toDouble())
            .toDouble(),
        ((cropRect.right - imageRect.left) / imageRect.width * image.width)
            .clamp(0, image.width.toDouble())
            .toDouble(),
        ((cropRect.bottom - imageRect.top) / imageRect.height * image.height)
            .clamp(0, image.height.toDouble())
            .toDouble(),
      );
      final maxSide = 1600.0;
      final scale = math.min(
        1.0,
        maxSide / math.max(sourceRect.width, sourceRect.height),
      );
      final outputWidth = math.max(1, (sourceRect.width * scale).round());
      final outputHeight = math.max(1, (sourceRect.height * scale).round());
      final recorder = ui.PictureRecorder();
      final canvas = Canvas(recorder);
      canvas.drawImageRect(
        image,
        sourceRect,
        Rect.fromLTWH(0, 0, outputWidth.toDouble(), outputHeight.toDouble()),
        Paint()..filterQuality = FilterQuality.high,
      );
      final picture = recorder.endRecording();
      croppedImage = await picture.toImage(outputWidth, outputHeight);
      picture.dispose();
      final bytes = await croppedImage.toByteData(
        format: ui.ImageByteFormat.png,
      );
      if (bytes == null) {
        throw const FormatException('Could not encode the resized photo.');
      }

      final outputFile = File('${widget.imagePath}.resized.png');
      await outputFile.writeAsBytes(bytes.buffer.asUint8List(), flush: true);
      if (!mounted) return;
      Navigator.of(context).pop(outputFile.path);
    } on Exception catch (error) {
      if (mounted) {
        setState(() {
          _saving = false;
          _error = 'Could not resize this photo: $error';
        });
      }
    } finally {
      croppedImage?.dispose();
    }
  }

  @override
  void dispose() {
    _image?.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    final image = _image;
    return Scaffold(
      appBar: AppBar(
        title: const Text('Resize Photo'),
        actions: <Widget>[
          if (image != null)
            IconButton(
              tooltip: 'Rotate 90°',
              icon: const Icon(Icons.rotate_right_rounded),
              onPressed: _saving ? null : _rotate90,
            ),
          const SessionActions(),
        ],
      ),
      body: SafeArea(
        child: Padding(
          padding: const EdgeInsets.all(16),
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.stretch,
            children: <Widget>[
              const Text(
                'Move the crop box to frame the signature. Drag a corner to resize it, then tap Use Photo.',
                textAlign: TextAlign.center,
              ),
              const SizedBox(height: 12),
              Expanded(
                child: image == null
                    ? Center(
                        child: _error == null
                            ? const CircularProgressIndicator()
                            : Text(_error!, textAlign: TextAlign.center),
                      )
                    : LayoutBuilder(
                        builder: (context, constraints) {
                          final fitted = applyBoxFit(
                            BoxFit.contain,
                            Size(
                              image.width.toDouble(),
                              image.height.toDouble(),
                            ),
                            constraints.biggest,
                          );
                          final imageRect = Alignment.center.inscribe(
                            fitted.destination,
                            Offset.zero & constraints.biggest,
                          );
                          final normalized = _normalizedCropRect;
                          final crop = normalized == null
                              ? _initialCrop(imageRect)
                              : _denormalizeCrop(normalized, imageRect);
                          _imageRect = imageRect;
                          _currentCropRect = crop;
                          return GestureDetector(
                            behavior: HitTestBehavior.opaque,
                            onPanStart: _onPanStart,
                            onPanUpdate: (details) =>
                                _onPanUpdate(details, imageRect),
                            onPanEnd: (_) {
                              _dragStart = null;
                              _cropAtDragStart = null;
                              _dragMode = null;
                            },
                            child: CustomPaint(
                              painter: _CropPainter(
                                image: image,
                                imageRect: imageRect,
                                cropRect: crop,
                              ),
                              child: const SizedBox.expand(),
                            ),
                          );
                        },
                      ),
              ),
              if (_error != null && image != null) ...<Widget>[
                const SizedBox(height: 8),
                Text(
                  _error!,
                  textAlign: TextAlign.center,
                  style: TextStyle(color: Theme.of(context).colorScheme.error),
                ),
              ],
              const SizedBox(height: 12),
              FilledButton(
                onPressed: image == null || _saving ? null : _useCrop,
                child: _saving
                    ? const SizedBox(
                        height: 20,
                        width: 20,
                        child: CircularProgressIndicator(strokeWidth: 2),
                      )
                    : const Text('Use Photo'),
              ),
              TextButton(
                onPressed: _saving ? null : () => Navigator.of(context).pop(),
                child: const Text('Cancel'),
              ),
            ],
          ),
        ),
      ),
    );
  }
}

class _CropPainter extends CustomPainter {
  final ui.Image image;
  final Rect imageRect;
  final Rect cropRect;

  const _CropPainter({
    required this.image,
    required this.imageRect,
    required this.cropRect,
  });

  @override
  void paint(Canvas canvas, Size size) {
    canvas.drawImageRect(
      image,
      Rect.fromLTWH(0, 0, image.width.toDouble(), image.height.toDouble()),
      imageRect,
      Paint()..filterQuality = FilterQuality.medium,
    );

    final shade = Path()..addRect(Offset.zero & size);
    shade.addRect(cropRect);
    shade.fillType = PathFillType.evenOdd;
    canvas.drawPath(
      shade,
      Paint()..color = Colors.black.withValues(alpha: 0.55),
    );
    canvas.drawRect(
      cropRect,
      Paint()
        ..color = Colors.white
        ..style = PaintingStyle.stroke
        ..strokeWidth = 2,
    );

    final handlePaint = Paint()..color = Colors.white;
    for (final point in <Offset>[
      cropRect.topLeft,
      cropRect.topRight,
      cropRect.bottomLeft,
      cropRect.bottomRight,
    ]) {
      canvas.drawCircle(point, 7, handlePaint);
      canvas.drawCircle(
        point,
        7,
        Paint()
          ..color = Colors.black54
          ..style = PaintingStyle.stroke
          ..strokeWidth = 1.5,
      );
    }
  }

  @override
  bool shouldRepaint(covariant _CropPainter oldDelegate) =>
      oldDelegate.image != image ||
      oldDelegate.imageRect != imageRect ||
      oldDelegate.cropRect != cropRect;
}

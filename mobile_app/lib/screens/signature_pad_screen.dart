import 'dart:io';
import 'dart:math' as math;
import 'dart:ui' as ui;

import 'package:flutter/material.dart';
import 'package:flutter/services.dart';

import '../widgets/session_actions.dart';
import '../widgets/signature_flow_components.dart';

class SignaturePadScreen extends StatefulWidget {
  final int step;
  final int total;
  final String stepLabel;

  const SignaturePadScreen({
    super.key,
    this.step = 1,
    this.total = 3,
    this.stepLabel = 'Reference',
  });

  @override
  State<SignaturePadScreen> createState() => _SignaturePadScreenState();
}

class _SignaturePadScreenState extends State<SignaturePadScreen> {
  final List<List<Offset>> _strokes = <List<Offset>>[];
  List<Offset>? _activeStroke;
  double _strokeWidth = 3.0;
  Size _canvasSize = const Size(600, 300);
  bool _saving = false;
  String? _error;

  bool get _hasInk => _strokes.any((stroke) => stroke.length >= 2);

  void _onPanStart(DragStartDetails details) {
    final point = _clamp(details.localPosition);
    setState(() {
      _error = null;
      _activeStroke = <Offset>[point];
      _strokes.add(_activeStroke!);
    });
  }

  void _onPanUpdate(DragUpdateDetails details) {
    final active = _activeStroke;
    if (active == null) return;
    final point = _clamp(details.localPosition);
    if (active.isEmpty || (active.last - point).distance >= 1.5) {
      setState(() => active.add(point));
    }
  }

  void _onPanEnd(DragEndDetails _) {
    _activeStroke = null;
  }

  Offset _clamp(Offset p) => Offset(
    p.dx.clamp(0.0, _canvasSize.width),
    p.dy.clamp(0.0, _canvasSize.height),
  );

  void _undo() {
    if (_strokes.isEmpty) return;
    HapticFeedback.selectionClick();
    setState(() {
      _strokes.removeLast();
      _error = null;
    });
  }

  void _clear() {
    if (_strokes.isEmpty) return;
    HapticFeedback.selectionClick();
    setState(() {
      _strokes.clear();
      _activeStroke = null;
      _error = null;
    });
  }

  Future<void> _saveAndUse() async {
    if (!_hasInk || _saving) {
      setState(() => _error = 'Draw your signature inside the box first.');
      return;
    }
    HapticFeedback.mediumImpact();
    setState(() {
      _saving = true;
      _error = null;
    });

    ui.Image? rendered;
    try {
      const outWidth = 512;
      const outHeight = 256;
      final scaleX = outWidth / math.max(1.0, _canvasSize.width);
      final scaleY = outHeight / math.max(1.0, _canvasSize.height);

      final recorder = ui.PictureRecorder();
      final canvas = Canvas(recorder);
      canvas.drawRect(
        Rect.fromLTWH(0, 0, outWidth.toDouble(), outHeight.toDouble()),
        Paint()..color = Colors.white,
      );

      final paint = Paint()
        ..color = const Color(0xFF111111)
        ..style = PaintingStyle.stroke
        ..strokeCap = StrokeCap.round
        ..strokeJoin = StrokeJoin.round
        ..strokeWidth = _strokeWidth
        ..isAntiAlias = true;

      for (final stroke in _strokes) {
        if (stroke.length < 2) continue;
        final path = _buildSmoothPath(stroke, scaleX, scaleY);
        canvas.drawPath(path, paint);
      }

      final picture = recorder.endRecording();
      rendered = await picture.toImage(outWidth, outHeight);
      picture.dispose();

      final byteData = await rendered.toByteData(
        format: ui.ImageByteFormat.png,
      );
      if (byteData == null) {
        throw const FormatException('Could not encode drawn signature.');
      }

      final tempFile = File(
        '${Directory.systemTemp.path}${Platform.pathSeparator}'
        'virtual_sig_${DateTime.now().microsecondsSinceEpoch}.png',
      );
      await tempFile.writeAsBytes(
        byteData.buffer.asUint8List(),
        flush: true,
      );

      if (!mounted) return;
      Navigator.of(context).pop(tempFile.path);
    } on Exception catch (error) {
      if (mounted) {
        setState(() {
          _saving = false;
          _error = 'Could not save signature: $error';
        });
      }
    } finally {
      rendered?.dispose();
    }
  }

  static Path _buildSmoothPath(
    List<Offset> points,
    double scaleX,
    double scaleY,
  ) {
    final path = Path();
    path.moveTo(points.first.dx * scaleX, points.first.dy * scaleY);
    for (var i = 1; i < points.length - 1; i++) {
      final curr = points[i];
      final next = points[i + 1];
      final midX = (curr.dx + next.dx) * 0.5 * scaleX;
      final midY = (curr.dy + next.dy) * 0.5 * scaleY;
      path.quadraticBezierTo(curr.dx * scaleX, curr.dy * scaleY, midX, midY);
    }
    final last = points.last;
    path.lineTo(last.dx * scaleX, last.dy * scaleY);
    return path;
  }

  @override
  Widget build(BuildContext context) {
    final colors = Theme.of(context).colorScheme;
    return Scaffold(
      appBar: AppBar(
        title: Text(
          'Draw ${widget.stepLabel.toLowerCase()} ${widget.step} of ${widget.total}',
        ),
        actions: const <Widget>[SessionActions()],
      ),
      body: SafeArea(
        child: Padding(
          padding: const EdgeInsets.fromLTRB(18, 8, 18, 20),
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.stretch,
            children: <Widget>[
              FlowProgress(
                step: widget.step,
                total: widget.total,
                label: widget.stepLabel == 'Reference'
                    ? 'Reference ${widget.step} of ${widget.total}'
                    : 'Verify a new signature',
              ),
              const SizedBox(height: 12),
              Text(
                'Sign naturally inside the white box using your finger or stylus.',
                style: Theme.of(context).textTheme.bodyLarge,
              ),
              const SizedBox(height: 14),
              Expanded(
                child: Center(
                  child: AspectRatio(
                    aspectRatio: 2.0,
                    child: LayoutBuilder(
                      builder: (context, constraints) {
                        _canvasSize = constraints.biggest;
                        return Container(
                          clipBehavior: Clip.antiAlias,
                          decoration: BoxDecoration(
                            color: Colors.white,
                            borderRadius: BorderRadius.circular(20),
                            border: Border.all(
                              color: colors.primary.withValues(alpha: 0.45),
                              width: 2,
                            ),
                            boxShadow: <BoxShadow>[
                              BoxShadow(
                                color: Colors.black.withValues(alpha: 0.06),
                                blurRadius: 10,
                                offset: const Offset(0, 4),
                              ),
                            ],
                          ),
                          child: GestureDetector(
                            behavior: HitTestBehavior.opaque,
                            onPanStart: _onPanStart,
                            onPanUpdate: _onPanUpdate,
                            onPanEnd: _onPanEnd,
                            child: CustomPaint(
                              painter: _SignaturePadPainter(
                                strokes: _strokes,
                                strokeWidth: _strokeWidth,
                              ),
                              child: const SizedBox.expand(),
                            ),
                          ),
                        );
                      },
                    ),
                  ),
                ),
              ),
              const SizedBox(height: 12),
              Row(
                mainAxisAlignment: MainAxisAlignment.spaceBetween,
                children: <Widget>[
                  SegmentedButton<double>(
                    segments: const <ButtonSegment<double>>[
                      ButtonSegment<double>(value: 2.0, label: Text('Thin')),
                      ButtonSegment<double>(value: 3.0, label: Text('Medium')),
                      ButtonSegment<double>(value: 4.0, label: Text('Thick')),
                    ],
                    selected: <double>{_strokeWidth},
                    onSelectionChanged: (values) =>
                        setState(() => _strokeWidth = values.first),
                    showSelectedIcon: false,
                  ),
                  Row(
                    children: <Widget>[
                      IconButton(
                        tooltip: 'Undo stroke',
                        onPressed: _strokes.isEmpty || _saving ? null : _undo,
                        icon: const Icon(Icons.undo_rounded),
                      ),
                      IconButton(
                        tooltip: 'Clear pad',
                        onPressed: _strokes.isEmpty || _saving ? null : _clear,
                        icon: const Icon(Icons.delete_outline_rounded),
                      ),
                    ],
                  ),
                ],
              ),
              if (_error != null) ...<Widget>[
                const SizedBox(height: 8),
                Text(
                  _error!,
                  textAlign: TextAlign.center,
                  style: TextStyle(color: colors.error),
                ),
              ],
              const SizedBox(height: 12),
              FilledButton.icon(
                onPressed: _hasInk && !_saving ? _saveAndUse : null,
                icon: _saving
                    ? const SizedBox.square(
                        dimension: 18,
                        child: CircularProgressIndicator(strokeWidth: 2),
                      )
                    : const Icon(Icons.check),
                label: const Text('Use signature'),
              ),
            ],
          ),
        ),
      ),
    );
  }
}

class _SignaturePadPainter extends CustomPainter {
  final List<List<Offset>> strokes;
  final double strokeWidth;

  const _SignaturePadPainter({
    required this.strokes,
    required this.strokeWidth,
  });

  @override
  void paint(Canvas canvas, Size size) {
    final guidePaint = Paint()
      ..color = const Color(0x22000000)
      ..strokeWidth = 1;
    final baseline = size.height * 0.74;
    canvas.drawLine(
      Offset(size.width * 0.06, baseline),
      Offset(size.width * 0.94, baseline),
      guidePaint,
    );

    final inkPaint = Paint()
      ..color = const Color(0xFF111111)
      ..style = PaintingStyle.stroke
      ..strokeCap = StrokeCap.round
      ..strokeJoin = StrokeJoin.round
      ..strokeWidth = strokeWidth
      ..isAntiAlias = true;

    for (final stroke in strokes) {
      if (stroke.length < 2) continue;
      final path = _SignaturePadScreenState._buildSmoothPath(stroke, 1.0, 1.0);
      canvas.drawPath(path, inkPaint);
    }
  }

  @override
  bool shouldRepaint(covariant _SignaturePadPainter oldDelegate) => true;
}

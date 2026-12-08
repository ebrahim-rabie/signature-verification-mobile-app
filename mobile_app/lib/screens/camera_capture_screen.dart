import 'dart:async';
import 'dart:math' as math;

import 'package:camera/camera.dart';
import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../services/service_providers.dart';
import '../widgets/session_actions.dart';
import '../widgets/signature_flow_components.dart';

class CameraCaptureScreen extends ConsumerStatefulWidget {
  final int step;
  final int total;
  final String stepLabel;

  const CameraCaptureScreen({
    super.key,
    this.step = 1,
    this.total = 3,
    this.stepLabel = 'Reference',
  });

  @override
  ConsumerState<CameraCaptureScreen> createState() =>
      _CameraCaptureScreenState();
}

class _CameraCaptureScreenState extends ConsumerState<CameraCaptureScreen>
    with WidgetsBindingObserver {
  CameraController? _controller;
  bool _takingPhoto = false;
  bool _torchOn = false;
  Offset? _focusPoint;
  Timer? _focusTimer;
  String? _error;
  int _cameraGeneration = 0;

  @override
  void initState() {
    super.initState();
    WidgetsBinding.instance.addObserver(this);
    _initializeCamera();
  }

  Future<void> _initializeCamera() async {
    final generation = ++_cameraGeneration;
    try {
      final cameras = await availableCameras();
      if (cameras.isEmpty) {
        throw CameraException('noCamera', 'No camera is available.');
      }
      final camera = cameras.firstWhere(
        (item) => item.lensDirection == CameraLensDirection.back,
        orElse: () => cameras.first,
      );
      final controller = CameraController(
        camera,
        ResolutionPreset.high,
        enableAudio: false,
        imageFormatGroup: ImageFormatGroup.jpeg,
      );
      await controller.initialize();
      if (!mounted || generation != _cameraGeneration) {
        await controller.dispose();
        return;
      }
      final old = _controller;
      setState(() {
        _controller = controller;
        _torchOn = false;
        _error = null;
      });
      await old?.dispose();
    } on CameraException catch (error) {
      if (mounted) setState(() => _error = _cameraMessage(error));
    } on Exception catch (error) {
      if (mounted) setState(() => _error = 'Camera could not start: $error');
    }
  }

  String _cameraMessage(CameraException error) => switch (error.code) {
    'CameraAccessDenied' || 'cameraPermission' =>
      'Camera permission was denied. Allow camera access in Settings.',
    'CameraAccessDeniedWithoutPrompt' =>
      'Camera access is blocked. Allow it in app Settings.',
    'CameraAccessDeniedPermanently' =>
      'Camera access is blocked. Allow it in app Settings.',
    _ => error.description ?? 'Camera failed. Please try again.',
  };

  @override
  void didChangeAppLifecycleState(AppLifecycleState state) {
    if (state == AppLifecycleState.inactive ||
        state == AppLifecycleState.paused) {
      _cameraGeneration++;
      final controller = _controller;
      _controller = null;
      controller?.dispose();
    } else if (state == AppLifecycleState.resumed && _controller == null) {
      _initializeCamera();
    }
  }

  Future<void> _toggleTorch() async {
    final controller = _controller;
    if (controller == null || !controller.value.isInitialized) return;
    final next = !_torchOn;
    try {
      await controller.setFlashMode(next ? FlashMode.torch : FlashMode.off);
      if (mounted) {
        HapticFeedback.selectionClick();
        setState(() => _torchOn = next);
      }
    } on Exception {
      // Some devices/emulators do not expose torch mode.
    }
  }

  Future<void> _onTapToFocus(TapDownDetails details, BoxConstraints box) async {
    final controller = _controller;
    if (controller == null || !controller.value.isInitialized) return;
    final local = details.localPosition;
    final nx = (local.dx / box.maxWidth).clamp(0.0, 1.0);
    final ny = (local.dy / box.maxHeight).clamp(0.0, 1.0);
    _focusTimer?.cancel();
    setState(() => _focusPoint = local);
    _focusTimer = Timer(const Duration(milliseconds: 900), () {
      if (mounted) setState(() => _focusPoint = null);
    });
    try {
      await controller.setFocusPoint(Offset(nx, ny));
      await controller.setExposurePoint(Offset(nx, ny));
    } on Exception {
      // Focus point API may not be supported on all cameras.
    }
  }

  Future<void> _takePicture() async {
    final controller = _controller;
    if (_takingPhoto || controller == null || !controller.value.isInitialized) {
      return;
    }
    HapticFeedback.mediumImpact();
    setState(() {
      _takingPhoto = true;
      _error = null;
    });
    try {
      final photo = await controller.takePicture();
      if (_torchOn) {
        try {
          await controller.setFlashMode(FlashMode.off);
        } on Exception {
          // Non-fatal.
        }
      }
      if (mounted) Navigator.of(context).pop(photo.path);
    } on CameraException catch (error) {
      if (mounted) setState(() => _error = _cameraMessage(error));
    } on Exception catch (error) {
      if (mounted) setState(() => _error = 'Photo capture failed: $error');
    } finally {
      if (mounted) setState(() => _takingPhoto = false);
    }
  }

  @override
  void dispose() {
    _cameraGeneration++;
    _focusTimer?.cancel();
    WidgetsBinding.instance.removeObserver(this);
    _controller?.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    final controller = _controller;
    final ready = controller?.value.isInitialized == true;
    return Scaffold(
      appBar: AppBar(
        title: Text('${widget.stepLabel} ${widget.step} of ${widget.total}'),
        actions: <Widget>[
          if (ready)
            IconButton(
              tooltip: _torchOn ? 'Turn flash off' : 'Turn flash on',
              icon: Icon(
                _torchOn ? Icons.flash_on_rounded : Icons.flash_off_rounded,
              ),
              onPressed: _toggleTorch,
            ),
          const SessionActions(),
        ],
      ),
      body: SafeArea(
        child: Padding(
          padding: const EdgeInsets.fromLTRB(16, 8, 16, 20),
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
                'Fit the whole signature inside the guide.',
                style: Theme.of(context).textTheme.bodyLarge,
              ),
              const SizedBox(height: 14),
              Expanded(
                child: ClipRRect(
                  borderRadius: BorderRadius.circular(24),
                  child: ColoredBox(
                    color: Colors.black,
                    child: Center(
                      child: ready
                          ? LayoutBuilder(
                              builder: (context, constraints) =>
                                  GestureDetector(
                                    behavior: HitTestBehavior.opaque,
                                    onTapDown: (details) =>
                                        _onTapToFocus(details, constraints),
                                    child: Stack(
                                      fit: StackFit.expand,
                                      children: <Widget>[
                                        CameraPreview(controller!),
                                        const IgnorePointer(
                                          child: CustomPaint(
                                            painter: _GuidePainter(),
                                          ),
                                        ),
                                        if (_focusPoint != null)
                                          Positioned(
                                            left: _focusPoint!.dx - 26,
                                            top: _focusPoint!.dy - 26,
                                            child: IgnorePointer(
                                              child: Container(
                                                width: 52,
                                                height: 52,
                                                decoration: BoxDecoration(
                                                  shape: BoxShape.circle,
                                                  border: Border.all(
                                                    color: const Color(
                                                      0xFF80CBC4,
                                                    ),
                                                    width: 2.5,
                                                  ),
                                                ),
                                              ),
                                            ),
                                          ),
                                      ],
                                    ),
                                  ),
                            )
                          : _error == null
                          ? const CircularProgressIndicator()
                          : Padding(
                              padding: const EdgeInsets.all(24),
                              child: Column(
                                mainAxisSize: MainAxisSize.min,
                                children: <Widget>[
                                  const Icon(
                                    Icons.no_photography_outlined,
                                    size: 40,
                                    color: Colors.white70,
                                  ),
                                  const SizedBox(height: 12),
                                  Text(
                                    _error!,
                                    textAlign: TextAlign.center,
                                    style: const TextStyle(color: Colors.white),
                                  ),
                                ],
                              ),
                            ),
                    ),
                  ),
                ),
              ),
              const SizedBox(height: 12),
              if (_error != null && ready)
                StatusBanner(
                  title: 'Camera problem',
                  message: _error!,
                  isGood: false,
                ),
              if (_error?.toLowerCase().contains('permission') == true ||
                  _error?.toLowerCase().contains('blocked') == true)
                TextButton.icon(
                  onPressed: () =>
                      ref.read(cameraServiceProvider).openSettings(),
                  icon: const Icon(Icons.settings_outlined),
                  label: const Text('Open Settings'),
                ),
              Text(
                'Keep the paper flat, use even light, and hold still.',
                textAlign: TextAlign.center,
                style: Theme.of(context).textTheme.bodySmall?.copyWith(
                  color: Theme.of(context).colorScheme.onSurfaceVariant,
                ),
              ),
              const SizedBox(height: 10),
              FilledButton.icon(
                onPressed: ready && !_takingPhoto ? _takePicture : null,
                icon: _takingPhoto
                    ? const SizedBox.square(
                        dimension: 18,
                        child: CircularProgressIndicator(strokeWidth: 2),
                      )
                    : const Icon(Icons.camera_alt_outlined),
                label: const Text('Take photo'),
              ),
            ],
          ),
        ),
      ),
    );
  }
}

class _GuidePainter extends CustomPainter {
  const _GuidePainter();

  @override
  void paint(Canvas canvas, Size size) {
    final frameWidth = size.width * 0.88;
    final frameHeight = math.min(frameWidth / 2.0, size.height * 0.42);
    final frame = Rect.fromCenter(
      center: Offset(size.width / 2, size.height / 2),
      width: frameWidth,
      height: frameHeight,
    );
    final rrect = RRect.fromRectAndRadius(frame, const Radius.circular(14));
    final shade = Path()
      ..addRect(Offset.zero & size)
      ..addRRect(rrect)
      ..fillType = PathFillType.evenOdd;
    canvas.drawPath(
      shade,
      Paint()..color = Colors.black.withValues(alpha: 0.42),
    );
    final paint = Paint()
      ..color = Colors.white
      ..style = PaintingStyle.stroke
      ..strokeWidth = 2.5;
    canvas.drawRRect(rrect, paint);
    const corner = 22.0;
    final cornerPaint = Paint()
      ..color = const Color(0xFF80CBC4)
      ..strokeWidth = 5
      ..strokeCap = StrokeCap.round;
    for (final point in <Offset>[
      frame.topLeft,
      frame.topRight,
      frame.bottomLeft,
      frame.bottomRight,
    ]) {
      final xDirection = point.dx == frame.left ? 1.0 : -1.0;
      final yDirection = point.dy == frame.top ? 1.0 : -1.0;
      canvas.drawLine(
        point,
        point.translate(corner * xDirection, 0),
        cornerPaint,
      );
      canvas.drawLine(
        point,
        point.translate(0, corner * yDirection),
        cornerPaint,
      );
    }
  }

  @override
  bool shouldRepaint(covariant _GuidePainter oldDelegate) => false;
}

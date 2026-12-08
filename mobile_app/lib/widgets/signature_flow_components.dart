import 'dart:io';
import 'dart:typed_data';

import 'package:flutter/material.dart';

class FlowProgress extends StatelessWidget {
  final int step;
  final int total;
  final String label;

  const FlowProgress({
    super.key,
    required this.step,
    required this.total,
    required this.label,
  });

  @override
  Widget build(BuildContext context) {
    final colors = Theme.of(context).colorScheme;
    return Column(
      crossAxisAlignment: CrossAxisAlignment.start,
      children: [
        Row(
          children: [
            Expanded(
              child: Text(
                label,
                style: Theme.of(context).textTheme.titleMedium,
              ),
            ),
            Text(
              '$step / $total',
              style: Theme.of(context).textTheme.labelLarge,
            ),
          ],
        ),
        const SizedBox(height: 12),
        Row(
          children: List.generate(
            total,
            (index) => Expanded(
              child: AnimatedContainer(
                duration: const Duration(milliseconds: 180),
                height: 6,
                margin: EdgeInsets.only(right: index == total - 1 ? 0 : 6),
                decoration: BoxDecoration(
                  color: index < step
                      ? colors.primary
                      : colors.surfaceContainerHighest,
                  borderRadius: BorderRadius.circular(99),
                ),
              ),
            ),
          ),
        ),
      ],
    );
  }
}

class SignaturePreview extends StatelessWidget {
  final String? imagePath;
  final String placeholder;
  final double height;

  const SignaturePreview({
    super.key,
    this.imagePath,
    this.placeholder = 'Signature preview',
    this.height = 220,
  });

  @override
  Widget build(BuildContext context) {
    final colors = Theme.of(context).colorScheme;
    return Container(
      height: height,
      clipBehavior: Clip.antiAlias,
      decoration: BoxDecoration(
        color: colors.surfaceContainerHighest.withValues(alpha: 0.45),
        borderRadius: BorderRadius.circular(22),
        border: Border.all(color: colors.outlineVariant),
      ),
      child: imagePath == null
          ? _Placeholder(placeholder: placeholder)
          : Image.file(File(imagePath!), fit: BoxFit.contain),
    );
  }
}

class _Placeholder extends StatelessWidget {
  final String placeholder;
  const _Placeholder({required this.placeholder});

  @override
  Widget build(BuildContext context) {
    final colors = Theme.of(context).colorScheme;
    return Stack(
      children: [
        Positioned.fill(
          child: CustomPaint(
            painter: _PaperLinePainter(color: colors.outlineVariant),
          ),
        ),
        Center(
          child: Column(
            mainAxisSize: MainAxisSize.min,
            children: [
              Icon(Icons.draw_outlined, size: 44, color: colors.primary),
              const SizedBox(height: 8),
              Text(
                placeholder,
                style: Theme.of(context).textTheme.labelLarge?.copyWith(
                  color: colors.onSurfaceVariant,
                ),
              ),
            ],
          ),
        ),
      ],
    );
  }
}

class _PaperLinePainter extends CustomPainter {
  final Color color;
  const _PaperLinePainter({required this.color});

  @override
  void paint(Canvas canvas, Size size) {
    final paint = Paint()
      ..color = color.withValues(alpha: 0.38)
      ..strokeWidth = 1;
    final baseline = size.height * 0.73;
    canvas.drawLine(
      Offset(size.width * 0.08, baseline),
      Offset(size.width * 0.92, baseline),
      paint,
    );
  }

  @override
  bool shouldRepaint(covariant _PaperLinePainter oldDelegate) =>
      oldDelegate.color != color;
}

class StatusBanner extends StatelessWidget {
  final String title;
  final String message;
  final bool isGood;
  final IconData? icon;

  const StatusBanner({
    super.key,
    required this.title,
    required this.message,
    required this.isGood,
    this.icon,
  });

  @override
  Widget build(BuildContext context) {
    final colors = Theme.of(context).colorScheme;
    final color = isGood ? const Color(0xFF38A169) : colors.error;
    return Container(
      padding: const EdgeInsets.all(16),
      decoration: BoxDecoration(
        color: color.withValues(alpha: 0.12),
        borderRadius: BorderRadius.circular(18),
        border: Border.all(color: color.withValues(alpha: 0.3)),
      ),
      child: Row(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          Icon(
            icon ?? (isGood ? Icons.check_circle : Icons.warning_amber_rounded),
            color: color,
          ),
          const SizedBox(width: 12),
          Expanded(
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.start,
              children: [
                Text(
                  title,
                  style: TextStyle(color: color, fontWeight: FontWeight.w700),
                ),
                const SizedBox(height: 4),
                Text(message, style: TextStyle(color: colors.onSurface)),
              ],
            ),
          ),
        ],
      ),
    );
  }
}

class ReferenceTiles extends StatelessWidget {
  final int count;
  final int? highlightedIndex;
  final List<Uint8List?> previews;
  final ValueChanged<int>? onTapReference;

  const ReferenceTiles({
    super.key,
    required this.count,
    this.highlightedIndex,
    this.previews = const <Uint8List?>[],
    this.onTapReference,
  });

  @override
  Widget build(BuildContext context) {
    final colors = Theme.of(context).colorScheme;
    return Row(
      children: List.generate(3, (index) {
        final saved = index < count;
        final highlighted = index == highlightedIndex;
        final preview = index < previews.length ? previews[index] : null;
        final canTap = saved && onTapReference != null;
        return Expanded(
          child: Padding(
            padding: EdgeInsets.only(right: index == 2 ? 0 : 8),
            child: InkWell(
              onTap: canTap ? () => onTapReference!(index) : null,
              borderRadius: BorderRadius.circular(16),
              child: Container(
                height: 82,
                clipBehavior: Clip.antiAlias,
                decoration: BoxDecoration(
                  color: highlighted
                      ? colors.errorContainer.withValues(alpha: 0.65)
                      : preview != null
                      ? Colors.white
                      : colors.surfaceContainerHighest.withValues(alpha: 0.55),
                  border: Border.all(
                    color: highlighted ? colors.error : colors.outlineVariant,
                    width: highlighted ? 1.8 : 1.0,
                  ),
                  borderRadius: BorderRadius.circular(16),
                ),
                child: preview != null
                    ? Stack(
                        fit: StackFit.expand,
                        children: <Widget>[
                          Padding(
                            padding: const EdgeInsets.fromLTRB(4, 4, 4, 20),
                            child: Image.memory(
                              preview,
                              fit: BoxFit.contain,
                              gaplessPlayback: true,
                            ),
                          ),
                          Positioned(
                            left: 0,
                            right: 0,
                            bottom: 0,
                            child: Container(
                              padding: const EdgeInsets.symmetric(
                                vertical: 2,
                                horizontal: 4,
                              ),
                              color: colors.surface.withValues(alpha: 0.88),
                              child: Text(
                                canTap
                                    ? 'Ref ${index + 1} · Tap to redo'
                                    : 'Reference ${index + 1}',
                                textAlign: TextAlign.center,
                                maxLines: 1,
                                overflow: TextOverflow.ellipsis,
                                style: Theme.of(context).textTheme.labelSmall
                                    ?.copyWith(fontSize: 10),
                              ),
                            ),
                          ),
                        ],
                      )
                    : Column(
                        mainAxisAlignment: MainAxisAlignment.center,
                        children: <Widget>[
                          Icon(
                            saved ? Icons.draw : Icons.add,
                            size: 20,
                            color: highlighted
                                ? colors.error
                                : colors.onSurfaceVariant,
                          ),
                          Text(
                            'Reference ${index + 1}',
                            style: Theme.of(context).textTheme.labelSmall,
                          ),
                        ],
                      ),
              ),
            ),
          ),
        );
      }),
    );
  }
}

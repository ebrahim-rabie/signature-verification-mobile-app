import 'dart:math' as math;
import 'dart:typed_data';

class SignatureEmbedding {
  final Float32List values;
  final Uint8List? previewPng;

  SignatureEmbedding(List<double> values, {this.previewPng})
      : values = Float32List.fromList(values);

  SignatureEmbedding.fromFloat32List(this.values, {this.previewPng});

  int get dimension => values.length;

  static SignatureEmbedding normalized(List<double> values) {
    final norm = values.fold<double>(
      0.0,
      (sum, value) => sum + value * value,
    );
    if (norm == 0.0) {
      return SignatureEmbedding(values);
    }
    final scale = 1.0 / math.sqrt(norm);
    return SignatureEmbedding(values.map((value) => value * scale).toList());
  }

  double dot(SignatureEmbedding other) {
    final count = dimension < other.dimension ? dimension : other.dimension;
    var total = 0.0;
    for (var i = 0; i < count; i++) {
      total += values[i] * other.values[i];
    }
    return total;
  }
}

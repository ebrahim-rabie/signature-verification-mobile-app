import 'dart:typed_data';

class SignatureEmbedding {
  final Float32List values;

  SignatureEmbedding(List<double> values)
      : values = Float32List.fromList(values);

  SignatureEmbedding.fromFloat32List(this.values);

  int get dimension => values.length;

  static SignatureEmbedding normalized(List<double> values) {
    final norm = values.fold<double>(
      0.0,
      (sum, value) => sum + value * value,
    );
    if (norm == 0.0) {
      return SignatureEmbedding(values);
    }
    final scale = 1.0 / _sqrt(norm);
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

  static double _sqrt(double value) {
    var guess = value;
    for (var i = 0; i < 12; i++) {
      guess = (guess + value / guess) / 2.0;
    }
    return guess;
  }
}

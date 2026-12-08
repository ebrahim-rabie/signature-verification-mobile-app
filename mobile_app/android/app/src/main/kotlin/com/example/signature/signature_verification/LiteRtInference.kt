package com.example.signature.signature_verification

import org.tensorflow.lite.Interpreter
import java.nio.ByteBuffer
import java.nio.ByteOrder

class LiteRtInference(modelBytes: ByteArray) : AutoCloseable {
    private val modelBuffer = ByteBuffer
        .allocateDirect(modelBytes.size)
        .order(ByteOrder.nativeOrder())
        .apply {
            put(modelBytes)
            rewind()
        }

    private val interpreter = Interpreter(
        modelBuffer,
        Interpreter.Options().setNumThreads(2),
    )

    init {
        val inputShape = interpreter.getInputTensor(0).shape()
        val expectedInput = intArrayOf(1, Preprocessor.INPUT_HEIGHT, Preprocessor.INPUT_WIDTH, 1)
        check(inputShape.contentEquals(expectedInput)) {
            "Unexpected TFLite input shape: ${inputShape.contentToString()}"
        }
        val outputShape = interpreter.getOutputTensor(0).shape()
        check(outputShape.contentEquals(intArrayOf(1, 128))) {
            "Unexpected TFLite output shape: ${outputShape.contentToString()}"
        }
    }

    fun infer(inputValues: FloatArray): FloatArray {
        val expectedLength = Preprocessor.INPUT_HEIGHT * Preprocessor.INPUT_WIDTH
        require(inputValues.size == expectedLength) {
            "Expected $expectedLength input values, received ${inputValues.size}."
        }

        val input = ByteBuffer
            .allocateDirect(expectedLength * Float.SIZE_BYTES)
            .order(ByteOrder.nativeOrder())
        inputValues.forEach(input::putFloat)
        input.rewind()

        val output = ByteBuffer
            .allocateDirect(128 * Float.SIZE_BYTES)
            .order(ByteOrder.nativeOrder())
        interpreter.run(input, output)
        output.rewind()
        return FloatArray(128) { output.float }.also { values ->
            check(values.all { it.isFinite() }) {
                "The TFLite model returned a non-finite embedding."
            }
        }
    }

    override fun close() {
        interpreter.close()
    }
}

package com.example.signature.signature_verification

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import java.nio.FloatBuffer

class OnnxInference(modelBytes: ByteArray) : AutoCloseable {
    private val environment = OrtEnvironment.getEnvironment()
    private val options = OrtSession.SessionOptions()
    private val session = environment.createSession(modelBytes, options)
    private val inputName: String = session.inputNames.first()

    fun infer(tensor: FloatArray): FloatArray {
        val inputSize = Preprocessor.INPUT_SIZE.toLong()
        val shape = longArrayOf(1L, 3L, inputSize, inputSize)
        var input: OnnxTensor? = null
        var results: OrtSession.Result? = null
        try {
            input = OnnxTensor.createTensor(environment, FloatBuffer.wrap(tensor), shape)
            results = session.run(mapOf(inputName to input))
            val value = results[0].value
            val raw = when (value) {
                is FloatArray -> value
                is Array<*> -> (value[0] as? FloatArray)
                    ?: throw IllegalStateException("Unsupported ONNX output shape")
                else -> throw IllegalStateException("Unsupported ONNX output type")
            }
            return normalizeLength(raw)
        } finally {
            results?.close()
            input?.close()
        }
    }

    private fun normalizeLength(raw: FloatArray): FloatArray {
        val target = 128
        val output = FloatArray(target)
        for (index in 0 until target) {
            output[index] = if (index < raw.size) raw[index] else 0f
        }
        var norm = 0f
        for (value in output) norm += value * value
        if (norm > 0f) {
            val scale = 1f / kotlin.math.sqrt(norm)
            for (index in 0 until target) output[index] *= scale
        }
        return output
    }

    override fun close() {
        session.close()
        options.close()
    }
}

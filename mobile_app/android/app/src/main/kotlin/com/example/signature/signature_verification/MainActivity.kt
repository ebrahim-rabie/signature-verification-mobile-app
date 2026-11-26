package com.example.signature.signature_verification

import android.graphics.BitmapFactory
import io.flutter.embedding.android.FlutterActivity
import io.flutter.embedding.engine.FlutterEngine
import io.flutter.plugin.common.MethodCall
import io.flutter.plugin.common.MethodChannel

class MainActivity : FlutterActivity() {
    private var inference: OnnxInference? = null

    override fun configureFlutterEngine(flutterEngine: FlutterEngine) {
        super.configureFlutterEngine(flutterEngine)
        MethodChannel(flutterEngine.dartExecutor.binaryMessenger, CHANNEL)
            .setMethodCallHandler { call, result -> handle(call, result) }
    }

    private fun handle(call: MethodCall, result: MethodChannel.Result) {
        when (call.method) {
            "initialize" -> {
                val asset = call.argument<String>("modelAsset")
                    ?: "assets/models/signature_model.onnx"
                try {
                    val bytes = readAsset(asset)
                    inference?.close()
                    inference = OnnxInference(bytes)
                    result.success(true)
                } catch (error: Exception) {
                    result.error("MODEL_LOAD_FAILED", error.message, null)
                }
            }

            "infer" -> {
                val path = call.argument<String>("path")
                if (path == null) {
                    result.error("INVALID_PATH", "No image path was provided.", null)
                    return
                }
                val engine = inference
                if (engine == null) {
                    result.error("MODEL_NOT_LOADED", "Initialize the model first.", null)
                    return
                }
                try {
                    val bitmap = BitmapFactory.decodeFile(path)
                        ?: throw IllegalArgumentException("Image could not be decoded.")
                    val (tensor, qualityError) = Preprocessor.preprocess(bitmap)
                    if (qualityError != null) {
                        result.success(
                            mapOf(
                                "embedding" to emptyList<Float>(),
                                "qualityError" to qualityError,
                            ),
                        )
                    } else {
                        val embedding = engine.infer(tensor)
                        result.success(
                            mapOf(
                                "embedding" to embedding.toList(),
                                "qualityError" to null,
                            ),
                        )
                    }
                } catch (error: Exception) {
                    result.error("INFERENCE_FAILED", error.message, null)
                }
            }

            "release" -> {
                inference?.close()
                inference = null
                result.success(null)
            }

            else -> result.notImplemented()
        }
    }

    private fun readAsset(asset: String): ByteArray {
        val candidates = listOf(
            "flutter_assets/$asset",
            asset,
            asset.removePrefix("assets/"),
        )
        var lastError: Exception? = null
        for (candidate in candidates) {
            try {
                return assets.open(candidate).use { it.readBytes() }
            } catch (error: Exception) {
                lastError = error
            }
        }
        throw lastError ?: IllegalStateException("Model asset not found.")
    }

    override fun onDestroy() {
        inference?.close()
        inference = null
        super.onDestroy()
    }

    companion object {
        private const val CHANNEL =
            "com.example.signature.signature_verification/inference"
    }
}

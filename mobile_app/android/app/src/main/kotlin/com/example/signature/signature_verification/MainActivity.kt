package com.example.signature.signature_verification

import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.os.Debug
import android.os.Handler
import android.os.Looper
import android.os.SystemClock
import android.util.Log
import io.flutter.embedding.android.FlutterActivity
import io.flutter.embedding.engine.FlutterEngine
import io.flutter.plugin.common.MethodCall
import io.flutter.plugin.common.MethodChannel
import org.json.JSONArray
import org.opencv.android.OpenCVLoader
import java.util.concurrent.Executors
import kotlin.math.abs
import kotlin.math.sqrt

class MainActivity : FlutterActivity() {
    private var inference: LiteRtInference? = null
    private val inferenceExecutor = Executors.newSingleThreadExecutor()
    private val mainHandler = Handler(Looper.getMainLooper())
    private val activityCreatedAtNanos = SystemClock.elapsedRealtimeNanos()

    override fun configureFlutterEngine(flutterEngine: FlutterEngine) {
        super.configureFlutterEngine(flutterEngine)
        MethodChannel(flutterEngine.dartExecutor.binaryMessenger, CHANNEL)
            .setMethodCallHandler { call, result -> handle(call, result) }
    }

    private fun handle(call: MethodCall, result: MethodChannel.Result) {
        when (call.method) {
            "initialize" -> {
                val asset = call.argument<String>("modelAsset")
                    ?: "assets/models/signature_encoder.tflite"
                try {
                    check(OpenCVLoader.initLocal()) {
                        "OpenCV could not be initialized."
                    }
                    val bytes = readAsset(asset)
                    inference?.close()
                    inference = LiteRtInference(bytes)
                    Log.i(PERF_TAG, "model_initialized size_bytes=${bytes.size}")
                    result.success(true)
                } catch (error: Exception) {
                    result.error("MODEL_LOAD_FAILED", error.message, null)
                }
            }

            "reportFirstFrame" -> {
                val startupMs = elapsedMillis(activityCreatedAtNanos)
                val memory = memoryStats()
                Log.i(
                    PERF_TAG,
                    "first_flutter_frame_ms=$startupMs ${memoryLog(memory)}",
                )
                result.success(mapOf("startup_ms" to startupMs) + memory)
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
                inferenceExecutor.execute {
                    try {
                        val response = inferFile(path, engine)
                        mainHandler.post { result.success(response) }
                    } catch (error: Exception) {
                        mainHandler.post {
                            result.error("INFERENCE_FAILED", error.message, null)
                        }
                    }
                }
            }

            "benchmark" -> {
                val path = call.argument<String>("path")
                val runs = (call.argument<Int>("runs") ?: 50).coerceIn(1, 200)
                if (path == null) {
                    result.error("INVALID_PATH", "No image path was provided.", null)
                    return
                }
                val engine = inference
                if (engine == null) {
                    result.error("MODEL_NOT_LOADED", "Initialize the model first.", null)
                    return
                }
                inferenceExecutor.execute {
                    try {
                        // Warm up the interpreter before collecting the requested runs.
                        val warmup = inferFile(path, engine, logTimings = false)
                        val warmupError = warmup["qualityError"] as String?
                        check(warmupError == null) { warmupError ?: "Invalid image." }
                        var preprocessTotal = 0.0
                        var inferenceTotal = 0.0
                        var total = 0.0
                        repeat(runs) {
                            val sample = inferFile(path, engine, logTimings = false)
                            val qualityError = sample["qualityError"] as String?
                            check(qualityError == null) {
                                qualityError ?: "Invalid image."
                            }
                            preprocessTotal += sample["preprocess_ms"] as Double
                            inferenceTotal += sample["inference_ms"] as Double
                            total += sample["total_ms"] as Double
                        }
                        val memory = memoryStats()
                        val response = mapOf(
                            "runs" to runs,
                            "preprocess_avg_ms" to preprocessTotal / runs,
                            "inference_avg_ms" to inferenceTotal / runs,
                            "total_avg_ms" to total / runs,
                            "memory_pss_kb" to memory["memory_pss_kb"],
                            "memory_private_dirty_kb" to memory["memory_private_dirty_kb"],
                        )
                        Log.i(
                            PERF_TAG,
                            "benchmark runs=$runs " +
                                "preprocess_avg_ms=${response["preprocess_avg_ms"]} " +
                                "encode_avg_ms=${response["inference_avg_ms"]} " +
                                "total_avg_ms=${response["total_avg_ms"]} ${memoryLog(memory)}",
                        )
                        mainHandler.post { result.success(response) }
                    } catch (error: Exception) {
                        mainHandler.post {
                            result.error("BENCHMARK_FAILED", error.message, null)
                        }
                    }
                }
            }

            "runParity" -> {
                val engine = inference
                if (engine == null) {
                    result.error("MODEL_NOT_LOADED", "Initialize the model first.", null)
                    return
                }
                inferenceExecutor.execute {
                    try {
                        val response = runParity(engine)
                        mainHandler.post { result.success(response) }
                    } catch (error: Exception) {
                        mainHandler.post {
                            result.error("PARITY_FAILED", error.message, null)
                        }
                    }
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

    private fun inferFile(
        path: String,
        engine: LiteRtInference,
        logTimings: Boolean = true,
    ): Map<String, Any?> {
        val totalStart = SystemClock.elapsedRealtimeNanos()
        val bitmap = BitmapFactory.decodeFile(path)
            ?: throw IllegalArgumentException("Image could not be decoded.")
        val preprocessStart = SystemClock.elapsedRealtimeNanos()
        val processed = try {
            Preprocessor.preprocess(bitmap)
        } finally {
            bitmap.recycle()
        }
        val preprocessMs = nanosToMillis(SystemClock.elapsedRealtimeNanos() - preprocessStart)
        if (processed.qualityError != null) {
            return mapOf(
                "embedding" to emptyList<Float>(),
                "qualityError" to processed.qualityError,
                "preprocess_ms" to preprocessMs,
                "inference_ms" to 0.0,
                "total_ms" to nanosToMillis(SystemClock.elapsedRealtimeNanos() - totalStart),
            )
        }
        val inferenceStart = SystemClock.elapsedRealtimeNanos()
        val embedding = engine.infer(processed.tensor!!)
        val inferenceMs = nanosToMillis(SystemClock.elapsedRealtimeNanos() - inferenceStart)
        val totalMs = nanosToMillis(SystemClock.elapsedRealtimeNanos() - totalStart)
        if (logTimings) {
            Log.i(
                PERF_TAG,
                "inference preprocess_ms=$preprocessMs encode_ms=$inferenceMs " +
                    "total_ms=$totalMs ${memoryLog(memoryStats())}",
            )
        }
        return mapOf(
            "embedding" to embedding.toList(),
            "qualityError" to null,
            "preprocess_ms" to preprocessMs,
            "inference_ms" to inferenceMs,
            "total_ms" to totalMs,
        )
    }

    private fun runParity(engine: LiteRtInference): Map<String, Any> {
        val manifest = JSONArray(readAsset("phase3_parity/parity_expected.json").toString(Charsets.UTF_8))
        val samples = mutableListOf<Map<String, Any>>()
        for (index in 0 until manifest.length()) {
            val item = manifest.getJSONObject(index)
            val fileName = item.getString("file")
            val bitmap = assets.open("phase3_parity/$fileName").use(BitmapFactory::decodeStream)
                ?: throw IllegalArgumentException("Could not decode parity sample $fileName.")
            val processed = try {
                Preprocessor.preprocess(bitmap)
            } finally {
                bitmap.recycle()
            }
            check(processed.qualityError == null) {
                "Parity sample $fileName failed preprocessing: ${processed.qualityError}"
            }
            val actual = engine.infer(processed.tensor!!)
            val expectedJson = item.getJSONArray("expected_embedding")
            check(expectedJson.length() == actual.size) {
                "Expected ${actual.size} values for $fileName, got ${expectedJson.length()}."
            }
            var maxAbs = 0.0
            var absTotal = 0.0
            var dot = 0.0
            var actualNorm = 0.0
            var expectedNorm = 0.0
            for (i in actual.indices) {
                val expected = expectedJson.getDouble(i)
                val delta = abs(actual[i] - expected)
                maxAbs = maxOf(maxAbs, delta)
                absTotal += delta
                dot += actual[i] * expected
                actualNorm += actual[i] * actual[i]
                expectedNorm += expected * expected
            }
            val cosine = dot / (sqrt(actualNorm) * sqrt(expectedNorm))
            samples += mapOf(
                "file" to fileName,
                "max_abs_difference" to maxAbs,
                "mean_abs_difference" to absTotal / actual.size,
                "cosine_similarity" to cosine,
            )
        }
        val maximumDifference = samples.maxOf { it["max_abs_difference"] as Double }
        Log.i(PERF_TAG, "parity samples=${samples.size} max_abs_difference=$maximumDifference")
        return mapOf("samples" to samples, "max_abs_difference" to maximumDifference)
    }

    private fun memoryStats(): Map<String, Int> {
        val info = Debug.MemoryInfo()
        Debug.getMemoryInfo(info)
        return mapOf(
            "memory_pss_kb" to info.totalPss,
            "memory_private_dirty_kb" to info.totalPrivateDirty,
        )
    }

    private fun memoryLog(memory: Map<String, Int>): String =
        "memory_pss_kb=${memory["memory_pss_kb"]} " +
            "memory_private_dirty_kb=${memory["memory_private_dirty_kb"]}"

    private fun elapsedMillis(startNanos: Long): Double =
        nanosToMillis(SystemClock.elapsedRealtimeNanos() - startNanos)

    private fun nanosToMillis(nanos: Long): Double = nanos / 1_000_000.0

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
        inferenceExecutor.shutdownNow()
        super.onDestroy()
    }

    companion object {
        private const val CHANNEL =
            "com.example.signature.signature_verification/inference"
        private const val PERF_TAG = "SignaturePerf"
    }
}

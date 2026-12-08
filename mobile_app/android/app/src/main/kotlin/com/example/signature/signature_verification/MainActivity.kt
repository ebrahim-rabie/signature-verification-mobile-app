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
import org.json.JSONObject
import org.opencv.android.OpenCVLoader
import org.opencv.core.Core
import org.opencv.core.Mat
import org.opencv.core.MatOfByte
import org.opencv.imgcodecs.Imgcodecs
import java.io.File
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
                if (BuildConfig.BUILD_TYPE != "debug" && BuildConfig.BUILD_TYPE != "profile") {
                    result.notImplemented()
                    return
                }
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
            Preprocessor.preprocess(bitmap, includePreviewPng = logTimings)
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
            "previewPng" to processed.previewPng,
            "qualityError" to null,
            "preprocess_ms" to preprocessMs,
            "inference_ms" to inferenceMs,
            "total_ms" to totalMs,
        )
    }

    private fun runParity(engine: LiteRtInference): Map<String, Any> {
        val outputDirectory = File(getExternalFilesDir(null) ?: filesDir, "phase3_parity")
        val appImagesDirectory = File(outputDirectory, "app").apply { mkdirs() }
        val pythonImagesDirectory = File(outputDirectory, "python").apply { mkdirs() }
        val manifest = JSONArray(readAsset("phase3_parity/parity_expected.json").toString(Charsets.UTF_8))
        val stageManifest = JSONObject(
            readAsset("phase3_parity/python_stages.json").toString(Charsets.UTF_8),
        )
        val samples = mutableListOf<Map<String, Any>>()
        val stageNames = listOf(
            "gray",
            "background_normalized",
            "otsu_mask",
            "after_component_filter",
            "crop",
            "resized",
            "preprocessed",
        )
        for (index in 0 until manifest.length()) {
            val item = manifest.getJSONObject(index)
            val fileName = item.getString("file")
            val stageItem = stageManifest.getJSONObject(fileName)
            val stem = fileName.removeSuffix("_original.png")
            val bitmap = assets.open("phase3_parity/$fileName").use(BitmapFactory::decodeStream)
                ?: throw IllegalArgumentException("Could not decode parity sample $fileName.")
            val processed = try {
                Preprocessor.preprocess(bitmap, captureDebugStages = true)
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

            val appFinalFile = File(appImagesDirectory, "${stem}_preprocessed.png")
            val pythonFinalFile = File(pythonImagesDirectory, "${stem}_preprocessed.png")
            val appFinalPng = processed.debugPngs.getValue("preprocessed")
            val pythonFinalPng = readAsset(
                "phase3_parity/${stageItem.getString("preprocessed_png")}",
            )
            appFinalFile.writeBytes(appFinalPng)
            pythonFinalFile.writeBytes(pythonFinalPng)

            val pythonStageFiles = stageItem.getJSONObject("stages")
            val stageDifferences = linkedMapOf<String, Map<String, Any>>()
            var firstDifferentStage: String? = null
            for (stageName in stageNames) {
                val appPng = processed.debugPngs[stageName]
                    ?: throw IllegalStateException("Missing Android parity stage $stageName.")
                val pythonPng = if (stageName == "preprocessed") {
                    pythonFinalPng
                } else {
                    readAsset("phase3_parity/${pythonStageFiles.getString(stageName)}")
                }
                val appStageFile = if (stageName == "preprocessed") {
                    appFinalFile
                } else {
                    File(appImagesDirectory, "${stem}_$stageName.png")
                }
                val pythonStageFile = if (stageName == "preprocessed") {
                    pythonFinalFile
                } else {
                    File(pythonImagesDirectory, "${stem}_$stageName.png")
                }
                appStageFile.writeBytes(appPng)
                pythonStageFile.writeBytes(pythonPng)
                val difference = comparePngs(appPng, pythonPng)
                stageDifferences[stageName] = difference
                val changedPixels = difference["different_pixels"] as Int
                val sameShape = difference["same_shape"] as Boolean
                if (firstDifferentStage == null && (!sameShape || changedPixels > 0)) {
                    firstDifferentStage = stageName
                }
            }

            samples += mapOf(
                "file" to fileName,
                "max_abs_difference" to maxAbs,
                "mean_abs_difference" to absTotal / actual.size,
                "cosine_similarity" to cosine,
                "cosine_distance" to (1.0 - cosine),
                "pixel_difference" to stageDifferences.getValue("preprocessed"),
                "first_different_stage" to (firstDifferentStage ?: "none"),
                "stage_differences" to stageDifferences,
                "app_preprocessed_png" to appFinalFile.absolutePath,
                "python_preprocessed_png" to pythonFinalFile.absolutePath,
            )
        }
        val maximumDifference = samples.maxOf { it["max_abs_difference"] as Double }
        val jsonFile = File(outputDirectory, "android_parity.json")
        val report = mapOf(
            "samples" to samples,
            "max_abs_difference" to maximumDifference,
            "output_directory" to outputDirectory.absolutePath,
            "json_path" to jsonFile.absolutePath,
        )
        jsonFile.writeText(JSONObject(report).toString(2))
        Log.i(
            PERF_TAG,
            "parity samples=${samples.size} max_abs_difference=$maximumDifference " +
                "json=${jsonFile.absolutePath}",
        )
        return report
    }

    private fun comparePngs(actualPng: ByteArray, expectedPng: ByteArray): Map<String, Any> {
        val actualBytes = MatOfByte().apply { fromArray(*actualPng) }
        val expectedBytes = MatOfByte().apply { fromArray(*expectedPng) }
        val actual = Imgcodecs.imdecode(actualBytes, Imgcodecs.IMREAD_GRAYSCALE)
        val expected = Imgcodecs.imdecode(expectedBytes, Imgcodecs.IMREAD_GRAYSCALE)
        val difference = Mat()
        try {
            check(!actual.empty() && !expected.empty()) { "Could not decode a parity PNG." }
            val sameShape = actual.rows() == expected.rows() && actual.cols() == expected.cols()
            if (!sameShape) {
                return mapOf(
                    "same_shape" to false,
                    "actual_width" to actual.cols(),
                    "actual_height" to actual.rows(),
                    "expected_width" to expected.cols(),
                    "expected_height" to expected.rows(),
                    "max_abs_difference" to -1.0,
                    "mean_abs_difference" to -1.0,
                    "different_pixels" to -1,
                    "pixel_count" to 0,
                )
            }
            Core.absdiff(actual, expected, difference)
            return mapOf(
                "same_shape" to true,
                "width" to actual.cols(),
                "height" to actual.rows(),
                "max_abs_difference" to Core.minMaxLoc(difference).maxVal,
                "mean_abs_difference" to Core.mean(difference).`val`[0],
                "different_pixels" to Core.countNonZero(difference),
                "pixel_count" to actual.total().toInt(),
            )
        } finally {
            actualBytes.release()
            expectedBytes.release()
            actual.release()
            expected.release()
            difference.release()
        }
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

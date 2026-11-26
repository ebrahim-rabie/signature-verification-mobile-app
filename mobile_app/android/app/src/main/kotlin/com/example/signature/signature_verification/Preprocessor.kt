package com.example.signature.signature_verification

import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Canvas
import android.graphics.Color
import kotlin.math.max
import kotlin.math.min

object Preprocessor {
    const val INPUT_SIZE = 224
    private const val BACKGROUND_RADIUS = 15
    private const val CROP_MARGIN = 0.12f
    private const val MIN_DIMENSION = 64
    private const val MIN_INK_RATIO = 1f / 2000f

    fun preprocess(bitmap: Bitmap): Pair<FloatArray, String?> {
        val width = bitmap.width
        val height = bitmap.height
        if (width < MIN_DIMENSION || height < MIN_DIMENSION) {
            return Pair(FloatArray(0), "Image resolution is too low. Please recapture.")
        }

        val pixels = IntArray(width * height)
        bitmap.getPixels(pixels, 0, width, 0, 0, width, height)
        val gray = FloatArray(width * height)
        for (i in pixels.indices) {
            val red = (pixels[i] shr 16) and 0xFF
            val green = (pixels[i] shr 8) and 0xFF
            val blue = pixels[i] and 0xFF
            gray[i] = 0.299f * red + 0.587f * green + 0.114f * blue
        }

        val background = boxBlur(gray, width, height, BACKGROUND_RADIUS)
        val corrected = FloatArray(width * height)
        for (i in gray.indices) {
            corrected[i] = (gray[i] / maxOf(1f, background[i]) * 255f).coerceIn(0f, 255f)
        }
        val denoised = median3(corrected, width, height)
        val threshold = otsu(denoised)

        val ink = BooleanArray(width * height)
        var inkCount = 0
        for (i in denoised.indices) {
            ink[i] = denoised[i] < threshold
            if (ink[i]) inkCount++
        }
        if (inkCount < width * height * MIN_INK_RATIO) {
            return Pair(FloatArray(0), "Signature appears empty. Please recapture.")
        }

        var minX = width
        var minY = height
        var maxX = -1
        var maxY = -1
        for (y in 0 until height) {
            for (x in 0 until width) {
                if (ink[y * width + x]) {
                    minX = min(minX, x)
                    minY = min(minY, y)
                    maxX = max(maxX, x)
                    maxY = max(maxY, y)
                }
            }
        }

        val binaryPixels = IntArray(width * height)
        for (i in ink.indices) {
            val value = if (ink[i]) 0 else 255
            binaryPixels[i] = (0xFF shl 24) or (value shl 16) or (value shl 8) or value
        }
        val binaryBitmap = Bitmap.createBitmap(binaryPixels, width, height, Bitmap.Config.ARGB_8888)

        val boxWidth = maxX - minX + 1
        val boxHeight = maxY - minY + 1
        val marginX = max(2, (boxWidth * CROP_MARGIN).toInt())
        val marginY = max(2, (boxHeight * CROP_MARGIN).toInt())
        val x0 = max(0, minX - marginX)
        val y0 = max(0, minY - marginY)
        val x1 = min(width - 1, maxX + marginX)
        val y1 = min(height - 1, maxY + marginY)
        val cropped = Bitmap.createBitmap(binaryBitmap, x0, y0, x1 - x0 + 1, y1 - y0 + 1)

        val canvasBitmap = Bitmap.createBitmap(INPUT_SIZE, INPUT_SIZE, Bitmap.Config.ARGB_8888)
        val canvas = Canvas(canvasBitmap)
        canvas.drawColor(Color.WHITE)
        val scale = min(
            INPUT_SIZE.toFloat() / cropped.width,
            INPUT_SIZE.toFloat() / cropped.height,
        )
        val scaledWidth = max(1, (cropped.width * scale).toInt())
        val scaledHeight = max(1, (cropped.height * scale).toInt())
        val scaled = Bitmap.createScaledBitmap(cropped, scaledWidth, scaledHeight, true)
        canvas.drawBitmap(scaled, (INPUT_SIZE - scaledWidth) / 2f, (INPUT_SIZE - scaledHeight) / 2f, null)

        val finalPixels = IntArray(INPUT_SIZE * INPUT_SIZE)
        canvasBitmap.getPixels(finalPixels, 0, INPUT_SIZE, 0, 0, INPUT_SIZE, INPUT_SIZE)
        val plane = INPUT_SIZE * INPUT_SIZE
        val tensor = FloatArray(3 * plane)
        for (y in 0 until INPUT_SIZE) {
            for (x in 0 until INPUT_SIZE) {
                val value = ((finalPixels[y * INPUT_SIZE + x] shr 16) and 0xFF) / 255f
                val normalized = (value - 0.5f) / 0.5f
                val index = y * INPUT_SIZE + x
                tensor[index] = normalized
                tensor[plane + index] = normalized
                tensor[2 * plane + index] = normalized
            }
        }
        return Pair(tensor, null)
    }

    private fun boxBlur(source: FloatArray, width: Int, height: Int, radius: Int): FloatArray {
        val stride = width + 1
        val integral = FloatArray((height + 1) * stride)
        for (y in 0 until height) {
            var rowSum = 0f
            for (x in 0 until width) {
                rowSum += source[y * width + x]
                integral[(y + 1) * stride + x + 1] = integral[y * stride + x + 1] + rowSum
            }
        }
        val output = FloatArray(source.size)
        for (y in 0 until height) {
            for (x in 0 until width) {
                val left = max(0, x - radius)
                val right = min(width - 1, x + radius)
                val top = max(0, y - radius)
                val bottom = min(height - 1, y + radius)
                val sum = integral[(bottom + 1) * stride + right + 1] -
                    integral[top * stride + right + 1] -
                    integral[(bottom + 1) * stride + left] +
                    integral[top * stride + left]
                output[y * width + x] = sum / ((right - left + 1) * (bottom - top + 1))
            }
        }
        return output
    }

    private fun median3(source: FloatArray, width: Int, height: Int): FloatArray {
        val output = FloatArray(source.size)
        val window = FloatArray(9)
        for (y in 0 until height) {
            for (x in 0 until width) {
                var index = 0
                for (dy in -1..1) {
                    for (dx in -1..1) {
                        val yy = min(height - 1, max(0, y + dy))
                        val xx = min(width - 1, max(0, x + dx))
                        window[index++] = source[yy * width + xx]
                    }
                }
                java.util.Arrays.sort(window)
                output[y * width + x] = window[4]
            }
        }
        return output
    }

    private fun otsu(data: FloatArray): Int {
        val histogram = IntArray(256)
        for (value in data) {
            histogram[value.toInt().coerceIn(0, 255)]++
        }
        val total = data.size
        var globalSum = 0.0
        for (level in 0..255) {
            globalSum += level * histogram[level]
        }
        var weightBackground = 0
        var sumBackground = 0.0
        var bestVariance = -1.0
        var bestThreshold = 127
        for (level in 0..255) {
            weightBackground += histogram[level]
            if (weightBackground == 0) continue
            val weightForeground = total - weightBackground
            if (weightForeground == 0) break
            sumBackground += level * histogram[level]
            val meanBackground = sumBackground / weightBackground
            val meanForeground = (globalSum - sumBackground) / weightForeground
            val difference = meanBackground - meanForeground
            val variance = weightBackground.toDouble() * weightForeground * difference * difference
            if (variance > bestVariance) {
                bestVariance = variance
                bestThreshold = level
            }
        }
        return bestThreshold
    }
}

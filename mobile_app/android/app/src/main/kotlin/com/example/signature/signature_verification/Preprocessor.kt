package com.example.signature.signature_verification

import android.graphics.Bitmap
import org.opencv.android.Utils
import org.opencv.core.Core
import org.opencv.core.CvType
import org.opencv.core.Mat
import org.opencv.core.MatOfDouble
import org.opencv.core.Rect
import org.opencv.core.Scalar
import org.opencv.core.Size
import org.opencv.imgproc.Imgproc
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt

object Preprocessor {
    const val INPUT_SIZE = 128
    private const val MAX_SIDE = 1600
    private const val MIN_SIDE = 48
    private const val CROP_MARGIN = 0.08
    private const val MIN_COMPONENT_AREA = 12
    private const val MIN_INK_RATIO = 0.0004
    private const val MIN_LAPLACIAN_VARIANCE = 8.0

    data class Result(val tensor: FloatArray?, val qualityError: String?)

    fun preprocess(bitmap: Bitmap): Result {
        if (bitmap.width < MIN_SIDE || bitmap.height < MIN_SIDE) {
            return Result(null, "Image resolution is too low. Please recapture.")
        }

        val allocated = mutableListOf<Mat>()
        fun mat(): Mat = Mat().also(allocated::add)

        try {
            val rgba = mat()
            Utils.bitmapToMat(bitmap, rgba)
            val gray = mat()
            Imgproc.cvtColor(rgba, gray, Imgproc.COLOR_RGBA2GRAY)

            var workingGray = gray
            val longestSide = max(gray.cols(), gray.rows())
            if (longestSide > MAX_SIDE) {
                val scale = MAX_SIDE.toDouble() / longestSide
                val targetWidth = max(1, (gray.cols() * scale).toInt())
                val targetHeight = max(1, (gray.rows() * scale).toInt())
                workingGray = mat()
                Imgproc.resize(
                    gray,
                    workingGray,
                    Size(targetWidth.toDouble(), targetHeight.toDouble()),
                    0.0,
                    0.0,
                    Imgproc.INTER_AREA,
                )
            }

            val laplacian = mat()
            Imgproc.Laplacian(workingGray, laplacian, CvType.CV_64F)
            val laplacianMean = MatOfDouble().also(allocated::add)
            val laplacianStdDev = MatOfDouble().also(allocated::add)
            Core.meanStdDev(laplacian, laplacianMean, laplacianStdDev)
            val deviation = laplacianStdDev.get(0, 0)?.firstOrNull() ?: 0.0
            if (deviation * deviation < MIN_LAPLACIAN_VARIANCE) {
                return Result(
                    null,
                    "Photo is blurry. Hold the phone steady and recapture.",
                )
            }

            val background = mat()
            val dilationKernel = Imgproc.getStructuringElement(
                Imgproc.MORPH_RECT,
                Size(5.0, 5.0),
            ).also(allocated::add)
            Imgproc.dilate(workingGray, background, dilationKernel)

            val blurKernel = max(21, max(workingGray.cols(), workingGray.rows()) / 40)
                .let { if (it % 2 == 0) it + 1 else it }
            val normalizedBackground = mat()
            Imgproc.medianBlur(background, normalizedBackground, blurKernel)
            val normalized = mat()
            Core.divide(workingGray, normalizedBackground, normalized, 255.0, CvType.CV_8U)

            val binary = mat()
            val threshold = Imgproc.threshold(
                normalized,
                binary,
                0.0,
                255.0,
                Imgproc.THRESH_BINARY or Imgproc.THRESH_OTSU,
            )
            val ink = mat()
            Core.compare(normalized, Scalar(threshold), ink, Core.CMP_LT)

            val labels = mat()
            val stats = mat()
            val centroids = mat()
            val componentCount = Imgproc.connectedComponentsWithStats(
                ink,
                labels,
                stats,
                centroids,
                8,
                CvType.CV_32S,
            )
            val keptInk = mat()
            keptInk.create(workingGray.rows(), workingGray.cols(), CvType.CV_8UC1)
            keptInk.setTo(Scalar(0.0))
            val componentMask = mat()
            var left = workingGray.cols()
            var top = workingGray.rows()
            var right = -1
            var bottom = -1
            for (component in 1 until componentCount) {
                val area = stats.get(component, Imgproc.CC_STAT_AREA)?.firstOrNull()?.toInt() ?: 0
                if (area < MIN_COMPONENT_AREA) continue
                val x = stats.get(component, Imgproc.CC_STAT_LEFT)?.firstOrNull()?.toInt() ?: continue
                val y = stats.get(component, Imgproc.CC_STAT_TOP)?.firstOrNull()?.toInt() ?: continue
                val width = stats.get(component, Imgproc.CC_STAT_WIDTH)?.firstOrNull()?.toInt() ?: continue
                val height = stats.get(component, Imgproc.CC_STAT_HEIGHT)?.firstOrNull()?.toInt() ?: continue
                Core.compare(labels, Scalar(component.toDouble()), componentMask, Core.CMP_EQ)
                Core.bitwise_or(keptInk, componentMask, keptInk)
                left = min(left, x)
                top = min(top, y)
                right = max(right, x + width - 1)
                bottom = max(bottom, y + height - 1)
            }

            val inkCount = Core.countNonZero(keptInk)
            if (inkCount < MIN_INK_RATIO * keptInk.total()) {
                return Result(null, "Signature appears empty. Please recapture.")
            }

            val marginX = max(2, ((right - left + 1) * CROP_MARGIN).roundToInt())
            val marginY = max(2, ((bottom - top + 1) * CROP_MARGIN).roundToInt())
            val x0 = max(0, left - marginX)
            val y0 = max(0, top - marginY)
            val x1 = min(workingGray.cols() - 1, right + marginX)
            val y1 = min(workingGray.rows() - 1, bottom + marginY)
            val cropRect = Rect(x0, y0, x1 - x0 + 1, y1 - y0 + 1)

            val maskKernel = Imgproc.getStructuringElement(
                Imgproc.MORPH_RECT,
                Size(3.0, 3.0),
            ).also(allocated::add)
            val expandedInk = mat()
            Imgproc.dilate(keptInk, expandedInk, maskKernel)
            val expandedCrop = expandedInk.submat(cropRect).also(allocated::add)
            val normalizedCrop = normalized.submat(cropRect).also(allocated::add)
            val darkPixels = mat()
            Core.compare(normalizedCrop, Scalar(threshold), darkPixels, Core.CMP_LT)
            val finalMask = mat()
            Core.bitwise_and(expandedCrop, darkPixels, finalMask)
            val whitenedCrop = mat()
            whitenedCrop.create(cropRect.height, cropRect.width, CvType.CV_8UC1)
            whitenedCrop.setTo(Scalar(255.0))
            normalizedCrop.copyTo(whitenedCrop, finalMask)

            val scale = INPUT_SIZE.toDouble() / max(whitenedCrop.cols(), whitenedCrop.rows())
            val resizedWidth = max(1, (whitenedCrop.cols() * scale).roundToInt())
            val resizedHeight = max(1, (whitenedCrop.rows() * scale).roundToInt())
            val resized = mat()
            Imgproc.resize(
                whitenedCrop,
                resized,
                Size(resizedWidth.toDouble(), resizedHeight.toDouble()),
                0.0,
                0.0,
                Imgproc.INTER_AREA,
            )
            val canvas = mat()
            canvas.create(INPUT_SIZE, INPUT_SIZE, CvType.CV_8UC1)
            canvas.setTo(Scalar(255.0))
            val xOffset = (INPUT_SIZE - resizedWidth) / 2
            val yOffset = (INPUT_SIZE - resizedHeight) / 2
            val canvasRegion = canvas.submat(
                Rect(xOffset, yOffset, resizedWidth, resizedHeight),
            ).also(allocated::add)
            resized.copyTo(canvasRegion)

            val pixels = ByteArray(INPUT_SIZE * INPUT_SIZE)
            canvas.get(0, 0, pixels)
            val tensor = FloatArray(pixels.size) { index ->
                ((pixels[index].toInt() and 0xFF) / 127.5f) - 1.0f
            }
            return Result(tensor, null)
        } catch (error: Exception) {
            return Result(
                null,
                error.message ?: "Image preprocessing failed. Please recapture.",
            )
        } finally {
            allocated.asReversed().forEach { it.release() }
        }
    }
}

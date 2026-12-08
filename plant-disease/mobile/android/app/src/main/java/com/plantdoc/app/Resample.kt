package com.plantdoc.app

import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min

/**
 * Pillow BILINEAR resize (Resample.c), so the phone sees exactly what the Python app sees:
 * separable horizontal + vertical pass, triangle filter widened when downscaling,
 * 22-bit fixed-point weights, each pass rounded to 8 bits.
 */
private const val PREC = 22

private class Coeffs(val xmin: Int, val k: IntArray)

private fun coeffs(inSize: Int, outSize: Int): Array<Coeffs> {
    val scale = inSize.toDouble() / outSize
    val fscale = max(scale, 1.0)
    val support = fscale
    return Array(outSize) { xx ->
        val center = (xx + 0.5) * scale
        val xmin = max((center - support + 0.5).toInt(), 0)
        val xmax = min((center + support + 0.5).toInt(), inSize) - xmin
        val w = DoubleArray(xmax) { x ->
            val d = abs((x + xmin - center + 0.5) / fscale)
            if (d < 1.0) 1.0 - d else 0.0
        }
        val ww = w.sum()
        Coeffs(xmin, IntArray(xmax) { ((if (ww != 0.0) w[it] / ww else 0.0) * (1 shl PREC) + 0.5).toInt() })
    }
}

private fun clip8(ss: Long): Int = min(255L, max(0L, ss shr PREC)).toInt()

/** argb: side*side ARGB pixels -> RGB float array of size*size*3, values 0..255. */
fun resampleBilinear(argb: IntArray, side: Int, size: Int): FloatArray {
    val cf = coeffs(side, size)
    val half = 1L shl (PREC - 1)
    val tmp = IntArray(side * size * 3)
    for (y in 0 until side) {
        val row = y * side
        for (xx in 0 until size) {
            val c = cf[xx]
            var r = half; var g = half; var b = half
            for (x in c.k.indices) {
                val p = argb[row + x + c.xmin]
                val k = c.k[x].toLong()
                r += ((p shr 16) and 0xFF) * k
                g += ((p shr 8) and 0xFF) * k
                b += (p and 0xFF) * k
            }
            val o = (y * size + xx) * 3
            tmp[o] = clip8(r); tmp[o + 1] = clip8(g); tmp[o + 2] = clip8(b)
        }
    }
    val out = FloatArray(size * size * 3)
    for (yy in 0 until size) {
        val c = cf[yy]
        for (xx in 0 until size) {
            var r = half; var g = half; var b = half
            for (y in c.k.indices) {
                val i = ((y + c.xmin) * size + xx) * 3
                val k = c.k[y].toLong()
                r += tmp[i] * k; g += tmp[i + 1] * k; b += tmp[i + 2] * k
            }
            val o = (yy * size + xx) * 3
            out[o] = clip8(r).toFloat(); out[o + 1] = clip8(g).toFloat(); out[o + 2] = clip8(b).toFloat()
        }
    }
    return out
}

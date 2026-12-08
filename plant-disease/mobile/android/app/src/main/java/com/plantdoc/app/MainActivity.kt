package com.plantdoc.app

import android.app.Activity
import android.content.ActivityNotFoundException
import android.content.Context
import android.content.Intent
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Color
import android.graphics.Matrix
import android.graphics.Typeface
import android.graphics.drawable.GradientDrawable
import android.net.Uri
import android.os.Bundle
import android.os.Handler
import android.os.Looper
import android.os.SystemClock
import android.provider.MediaStore
import android.util.TypedValue
import android.view.Gravity
import android.view.View
import android.view.ViewGroup
import android.widget.FrameLayout
import android.widget.ImageView
import android.widget.LinearLayout
import android.widget.ProgressBar
import android.widget.ScrollView
import android.widget.TextView
import android.widget.Toast
import androidx.core.content.FileProvider
import androidx.exifinterface.media.ExifInterface
import org.json.JSONObject
import org.tensorflow.lite.Interpreter
import java.io.File
import java.io.FileInputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.channels.FileChannel
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors

/** "Apple___Apple_scab" -> "Apple - Apple scab" */
fun formatLabel(raw: String): String =
    raw.replace("___", " - ").replace("_", " ").trim()

private object Palette {
    val bg = Color.rgb(0xF2, 0xF5, 0xF0)
    val card = Color.WHITE
    val ink = Color.rgb(0x1C, 0x26, 0x1E)
    val muted = Color.rgb(0x6B, 0x76, 0x6D)
    val greenDark = Color.rgb(0x14, 0x52, 0x2A)
    val green = Color.rgb(0x2E, 0x7D, 0x32)
    val greenLight = Color.rgb(0x5F, 0xB3, 0x5F)
    val greenTint = Color.rgb(0xE3, 0xF2, 0xE1)
    val red = Color.rgb(0xC6, 0x28, 0x28)
    val redTint = Color.rgb(0xFD, 0xE7, 0xE7)
    val amber = Color.rgb(0x8A, 0x5A, 0x00)
    val amberTint = Color.rgb(0xFF, 0xF4, 0xD6)
    val track = Color.rgb(0xE8, 0xEC, 0xE7)
    val grayBar = Color.rgb(0xB8, 0xC2, 0xBA)
}

/** ImageView that is always as tall as it is wide. */
private class SquareImageView(ctx: Context) : ImageView(ctx) {
    override fun onMeasure(widthMeasureSpec: Int, heightMeasureSpec: Int) {
        super.onMeasure(widthMeasureSpec, widthMeasureSpec)
    }
}

class MainActivity : Activity() {

    private val requestPick = 1
    private val requestCamera = 2
    private val worker: ExecutorService = Executors.newSingleThreadExecutor()
    private val mainHandler = Handler(Looper.getMainLooper())
    private var cameraUri: Uri? = null

    private lateinit var emptyCard: View
    private lateinit var busyCard: View
    private lateinit var resultBox: LinearLayout
    private lateinit var scroll: ScrollView

    // Only touched from the worker thread.
    private var interpreter: Interpreter? = null
    private var labels: List<String> = emptyList()
    private var info: JSONObject? = null

    private class Pred(val label: String, val name: String, val p: Float)
    private class Result(
        val photo: Bitmap, val seen: Bitmap, val top: List<Pred>, val healthy: Boolean,
        val warn: Boolean, val about: String?, val care: String?, val ms: Long,
    )

    // ---------------------------------------------------------------- UI

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        cameraUri = savedInstanceState?.getParcelable("cameraUri")
        window.statusBarColor = Palette.greenDark

        val root = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setBackgroundColor(Palette.bg)
        }
        root.addView(header())

        val body = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(dp(16), dp(16), dp(16), dp(28))
        }
        emptyCard = emptyState()
        busyCard = card().apply {
            gravity = Gravity.CENTER_HORIZONTAL
            addView(ProgressBar(context).apply { isIndeterminate = true })
            addView(text("Elemzés…", 15f, Palette.muted).apply { gravity = Gravity.CENTER; setPadding(0, dp(8), 0, 0) })
            visibility = View.GONE
        }
        resultBox = LinearLayout(this).apply { orientation = LinearLayout.VERTICAL; visibility = View.GONE }
        body.addView(emptyCard)
        body.addView(busyCard)
        body.addView(resultBox)
        body.addView(text("Tájékoztató jellegű eredmény, nem helyettesíti a növényvédelmi szakembert.", 12f, Palette.muted).apply {
            gravity = Gravity.CENTER
            setPadding(dp(12), dp(16), dp(12), 0)
        })
        root.addView(body)

        scroll = ScrollView(this).apply {
            setBackgroundColor(Palette.bg)
            isFillViewport = true
            addView(root)
        }
        setContentView(scroll)
    }

    override fun onSaveInstanceState(outState: Bundle) {
        super.onSaveInstanceState(outState)
        outState.putParcelable("cameraUri", cameraUri)
    }

    private fun header(): View = LinearLayout(this).apply {
        orientation = LinearLayout.VERTICAL
        background = GradientDrawable(
            GradientDrawable.Orientation.TL_BR, intArrayOf(Palette.greenDark, Palette.green, Palette.greenLight)
        ).apply { cornerRadii = floatArrayOf(0f, 0f, 0f, 0f, dpf(28), dpf(28), dpf(28), dpf(28)) }
        setPadding(dp(20), dp(28), dp(20), dp(24))

        addView(text("🌿  PlantDoc", 30f, Color.WHITE, bold = true))
        addView(text("Növénybetegség-felismerő mesterséges intelligencia", 15f, Color.argb(225, 255, 255, 255)).apply {
            setPadding(0, dp(4), 0, 0)
        })
        addView(LinearLayout(context).apply {
            orientation = LinearLayout.HORIZONTAL
            setPadding(0, dp(14), 0, 0)
            addView(pill("38 osztály"))
            addView(pill("14 növény"))
            addView(pill("offline"))
        })
        addView(LinearLayout(context).apply {
            orientation = LinearLayout.HORIZONTAL
            setPadding(0, dp(20), 0, 0)
            addView(actionButton("📷  Fotó", filled = true) { takePhoto() },
                LinearLayout.LayoutParams(0, dp(56), 1f).apply { marginEnd = dp(6) })
            addView(actionButton("🖼  Galéria", filled = false) { pickImage() },
                LinearLayout.LayoutParams(0, dp(56), 1f).apply { marginStart = dp(6) })
        })
    }

    private fun emptyState(): View = card().apply {
        gravity = Gravity.CENTER_HORIZONTAL
        setPadding(dp(24), dp(28), dp(24), dp(28))
        addView(text("🍃", 52f, Palette.ink).apply { gravity = Gravity.CENTER })
        addView(text("Vizsgáljunk meg egy levelet!", 20f, Palette.ink, bold = true).apply {
            gravity = Gravity.CENTER; setPadding(0, dp(8), 0, dp(6))
        })
        addView(text("Fényképezz le egy levelet, vagy válassz egy képet a galériából. " +
            "A felismerés a telefonon fut, internet nélkül, a másodperc töredéke alatt.", 15f, Palette.muted).apply {
            gravity = Gravity.CENTER
        })
        addView(LinearLayout(context).apply {
            orientation = LinearLayout.VERTICAL
            background = rounded(Palette.greenTint, 14)
            setPadding(dp(14), dp(12), dp(14), dp(12))
            addView(text("Tipp a jó képhez", 13f, Palette.green, bold = true))
            addView(text("• egyetlen levél, közelről\n• egyenletes, nappali fény\n• lehetőleg sima háttér", 14f, Palette.ink).apply {
                setPadding(0, dp(4), 0, 0); setLineSpacing(0f, 1.15f)
            })
        }, LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT).apply {
            topMargin = dp(18)
        })
    }

    private fun showResult(r: Result) {
        busyCard.visibility = View.GONE
        resultBox.removeAllViews()
        val best = r.top[0]
        val accent = if (r.healthy) Palette.green else Palette.red

        // photo card with the "what the model sees" inset
        resultBox.addView(card(padding = 0).apply {
            addView(FrameLayout(context).apply {
                addView(SquareImageView(context).apply {
                    scaleType = ImageView.ScaleType.CENTER_CROP
                    setImageBitmap(r.photo)
                    background = rounded(Palette.track, 22)
                    clipToOutline = true
                })
                addView(LinearLayout(context).apply {
                    orientation = LinearLayout.VERTICAL
                    gravity = Gravity.CENTER_HORIZONTAL
                    background = rounded(Color.argb(200, 0, 0, 0), 12)
                    setPadding(dp(6), dp(6), dp(6), dp(4))
                    addView(ImageView(context).apply {
                        setImageBitmap(r.seen)
                        scaleType = ImageView.ScaleType.FIT_XY
                        background = rounded(Color.BLACK, 8)
                        clipToOutline = true
                    }, LinearLayout.LayoutParams(dp(72), dp(72)))
                    addView(text("modell nézete", 10f, Color.WHITE).apply { setPadding(0, dp(3), 0, 0) })
                }, FrameLayout.LayoutParams(ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.WRAP_CONTENT,
                    Gravity.BOTTOM or Gravity.END).apply { setMargins(0, 0, dp(10), dp(10)) })
            })
        })

        // verdict card
        resultBox.addView(card().apply {
            addView(LinearLayout(context).apply {
                orientation = LinearLayout.HORIZONTAL
                gravity = Gravity.CENTER_VERTICAL
                addView(text(if (r.healthy) "✓  EGÉSZSÉGES" else "⚠  BETEGSÉG GYANÚJA", 12f, accent, bold = true).apply {
                    background = rounded(if (r.healthy) Palette.greenTint else Palette.redTint, 50)
                    setPadding(dp(12), dp(6), dp(12), dp(6))
                    letterSpacing = 0.06f
                })
                addView(View(context), LinearLayout.LayoutParams(0, 1, 1f))
                addView(text("⚡ ${r.ms} ms", 12f, Palette.muted))
            })
            addView(LinearLayout(context).apply {
                orientation = LinearLayout.HORIZONTAL
                gravity = Gravity.BOTTOM
                setPadding(0, dp(12), 0, 0)
                addView(text(best.name, 22f, Palette.ink, bold = true), LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f))
                addView(LinearLayout(context).apply {
                    orientation = LinearLayout.VERTICAL
                    gravity = Gravity.END
                    setPadding(dp(12), 0, 0, 0)
                    addView(text("${pct(best.p)}%", 30f, accent, bold = true))
                    addView(text("bizonyosság", 11f, Palette.muted))
                })
            })
            addView(bar(best.p, accent, dp(8)), LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, dp(8)).apply { topMargin = dp(12) })
        })

        if (r.warn) {
            resultBox.addView(LinearLayout(this).apply {
                orientation = LinearLayout.HORIZONTAL
                background = rounded(Palette.amberTint, 20)
                setPadding(dp(16), dp(14), dp(16), dp(14))
                addView(text("⚠️", 22f, Palette.amber).apply { setPadding(0, 0, dp(12), 0) })
                addView(LinearLayout(context).apply {
                    orientation = LinearLayout.VERTICAL
                    addView(text("Bizonytalan eredmény", 16f, Palette.amber, bold = true))
                    addView(text("A modell nem biztos a döntésben. Próbálj tisztább, közelebbi, jól megvilágított képet egyetlen levélről.", 14f, Palette.amber).apply {
                        setPadding(0, dp(2), 0, 0)
                    })
                })
            }, cardParams())
        }

        // top-3 card
        resultBox.addView(card().apply {
            addView(sectionTitle("📊", "Legvalószínűbb diagnózisok"))
            r.top.forEachIndexed { i, pred ->
                addView(LinearLayout(context).apply {
                    orientation = LinearLayout.HORIZONTAL
                    setPadding(0, dp(if (i == 0) 10 else 14), 0, dp(6))
                    addView(text(pred.name, 15f, Palette.ink, bold = i == 0), LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f))
                    addView(text("${pct1(pred.p)}%", 15f, if (i == 0) accent else Palette.muted, bold = i == 0))
                })
                addView(bar(pred.p, if (i == 0) accent else Palette.grayBar, dp(6)),
                    LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, dp(6)))
            }
        })

        if (r.about != null) {
            resultBox.addView(card().apply {
                addView(sectionTitle("🔬", if (r.healthy) "A növényről" else "A betegségről"))
                addView(text(r.about, 15f, Palette.ink).apply { setPadding(0, dp(8), 0, 0); setLineSpacing(0f, 1.2f) })
            })
        }
        if (r.care != null) {
            resultBox.addView(card().apply {
                addView(sectionTitle("🩺", "Teendők"))
                addView(text(r.care, 15f, Palette.ink).apply { setPadding(0, dp(8), 0, 0); setLineSpacing(0f, 1.2f) })
            })
        }

        resultBox.visibility = View.VISIBLE
        resultBox.alpha = 0f
        resultBox.translationY = dpf(16)
        resultBox.animate().alpha(1f).translationY(0f).setDuration(280).start()
        scroll.post { scroll.smoothScrollTo(0, 0) }
    }

    // ---------------------------------------------------------------- small view helpers

    private fun text(s: String, sp: Float, color: Int, bold: Boolean = false) = TextView(this).apply {
        text = s
        setTextSize(TypedValue.COMPLEX_UNIT_SP, sp)
        setTextColor(color)
        if (bold) typeface = Typeface.create("sans-serif-medium", Typeface.BOLD)
    }

    private fun rounded(color: Int, radiusDp: Int, stroke: Int? = null) = GradientDrawable().apply {
        setColor(color)
        cornerRadius = dpf(radiusDp)
        if (stroke != null) setStroke(dp(2), stroke)
    }

    private fun cardParams() = LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT).apply {
        bottomMargin = dp(14)
    }

    private fun card(padding: Int = 18) = LinearLayout(this).apply {
        orientation = LinearLayout.VERTICAL
        background = rounded(Palette.card, 22)
        elevation = dpf(2)
        setPadding(dp(padding), dp(padding), dp(padding), dp(padding))
        layoutParams = cardParams()
    }

    private fun sectionTitle(icon: String, title: String) = text("$icon  $title", 16f, Palette.ink, bold = true)

    private fun pill(s: String) = text(s, 12f, Color.WHITE, bold = true).apply {
        background = rounded(Color.argb(55, 255, 255, 255), 50)
        setPadding(dp(10), dp(4), dp(10), dp(4))
        layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.WRAP_CONTENT).apply { marginEnd = dp(8) }
    }

    private fun actionButton(label: String, filled: Boolean, onClick: () -> Unit) = TextView(this).apply {
        text = label
        gravity = Gravity.CENTER
        setTextSize(TypedValue.COMPLEX_UNIT_SP, 17f)
        typeface = Typeface.create("sans-serif-medium", Typeface.BOLD)
        if (filled) {
            setTextColor(Palette.greenDark)
            background = rounded(Color.WHITE, 18)
            elevation = dpf(3)
        } else {
            setTextColor(Color.WHITE)
            background = rounded(Color.argb(40, 255, 255, 255), 18, stroke = Color.argb(170, 255, 255, 255))
        }
        isClickable = true
        isFocusable = true
        setOnClickListener {
            animate().scaleX(0.96f).scaleY(0.96f).setDuration(70).withEndAction {
                animate().scaleX(1f).scaleY(1f).setDuration(90).start()
            }.start()
            onClick()
        }
    }

    /** Rounded progress bar: a track with a filled part proportional to p. */
    private fun bar(p: Float, color: Int, height: Int) = LinearLayout(this).apply {
        orientation = LinearLayout.HORIZONTAL
        background = rounded(Palette.track, 50)
        val fill = p.coerceIn(0.015f, 1f)
        addView(View(context).apply { background = rounded(color, 50) },
            LinearLayout.LayoutParams(0, height, fill))
        addView(View(context), LinearLayout.LayoutParams(0, height, 1f - fill))
    }

    private fun pct(p: Float) = "%.0f".format(p * 100)
    private fun pct1(p: Float) = "%.1f".format(p * 100)
    private fun dp(v: Int): Int = (v * resources.displayMetrics.density).toInt()
    private fun dpf(v: Int): Float = v * resources.displayMetrics.density

    // ---------------------------------------------------------------- input

    private fun pickImage() {
        startActivityForResult(Intent(Intent.ACTION_GET_CONTENT).setType("image/*"), requestPick)
    }

    private fun takePhoto() {
        val dir = File(cacheDir, "camera").apply { mkdirs() }
        val uri = FileProvider.getUriForFile(this, "$packageName.files", File(dir, "photo.jpg"))
        cameraUri = uri
        val intent = Intent(MediaStore.ACTION_IMAGE_CAPTURE)
            .putExtra(MediaStore.EXTRA_OUTPUT, uri)
            .addFlags(Intent.FLAG_GRANT_WRITE_URI_PERMISSION or Intent.FLAG_GRANT_READ_URI_PERMISSION)
        try {
            startActivityForResult(intent, requestCamera)
        } catch (e: ActivityNotFoundException) {
            Toast.makeText(this, "Nincs kamera alkalmazás", Toast.LENGTH_SHORT).show()
        }
    }

    @Deprecated("Activity result API kept on purpose: no extra AndroidX dependency")
    override fun onActivityResult(requestCode: Int, resultCode: Int, data: Intent?) {
        super.onActivityResult(requestCode, resultCode, data)
        if (resultCode != RESULT_OK) return
        val uri = when (requestCode) {
            requestPick -> data?.data
            requestCamera -> cameraUri
            else -> null
        } ?: return

        emptyCard.visibility = View.GONE
        resultBox.visibility = View.GONE
        busyCard.visibility = View.VISIBLE
        worker.execute {
            try {
                val r = classify(decodeOriented(uri))
                mainHandler.post { showResult(r) }
            } catch (e: Exception) {
                mainHandler.post {
                    busyCard.visibility = View.GONE
                    emptyCard.visibility = View.VISIBLE
                    Toast.makeText(this, "Hiba: ${e.message}", Toast.LENGTH_LONG).show()
                }
            }
        }
    }

    override fun onDestroy() {
        worker.shutdown()
        interpreter?.close()
        super.onDestroy()
    }

    // ---------------------------------------------------------------- inference (worker thread)

    private fun hu(label: String): JSONObject? = info?.optJSONObject(label)?.optJSONObject("hu")

    private fun classify(oriented: Bitmap): Result {
        val interp = interpreter ?: loadModel().also { interpreter = it }
        if (labels.isEmpty()) labels = loadLabels()
        if (info == null) info = JSONObject(assets.open("disease_info.json").bufferedReader().use { it.readText() })
        val size = interp.getInputTensor(0).shape()[1]

        // centre square crop, then Pillow-compatible bilinear resize (same as the Python and desktop apps)
        val side = minOf(oriented.width, oriented.height)
        val x0 = (oriented.width - side) / 2
        val y0 = (oriented.height - side) / 2
        val px = IntArray(side * side)
        oriented.getPixels(px, 0, side, x0, y0, side, side)
        val rgb = resampleBilinear(px, side, size)

        // float32 RGB, 0..255, NO division by 255 (normalisation lives inside the model)
        val input = ByteBuffer.allocateDirect(4 * rgb.size).order(ByteOrder.nativeOrder())
        for (v in rgb) input.putFloat(v)
        input.rewind()

        val output = Array(1) { FloatArray(labels.size) }
        val t0 = SystemClock.elapsedRealtime()
        interp.run(input, output)
        val ms = SystemClock.elapsedRealtime() - t0
        val probs = output[0]
        val order = probs.indices.sortedByDescending { probs[it] }

        val top = order.take(3).map { idx ->
            Pred(labels[idx], hu(labels[idx])?.optString("name")?.takeIf { it.isNotBlank() } ?: formatLabel(labels[idx]), probs[idx])
        }
        val best = top[0].label
        val e = hu(best)

        val seen = Bitmap.createBitmap(size, size, Bitmap.Config.ARGB_8888)
        seen.setPixels(IntArray(size * size) { i ->
            Color.rgb(rgb[i * 3].toInt(), rgb[i * 3 + 1].toInt(), rgb[i * 3 + 2].toInt())
        }, 0, size, 0, 0, size, size)

        // display copy of the cropped photo, capped at 1080 px
        val shownSide = minOf(side, 1080)
        val photo = Bitmap.createScaledBitmap(Bitmap.createBitmap(oriented, x0, y0, side, side), shownSide, shownSide, true)

        return Result(
            photo = photo,
            seen = seen,
            top = top,
            healthy = best.endsWith("healthy"),
            warn = probs[order[0]] < 0.60f || (probs[order[0]] - probs[order[1]]) < 0.15f,
            about = e?.optString("info")?.takeIf { it.isNotBlank() },
            care = e?.optString("care")?.takeIf { it.isNotBlank() },
            ms = ms,
        )
    }

    /** Decodes the picked image (downsampled only for very large photos) and applies EXIF rotation. */
    private fun decodeOriented(uri: Uri): Bitmap {
        val bounds = BitmapFactory.Options().apply { inJustDecodeBounds = true }
        contentResolver.openInputStream(uri)!!.use { BitmapFactory.decodeStream(it, null, bounds) }
        val opts = BitmapFactory.Options().apply {
            inSampleSize = maxOf(1, Integer.highestOneBit(minOf(bounds.outWidth, bounds.outHeight) / 1024))
            inPreferredConfig = Bitmap.Config.ARGB_8888
        }
        val bmp = contentResolver.openInputStream(uri)!!.use { BitmapFactory.decodeStream(it, null, opts) }
            ?: throw IllegalArgumentException("Nem sikerült beolvasni a képet")

        val orientation = contentResolver.openInputStream(uri)!!.use {
            ExifInterface(it).getAttributeInt(ExifInterface.TAG_ORIENTATION, ExifInterface.ORIENTATION_NORMAL)
        }
        val m = Matrix()
        when (orientation) {
            ExifInterface.ORIENTATION_ROTATE_90 -> m.postRotate(90f)
            ExifInterface.ORIENTATION_ROTATE_180 -> m.postRotate(180f)
            ExifInterface.ORIENTATION_ROTATE_270 -> m.postRotate(270f)
            ExifInterface.ORIENTATION_FLIP_HORIZONTAL -> m.postScale(-1f, 1f)
            ExifInterface.ORIENTATION_FLIP_VERTICAL -> m.postScale(1f, -1f)
            ExifInterface.ORIENTATION_TRANSPOSE -> { m.postRotate(90f); m.postScale(-1f, 1f) }
            ExifInterface.ORIENTATION_TRANSVERSE -> { m.postRotate(270f); m.postScale(-1f, 1f) }
            else -> return bmp
        }
        return Bitmap.createBitmap(bmp, 0, 0, bmp.width, bmp.height, m, true)
    }

    /** Memory-maps the fp16 model from assets; no extra dependency needed. */
    private fun loadModel(): Interpreter {
        val buffer = assets.openFd("plant_disease_fp16.tflite").use { fd ->
            FileInputStream(fd.fileDescriptor).use { input ->
                input.channel.map(FileChannel.MapMode.READ_ONLY, fd.startOffset, fd.declaredLength)
            }
        }
        return Interpreter(buffer, Interpreter.Options().setNumThreads(4))
    }

    private fun loadLabels(): List<String> {
        val text = assets.open("labels.json").bufferedReader().use { it.readText() }
        val arr = JSONObject(text).getJSONArray("class_names")
        return List(arr.length()) { arr.getString(it) }
    }
}

package com.example.tosasmartbin

import android.graphics.Bitmap
import android.graphics.ImageDecoder
import android.net.Uri
import android.os.Build
import android.os.Bundle
import android.os.SystemClock
import android.provider.MediaStore
import android.widget.Toast
import androidx.activity.ComponentActivity
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.compose.setContent
import androidx.activity.result.PickVisualMediaRequest
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.draw.drawBehind
import androidx.compose.ui.geometry.CornerRadius
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.unit.Dp
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import org.tensorflow.lite.DataType
import org.tensorflow.lite.Interpreter
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.roundToInt

val CreamBg = Color(0xFFF4EFE6)
val InkBlack = Color(0xFF141414)
val CardPink = Color(0xFFF398B5)
val CardTeal = Color(0xFF5BA8A0)
val CardOrange = Color(0xFFF76E23)
val AccentYellow = Color(0xFFF5C443)
val AccentBlue = Color(0xFF8EB8E5)
val CardWhite = Color(0xFFFFFDF9)
val ReadyGreen = Color(0xFF2ECC71)

class MainActivity : ComponentActivity() {
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContent {
            MaterialTheme {
                TosaAppScreen()
            }
        }
    }
}

fun Modifier.neoBox(
    bgColor: Color,
    radius: Dp = 18.dp,
    shadowOffset: Dp = 5.dp
): Modifier = this
    .drawBehind {
        val offsetPx = shadowOffset.toPx()
        val radiusPx = radius.toPx()
        drawRoundRect(
            color = InkBlack,
            topLeft = Offset(offsetPx, offsetPx),
            size = size,
            cornerRadius = CornerRadius(radiusPx, radiusPx)
        )
    }
    .background(bgColor, RoundedCornerShape(radius))
    .border(3.dp, InkBlack, RoundedCornerShape(radius))
    .clip(RoundedCornerShape(radius))

private fun ensureSoftwareBitmap(src: Bitmap): Bitmap {
    return if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O && src.config == Bitmap.Config.HARDWARE) {
        src.copy(Bitmap.Config.ARGB_8888, false)
    } else {
        src
    }
}

@Composable
fun TosaAppScreen() {
    val context = LocalContext.current
    var bitmap by remember { mutableStateOf<Bitmap?>(null) }
    var organikProb by remember { mutableFloatStateOf(0f) }
    var anorganikProb by remember { mutableFloatStateOf(0f) }
    var inferenceMs by remember { mutableLongStateOf(0L) }
    var hasPrediction by remember { mutableStateOf(false) }
    var isModelReady by remember { mutableStateOf(false) }
    var modelStatus by remember { mutableStateOf("Memuat model...") }
    var modelErrorDetail by remember { mutableStateOf<String?>(null) }
    var inputDimText by remember { mutableStateOf("Input: 224×224 RGB") }

    // Muat model TFLite via ByteBuffer langsung (tahan kompresi APK)
    val interpreter = remember {
        try {
            val modelBytes = context.assets.open("tosa_model.tflite").use { it.readBytes() }
            val directBuffer = ByteBuffer.allocateDirect(modelBytes.size).apply {
                order(ByteOrder.nativeOrder())
                put(modelBytes)
                rewind()
            }
            val tflite = Interpreter(directBuffer)
            val shape = tflite.getInputTensor(0).shape()
            if (shape.size >= 3) {
                inputDimText = "Input: ${shape[1]}×${shape[2]} RGB"
            }
            isModelReady = true
            modelStatus = "Aktif: tosa_model.tflite"
            modelErrorDetail = null
            tflite
        } catch (t: Throwable) {
            isModelReady = false
            modelStatus = "Model Gagal Dimuat"
            modelErrorDetail = t.message ?: t.javaClass.simpleName
            null
        }
    }

    DisposableEffect(Unit) {
        onDispose { interpreter?.close() }
    }

    fun classifyBitmap(rawBmp: Bitmap) {
        try {
            val t0 = SystemClock.elapsedRealtime()
            val safeBmp = ensureSoftwareBitmap(rawBmp)

            if (interpreter != null) {
                val inputTensor = interpreter.getInputTensor(0)
                val inputShape = inputTensor.shape() // [1, H, W, 3]
                val imgH = inputShape[1]
                val imgW = inputShape[2]
                val isFloatInput = inputTensor.dataType() == DataType.FLOAT32

                val resized = Bitmap.createScaledBitmap(safeBmp, imgW, imgH, true)
                val bytesPerChannel = if (isFloatInput) 4 else 1
                val byteBuffer = ByteBuffer.allocateDirect(bytesPerChannel * imgH * imgW * 3).apply {
                    order(ByteOrder.nativeOrder())
                }

                val pixels = IntArray(imgW * imgH)
                resized.getPixels(pixels, 0, imgW, 0, 0, imgW, imgH)
                for (pixel in pixels) {
                    val r = (pixel shr 16) and 0xFF
                    val g = (pixel shr 8) and 0xFF
                    val b = pixel and 0xFF
                    if (isFloatInput) {
                        byteBuffer.putFloat(r / 255.0f)
                        byteBuffer.putFloat(g / 255.0f)
                        byteBuffer.putFloat(b / 255.0f)
                    } else {
                        byteBuffer.put(r.toByte())
                        byteBuffer.put(g.toByte())
                        byteBuffer.put(b.toByte())
                    }
                }
                byteBuffer.rewind()

                // Urutan kelas model Colab TOSA: 0 = Organik, 1 = Anorganik
                val outputTensor = interpreter.getOutputTensor(0)
                val outputShape = outputTensor.shape()
                val isFloatOutput = outputTensor.dataType() == DataType.FLOAT32

                if (outputShape.last() == 1) {
                    val rawVal = if (isFloatOutput) {
                        val out = Array(1) { FloatArray(1) }
                        interpreter.run(byteBuffer, out)
                        out[0][0]
                    } else {
                        val out = Array(1) { ByteArray(1) }
                        interpreter.run(byteBuffer, out)
                        (out[0][0].toInt() and 0xFF) / 255.0f
                    }
                    anorganikProb = rawVal.coerceIn(0f, 1f)
                    organikProb = 1f - anorganikProb
                } else {
                    if (isFloatOutput) {
                        val out = Array(1) { FloatArray(2) }
                        interpreter.run(byteBuffer, out)
                        organikProb = out[0][0].coerceIn(0f, 1f)
                        anorganikProb = out[0][1].coerceIn(0f, 1f)
                    } else {
                        val out = Array(1) { ByteArray(2) }
                        interpreter.run(byteBuffer, out)
                        organikProb = ((out[0][0].toInt() and 0xFF) / 255.0f).coerceIn(0f, 1f)
                        anorganikProb = ((out[0][1].toInt() and 0xFF) / 255.0f).coerceIn(0f, 1f)
                    }
                }
            } else {
                // Simulasi berbasis warna piksel jika model gagal dimuat
                val small = Bitmap.createScaledBitmap(safeBmp, 64, 64, true)
                val px = IntArray(64 * 64)
                small.getPixels(px, 0, 64, 0, 0, 64, 64)
                var organicScore = 0
                var syntheticScore = 0
                for (c in px) {
                    val r = (c shr 16) and 0xFF
                    val g = (c shr 8) and 0xFF
                    val b = c and 0xFF
                    if (g > b && (g > 85 || r > 100)) organicScore++ else syntheticScore++
                }
                val ratio = organicScore.toFloat() / (organicScore + syntheticScore).coerceAtLeast(1)
                organikProb = ratio.coerceIn(0.08f, 0.94f)
                anorganikProb = 1f - organikProb
            }

            inferenceMs = SystemClock.elapsedRealtime() - t0
            hasPrediction = true
        } catch (e: Exception) {
            Toast.makeText(context, "Gagal memproses gambar: ${e.message}", Toast.LENGTH_LONG).show()
        }
    }

    val cameraLauncher = rememberLauncherForActivityResult(
        ActivityResultContracts.TakePicturePreview()
    ) { captured ->
        if (captured != null) {
            bitmap = captured
            classifyBitmap(captured)
        } else {
            Toast.makeText(context, "Pengambilan foto dibatalkan", Toast.LENGTH_SHORT).show()
        }
    }

    val photoPickerLauncher = rememberLauncherForActivityResult(
        ActivityResultContracts.PickVisualMedia()
    ) { uri: Uri? ->
        if (uri != null) {
            try {
                val loaded = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.P) {
                    ImageDecoder.decodeBitmap(ImageDecoder.createSource(context.contentResolver, uri)) { decoder, _, _ ->
                        decoder.isMutableRequired = true
                    }
                } else {
                    @Suppress("DEPRECATION")
                    MediaStore.Images.Media.getBitmap(context.contentResolver, uri)
                }
                bitmap = loaded
                classifyBitmap(loaded)
            } catch (e: Exception) {
                Toast.makeText(context, "Gagal membaca gambar: ${e.message}", Toast.LENGTH_LONG).show()
            }
        }
    }

    Column(
        modifier = Modifier
            .fillMaxSize()
            .background(CreamBg)
            .statusBarsPadding()
            .verticalScroll(rememberScrollState())
            .padding(18.dp),
        verticalArrangement = Arrangement.spacedBy(16.dp)
    ) {
        // Top Status Bar
        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.SpaceBetween,
            verticalAlignment = Alignment.CenterVertically
        ) {
            Text(
                text = "♻ TOSA AI",
                fontSize = 15.sp,
                fontWeight = FontWeight.Black,
                color = InkBlack
            )

            Row(
                modifier = Modifier
                    .neoBox(CardWhite, radius = 50.dp, shadowOffset = 3.dp)
                    .padding(horizontal = 12.dp, vertical = 6.dp),
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.spacedBy(6.dp)
            ) {
                Box(
                    modifier = Modifier
                        .size(10.dp)
                        .background(if (isModelReady) ReadyGreen else CardOrange, CircleShape)
                        .border(1.5.dp, InkBlack, CircleShape)
                )
                Text(
                    text = modelStatus,
                    fontSize = 11.sp,
                    fontWeight = FontWeight.Bold,
                    color = InkBlack
                )
            }
        }

        // Kotak Info Error jika file .tflite ditolak TFLite runtime
        if (modelErrorDetail != null) {
            Column(
                modifier = Modifier
                    .fillMaxWidth()
                    .neoBox(AccentYellow, radius = 12.dp, shadowOffset = 3.dp)
                    .padding(12.dp)
            ) {
                Text("Detail Error Model:", fontWeight = FontWeight.Black, fontSize = 12.sp, color = InkBlack)
                Text(modelErrorDetail!!, fontSize = 11.sp, color = InkBlack)
            }
        }

        // Hero Header
        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.SpaceBetween,
            verticalAlignment = Alignment.CenterVertically
        ) {
            Column(modifier = Modifier.weight(1f)) {
                Text(
                    text = "TOSA\nSMART BIN",
                    fontSize = 36.sp,
                    lineHeight = 35.sp,
                    fontWeight = FontWeight.Black,
                    color = InkBlack
                )
                Spacer(modifier = Modifier.height(6.dp))
                Text(
                    text = "Klasifikasi Sampah Organik & Anorganik Berbasis CNN",
                    fontSize = 13.sp,
                    fontWeight = FontWeight.SemiBold,
                    color = InkBlack
                )
            }

            Box(
                modifier = Modifier
                    .size(78.dp)
                    .neoBox(CardTeal, radius = 50.dp, shadowOffset = 3.dp),
                contentAlignment = Alignment.Center
            ) {
                Text(
                    text = "CNN\nTFLITE",
                    textAlign = TextAlign.Center,
                    fontSize = 11.sp,
                    lineHeight = 13.sp,
                    fontWeight = FontWeight.Black,
                    color = InkBlack
                )
            }
        }

        // Kartu 1: Scanner Sampah (Pink)
        Column(
            modifier = Modifier
                .fillMaxWidth()
                .neoBox(CardPink)
                .padding(16.dp),
            verticalArrangement = Arrangement.spacedBy(12.dp)
        ) {
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.SpaceBetween,
                verticalAlignment = Alignment.CenterVertically
            ) {
                Box(
                    modifier = Modifier
                        .neoBox(AccentBlue, radius = 8.dp, shadowOffset = 2.dp)
                        .padding(horizontal = 10.dp, vertical = 4.dp)
                ) {
                    Text("SCANNER SAMPAH", fontWeight = FontWeight.Black, fontSize = 12.sp, color = InkBlack)
                }

                Box(
                    modifier = Modifier
                        .neoBox(CardWhite, radius = 8.dp, shadowOffset = 2.dp)
                        .padding(horizontal = 10.dp, vertical = 4.dp)
                ) {
                    Text(inputDimText, fontWeight = FontWeight.Bold, fontSize = 11.sp, color = InkBlack)
                }
            }

            Box(
                modifier = Modifier
                    .fillMaxWidth()
                    .height(240.dp)
                    .background(CardWhite, RoundedCornerShape(14.dp))
                    .border(2.5.dp, InkBlack, RoundedCornerShape(14.dp))
                    .padding(10.dp),
                contentAlignment = Alignment.Center
            ) {
                if (bitmap != null) {
                    Image(
                        bitmap = bitmap!!.asImageBitmap(),
                        contentDescription = "Preview Sampah",
                        modifier = Modifier
                            .fillMaxSize()
                            .clip(RoundedCornerShape(10.dp)),
                        contentScale = ContentScale.Fit
                    )
                } else {
                    Column(horizontalAlignment = Alignment.CenterHorizontally) {
                        Text(
                            text = "BELUM ADA FOTO SAMPAH",
                            fontWeight = FontWeight.Black,
                            fontSize = 15.sp,
                            color = InkBlack
                        )
                        Spacer(modifier = Modifier.height(4.dp))
                        Text(
                            text = "Gunakan Kamera atau Galeri di bawah untuk mulai mendeteksi",
                            textAlign = TextAlign.Center,
                            fontSize = 12.5.sp,
                            color = InkBlack
                        )
                    }
                }
            }

            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.spacedBy(12.dp)
            ) {
                Button(
                    onClick = {
                        try {
                            cameraLauncher.launch(null)
                        } catch (e: Exception) {
                            Toast.makeText(context, "Kamera tidak tersedia: ${e.message}", Toast.LENGTH_LONG).show()
                        }
                    },
                    modifier = Modifier
                        .weight(1f)
                        .neoBox(AccentYellow, radius = 12.dp, shadowOffset = 3.dp),
                    colors = ButtonDefaults.buttonColors(containerColor = Color.Transparent),
                    contentPadding = PaddingValues(vertical = 12.dp)
                ) {
                    Text("📷 Kamera", fontWeight = FontWeight.Black, fontSize = 14.sp, color = InkBlack)
                }

                Button(
                    onClick = {
                        photoPickerLauncher.launch(
                            PickVisualMediaRequest(ActivityResultContracts.PickVisualMedia.ImageOnly)
                        )
                    },
                    modifier = Modifier
                        .weight(1f)
                        .neoBox(CardWhite, radius = 12.dp, shadowOffset = 3.dp),
                    colors = ButtonDefaults.buttonColors(containerColor = Color.Transparent),
                    contentPadding = PaddingValues(vertical = 12.dp)
                ) {
                    Text("🖼️ Galeri", fontWeight = FontWeight.Black, fontSize = 14.sp, color = InkBlack)
                }
            }
        }

        // Kartu 2: Hasil Klasifikasi (Teal)
        Column(
            modifier = Modifier
                .fillMaxWidth()
                .neoBox(CardTeal)
                .padding(16.dp),
            verticalArrangement = Arrangement.spacedBy(12.dp)
        ) {
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.SpaceBetween,
                verticalAlignment = Alignment.CenterVertically
            ) {
                Box(
                    modifier = Modifier
                        .neoBox(AccentYellow, radius = 8.dp, shadowOffset = 2.dp)
                        .padding(horizontal = 10.dp, vertical = 4.dp)
                ) {
                    Text("HASIL KLASIFIKASI", fontWeight = FontWeight.Black, fontSize = 12.sp, color = InkBlack)
                }

                Box(
                    modifier = Modifier
                        .neoBox(CardWhite, radius = 8.dp, shadowOffset = 2.dp)
                        .padding(horizontal = 10.dp, vertical = 4.dp)
                ) {
                    Text("$inferenceMs ms", fontWeight = FontWeight.Bold, fontSize = 12.sp, color = InkBlack)
                }
            }

            Column(
                modifier = Modifier
                    .fillMaxWidth()
                    .background(CardWhite, RoundedCornerShape(14.dp))
                    .border(2.5.dp, InkBlack, RoundedCornerShape(14.dp))
                    .padding(16.dp),
                verticalArrangement = Arrangement.spacedBy(10.dp)
            ) {
                val orgPct = (organikProb * 100).roundToInt()
                val anorgPct = if (hasPrediction) 100 - orgPct else 0
                val isOrganik = orgPct >= anorgPct

                Text(
                    text = "KATEGORI TERDETEKSI:",
                    fontSize = 11.sp,
                    fontWeight = FontWeight.Bold,
                    color = InkBlack
                )

                Text(
                    text = when {
                        !hasPrediction -> "MENUNGGU INPUT"
                        isOrganik -> "🌱 SAMPAH ORGANIK"
                        else -> "♻️ SAMPAH ANORGANIK"
                    },
                    fontSize = 23.sp,
                    fontWeight = FontWeight.Black,
                    color = if (!hasPrediction) InkBlack else if (isOrganik) Color(0xFF1E6F68) else Color(0xFFC84B0A)
                )

                Row(modifier = Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.SpaceBetween) {
                    Text("🌱 ORGANIK", fontWeight = FontWeight.Bold, fontSize = 13.sp, color = InkBlack)
                    Text("$orgPct%", fontWeight = FontWeight.Black, fontSize = 13.sp, color = InkBlack)
                }
                LinearProgressIndicator(
                    progress = { orgPct / 100f },
                    modifier = Modifier
                        .fillMaxWidth()
                        .height(16.dp)
                        .clip(RoundedCornerShape(50))
                        .border(2.dp, InkBlack, RoundedCornerShape(50)),
                    color = CardTeal,
                    trackColor = CreamBg
                )

                Row(modifier = Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.SpaceBetween) {
                    Text("♻️ ANORGANIK", fontWeight = FontWeight.Bold, fontSize = 13.sp, color = InkBlack)
                    Text("$anorgPct%", fontWeight = FontWeight.Black, fontSize = 13.sp, color = InkBlack)
                }
                LinearProgressIndicator(
                    progress = { anorgPct / 100f },
                    modifier = Modifier
                        .fillMaxWidth()
                        .height(16.dp)
                        .clip(RoundedCornerShape(50))
                        .border(2.dp, InkBlack, RoundedCornerShape(50)),
                    color = CardOrange,
                    trackColor = CreamBg
                )

                Text(
                    text = when {
                        !hasPrediction -> "Ambil foto sampah lewat kamera atau pilih gambar dari galeri untuk memulai pemilahan."
                        isOrganik -> "Rekomendasi Tong Hijau: Sampah mudah terurai secara alami. Cocok diolah menjadi pupuk kompos atau pakan maggot BSF."
                        else -> "Rekomendasi Tong Kuning/Biru: Pisahkan wadah plastik, logam, atau kaca dalam kondisi bersih agar bernilai daur ulang."
                    },
                    fontSize = 12.5.sp,
                    lineHeight = 17.sp,
                    color = InkBlack,
                    modifier = Modifier
                        .fillMaxWidth()
                        .background(CreamBg, RoundedCornerShape(10.dp))
                        .border(2.dp, InkBlack, RoundedCornerShape(10.dp))
                        .padding(12.dp)
                )
            }
        }
    }
}
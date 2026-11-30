# ♻️ TOSA Smart Bin — Android App

Aplikasi mobile Android berbasis **Kotlin & Jetpack Compose** dengan desain antarmuka **Neo-Brutalism** untuk mengklasifikasikan sampah **Organik** dan **Anorganik** secara *offline* menggunakan model *Convolutional Neural Network* (CNN) **TensorFlow Lite**.

[![Platform](https://img.shields.io/badge/Platform-Android%207.0%2B%20(API%2024)-3DDC84?style=for-the-badge&logo=android&logoColor=white)](https://developer.android.com)
[![Language](https://img.shields.io/badge/Kotlin-2.2-7F52FF?style=for-the-badge&logo=kotlin&logoColor=white)](https://kotlinlang.org)
[![UI](https://img.shields.io/badge/Jetpack%20Compose-Material%203-4285F4?style=for-the-badge&logo=jetpackcompose&logoColor=white)](https://developer.android.com/jetpack/compose)
[![ML](https://img.shields.io/badge/TensorFlow%20Lite-2.17.0-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white)](https://www.tensorflow.org/lite)

---

## 📲 Unduh & Instal Aplikasi (APK)

Anda dapat langsung mencoba aplikasi di perangkat Android tanpa perlu melakukan kompilasi ulang:

1. Buka halaman **[Releases v1.0](https://github.com/dayat-wndk/tosa-android/releases/latest)**.
2. Pada bagian **Assets**, unduh file **`app-debug.apk`**.
3. Buka file `.apk` tersebut di HP Android Anda, pilih **Setelan > Izinkan dari sumber ini** jika diminta, lalu tekan **Instal**.

---

## ✨ Fitur Utama

- **Deteksi Offline Real-Time:** Menjalankan inferensi model CNN (`tosa_model.tflite`) langsung di perangkat menggunakan `ByteBuffer` tanpa memerlukan koneksi internet.
- **Input Kamera & Galeri:** Mendukung pengambilan foto sampah langsung melalui kamera HP maupun pemilihan gambar dari galeri.
- **Indikator Akurasi & Latensi:** Menampilkan persentase probabilitas masing-masing kategori (Organik vs. Anorganik) beserta kecepatan pemrosesan model dalam satuan milidetik (`ms`).
- **Rekomendasi Pemilahan:** Memberikan panduan tempat sampah yang sesuai (Tong Hijau untuk kompos/organik, Tong Kuning/Biru untuk daur ulang/anorganik).
- **Antarmuka Neo-Brutalism:** Menggunakan palet warna kontras tinggi dengan garis tepi tegas dan bayangan solid yang selaras dengan versi web TOSA.

---

## 🧠 Spesifikasi Model & Arsitektur

| Komponen | Keterangan |
| :--- | :--- |
| **File Model** | `app/src/main/assets/tosa_model.tflite` |
| **Runtime Inference** | `org.tensorflow:tensorflow-lite:2.17.0` |
| **Dimensi Input** | `224 × 224` piksel RGB (Normalisasi `0.0 – 1.0`) |
| **Output Kelas** | Indeks `0`: **Sampah Organik** \| Indeks `1`: **Sampah Anorganik** |
| **Minimum SDK** | Android 7.0 Nougat (`minSdk = 24`) |
| **Target & Compile SDK** | Android 16 (`targetSdk = 36`, `compileSdk = 36`) |

---

## 📂 Struktur Proyek

```text
tosa-android/
├── app/
│   ├── src/
│   │   └── main/
│   │       ├── assets/
│   │       │   └── tosa_model.tflite         # Model CNN TensorFlow Lite
│   │       ├── java/com/example/tosasmartbin/
│   │       │   └── MainActivity.kt           # UI Jetpack Compose & logika inferensi TFLite
│   │       └── AndroidManifest.xml           # Konfigurasi izin & query kamera
│   └── build.gradle.kts                      # Konfigurasi dependensi TensorFlow Lite & Compose
├── gradle/
└── build.gradle.kts

# STM Penyihir — Gestur Tangan (MediaPipe) + Mantra Suara Streaming (`sherpa-onnx` + Gradio)

Aplikasi web interaktif berbasis **Gradio** yang menggabungkan **deteksi tangan & jari dengan MediaPipe Python** dan **Speech-to-Text streaming langsung** berbasis **Silero VAD + Whisper (`sherpa-onnx-whisper-tiny.en`)**. Sihir hanya akan dirapalkan jika **gestur tangan** dan **mantra suara** cocok.

## Daftar Sihir

| Sihir | Gestur Tangan (MediaPipe) | Mantra Suara (Bahasa Inggris) |
| :--- | :--- | :--- |
| 🔥 **Fireball** | 🔫 **Gestur Menembak** (Jempol + Telunjuk terbuka; Tengah, Manis, Kelingking ditekuk) | `fire`, `ball`, atau `fireball` |
| ⚡ **Thunderbolt** | 🤘 **Tangan Metal** (Telunjuk + Kelingking terbuka; Tengah & Manis ditekuk) | `thunder`, `bolt`, atau `thunderbolt` |
| 🌪️ **Wind Cutter** | 🖐️ **Semua Jari Terbuka** (Jempol, Telunjuk, Tengah, Manis, Kelingking terbuka) | `wind`, `cutter`, atau `wind cutter` |

## Instalasi Dependensi

```powershell
.\.venv\Scripts\pip.exe install -r requirements.txt
```

> **Catatan MediaPipe 0.10.30+ / 1.x:** Jika versi MediaPipe yang terpasang menggunakan Tasks API (`HandLandmarker`), aplikasi akan otomatis mengunduh file model `hand_landmarker.task` ke folder `models/` saat kamera pertama kali aktif.
>
> **Optimasi Kamera & Tracking:** Streaming webcam berjalan tanpa batas FPS buatan (`stream_every=0.001`), frame di-resize (*letterbox*) ke `224x224` sebelum diproses, MediaPipe (`RunningMode.VIDEO`) hanya melakukan deteksi **3x per detik** sementara frame di antaranya dilacak dengan *optical flow* (`calcOpticalFlowPyrLK`), disertai penghitung **FPS** dan laju deteksi langsung di layar.

## Cara Menjalankan

Masuk ke folder ini lalu jalankan:

```powershell
.\.venv\Scripts\python.exe app.py
```

Setelah server berjalan:
1. Buka `http://127.0.0.1:7860` di browser.
2. Aktifkan **Kamera Webcam** (izinkan akses kamera di browser) untuk memulai pelacakan tangan MediaPipe.
3. Klik tombol **Record** pada **Mikrofon Streaming** (izinkan akses mikrofon di browser).
4. Bentuk gestur tangan yang diinginkan (pastikan status gestur di bawah kamera sudah menunjukkan **Gestur Siap**), lalu ucapkan mantranya.
5. Kamu juga dapat menekan tombol **🔥 Tes Fireball**, **⚡ Tes Thunderbolt**, atau **🌪️ Tes Wind Cutter** untuk menguji animasi CSS/SVG secara manual.

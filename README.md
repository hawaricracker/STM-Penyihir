# Fireball Voice Trigger — Live Streaming (Gradio + sherpa-onnx)

Preview aplikasi web menggunakan **Gradio** dengan mekanisme **STT streaming langsung** berbasis **Silero VAD + Whisper (`sherpa-onnx-whisper-tiny.en`)**. Begitu kata **`fire`**, **`ball`**, atau **`fireball`** muncul di tengah aliran ucapan (*live stream*), animasi bola api CSS/SVG langsung diluncurkan tanpa harus menunggu kalimat selesai.

## Cara Menjalankan

Masuk ke folder ini lalu jalankan:

```powershell
.\.venv\Scripts\python.exe app.py
```

Setelah server berjalan:
1. Buka `http://127.0.0.1:7860` di browser.
2. Klik tombol **Record** pada komponen mikrofon (izinkan akses mikrofon di browser).
3. Ucapkan **`fire`**, **`ball`**, atau **`fireball`** (bisa berdiri sendiri atau di dalam kalimat).
4. Kamu juga dapat menekan **🔥 Tes Animasi Fireball** untuk menguji animasinya secara manual.

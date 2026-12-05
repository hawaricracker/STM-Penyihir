# STM Penyihir — Gestur Tangan (MediaPipe) + Mantra Suara Streaming

Aplikasi interaktif yang menggabungkan **deteksi 1 tangan dengan MediaPipe** (deteksi terjadwal setiap `10 frame`, dan **otomatis memicu deteksi ulang seketika (`RECOVER`) jika tracking kehilangan tangan**) serta **pengenalan mantra suara tahan aksen**. Tersedia dalam **dua versi**:
1. **Versi Python (Gradio + `sherpa-onnx` offline)** di `app.py` & `hand_gesture.py`.
2. **Versi Web Statis JavaScript** di folder `docs/` (`vercel.json` + MediaPipe Tasks Vision + Lucas-Kanade tracker + Web Speech API) yang siap di-deploy ke **Vercel** atau **GitHub Pages** tanpa server backend.

## Daftar Sihir

| Sihir | Gestur Tangan (1 Tangan) | Mantra Suara (Bahasa Inggris) |
| :--- | :--- | :--- |
| 🔥 **Fireball** | Gestur Menembak (Jempol + Telunjuk terbuka; Tengah, Manis, Kelingking ditekuk) | `fire`, `ball`, atau `fireball` |
| ⚡ **Thunderbolt** | Tangan Metal (Telunjuk + Kelingking terbuka; Tengah & Manis ditekuk) | `thunder`, `bolt`, atau `thunderbolt` |
| 🌪️ **Wind Cutter** | Semua Jari Terbuka (Jempol, Telunjuk, Tengah, Manis, Kelingking terbuka) | `wind`, `cutter`, atau `wind cutter` |

---

## A. Deploy Versi JavaScript ke Vercel atau GitHub Pages

Folder `docs/` berisi situs statis murni (`index.html`, `styles.css`, `app.js`, `hand_gesture.js`, `spells.js`) tanpa proses build.

### 1. Deploy ke Vercel
File `vercel.json` sudah mengarahkan output langsung ke `docs/`:
- Import repo ini di dashboard Vercel (Framework Preset: **Other**), atau jalankan `vercel` dari root repo.
- Kamera & mikrofon di browser otomatis bekerja karena Vercel menyediakan HTTPS.

### 2. Deploy ke GitHub Pages
1. Push folder `docs/` ke branch `main`.
2. Buka **Settings -> Pages** di repository GitHub.
3. Pada **Build and deployment**, pilih **Source: Deploy from a branch**, lalu pilih **Branch: `main`** dan **Folder: `/docs`**.
4. Simpan dan buka URL GitHub Pages yang muncul (disarankan memakai **Chrome** atau **Edge** untuk Web Speech API).

### Uji Lokal Versi JS
```powershell
python -m http.server 8000 -d docs
```
Lalu buka `http://localhost:8000` di Chrome/Edge.

---

## B. Menjalankan Versi Python (Gradio + `sherpa-onnx` Offline)

### Mode STT Mantra (Versi Python)
- **🌙 Moonshine v2 (Default — Cepat & Tahan Aksen)**: memakai **Silero VAD + Moonshine v2 Tiny EN** (`~90–130 ms` untuk 1–2 detik audio) + pencocokan fonetik/fuzzy berbasis gestur.
- **🎙️ Whisper tiny.en (Akurat & Tahan Aksen)**: opsi **Silero VAD + Whisper `tiny.en`** (`2.2 detik` live window).
- **⚡ KeywordSpotter (Ultra-Ringan)**: KWS streaming `sherpa-onnx` dengan varian fonetik di `spell_keywords.txt`.

### Instalasi & Menjalankan
```powershell
.\.venv\Scripts\pip.exe install -r requirements.txt
.\.venv\Scripts\python.exe app.py
```
Buka `http://127.0.0.1:7860` di browser.

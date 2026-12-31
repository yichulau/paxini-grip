# AUTHORITATIVE — Protokol Uji Coba Singkat Sebelum Shift

> STATUS: AUTHORITATIVE. This is the only pilot protocol to forward.
> The older file PILOT_PROTOCOL_DRAFT_ID_EN.md is deprecated and must not be used.
> Workers do not run the checker. They follow the steps below in normal Paxini Grip Worker Mode. The supervisor runs the checker afterwards.

## Versi Bahasa Indonesia

### Uji coba singkat sebelum shift: 10–15 cubitan diterima, per laptop

Lakukan uji coba ini di setiap laptop sebelum shift penuh, setelah mengganti sarung tangan, atau setelah memasang ulang kabel USB. Jangan mulai shift penuh sebelum supervisor menyatakan LOLOS.

**Persiapan**
- Colokkan sarung tangan dengan kabel data USB-C resmi, bukan kabel pengisi daya HP.
- Pakai sarung tangan dengan pas. Jangan terlalu kencang.
- Buka Paxini Grip dan pindai batch pilot dari supervisor, misalnya PILOT.

| Langkah | Yang dilakukan | Jika ada peringatan |
| :---: | :--- | :--- |
| 1. Baseline tangan terbuka | Buka tangan di udara, jari lurus dan rileks, jangan menyentuh roti, meja, atau jari lain. Tahan sampai layar hijau **Kalibrasi berhasil**. Tahan lagi 2 detik. | **Berhenti segera** dan panggil supervisor. Jangan kalibrasi ulang. |
| 2. Keempat sensor bernama | Pastikan keempat sensor bernama tampil dan berfungsi: Index-Tip, Middle-Tip, Ring-Tip, Little-Tip, atau Thumb-Tip, Index-Tip, Middle-Tip, Ring-Tip. | Jika hanya 3 sensor, ada sensor hilang, atau satu sensor tidak berfungsi: **berhenti segera** dan panggil supervisor. |
| 3. Sentuh satu per satu | Sentuh ringan lalu lepas penuh setiap ujung jari, satu per satu. Maksimal 3 sentuhan per spesimen atau kantong. Ganti kantong sebelum sentuhan keempat. | Aplikasi dapat mengatakan *Hanya satu ujung jari yang menyentuh*. Itu normal untuk sentuhan satu jari; lihat batang sensor di layar. Jika satu jari tidak merespons atau tetap nol: **berhenti segera** dan panggil supervisor. |
| 4. Cubitan roti normal | Cubit roti dalam kantong dengan tekanan normal, tahan sekitar 1,5 detik, sampai instruksi **Lepaskan roti**. Maksimal 3 cubitan diterima per spesimen. | Jika muncul peringatan apa pun, termasuk terlalu ringan, terlalu keras, atau tangan bergerak: **berhenti segera** dan panggil supervisor. Jangan kalibrasi ulang. |
| 5. Pelepasan penuh | Lepaskan roti sepenuhnya. Buka tangan di udara sekitar 2 detik sebelum cubitan berikutnya. | Jika muncul peringatan pelepasan tidak penuh: **berhenti segera** dan panggil supervisor. Jangan kalibrasi ulang. |
| 6. Ulangi 10–15 cubitan diterima | Ulangi langkah 4 dan 5. Hitung hanya cubitan yang diterima aplikasi. Target: **10 sampai 15 cubitan diterima** di laptop ini. Maksimal 3 cubitan diterima per spesimen. **Berhenti begitu sudah 15 cubitan diterima.** | Jika ada peringatan: **berhenti segera** dan panggil supervisor. Jangan kalibrasi ulang. |
| 7. Kirim data | Tunggu sampai status **Semua data berhasil dikirim**. Jangan mulai shift penuh. | Jika data belum terkirim: **berhenti** dan panggil supervisor. |

**Aturan lulus atau gagal, satu aturan:**
Uji coba **LOLOS** hanya jika semua syarat ini benar:
- ada **10 sampai 15** cubitan yang diterima (GOLD), dan tidak lebih dari 15;
- maksimal **3** cubitan diterima per spesimen atau kantong;
- **keempat sensor bernama** ada dan berfungsi;
- **tidak ada kegagalan QC**;
- **setiap pelepasan penuh**;
- setiap file pilot ditemukan lagi di unduhan baru dari Hugging Face, pada revisi yang lebih baru daripada revisi sebelum uji coba.

Jika salah satu syarat tidak terpenuhi, hasilnya **GAGAL** dan shift penuh tidak dimulai.

Jika ada peringatan, berhenti segera dan panggil supervisor. Jangan kalibrasi ulang.

## English — for YC / QA

Authoritative pre-shift pilot, one version for code, checker, docs, and worker instructions.

- 10–15 accepted GOLD pinches, and stop at 15.
- At most 3 accepted pinches per specimen or bag.
- All four named sensors present and functioning.
- Zero QC failures.
- Complete release on every pinch.
- Stop immediately on any warning and call the supervisor. Never recalibrate.

Single pass/fail rule: **PASS only if all of these are true: 10–15 accepted GOLD pinches and not more than 15; at most 3 accepted pinches per specimen or bag ID; all four named sensors present and functioning; zero failures under the existing unmodified QC; complete release on every pinch; and every pilot episode hash found in a brand-new download from the live Hugging Face revision, and that revision is newer than the pre-pilot revision. Otherwise FAIL, and do not start the full shift.**

Remote arrival must use a brand-new empty temporary directory. A cached or pre-existing download is not evidence.

The --input file must be the pilot shift zip copied from the laptop, not the local Hugging Face cache.

Physical hardware validation: NONE so far. Do not call glove_win_02 healthy until a physical pilot passes.

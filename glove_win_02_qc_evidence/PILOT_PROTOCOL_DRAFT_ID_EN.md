# DRAFT — Pre-Shift Short Pilot Protocol / Protokol Uji Coba Singkat Sebelum Shift

> **STATUS: DRAFT — FOR YC TO REVIEW AND FORWARD TO WORKERS.**
> Workers do **NOT** need to run any new software or command-line checker. Workers simply run this 3-minute pilot inside normal **Paxini Grip Worker Mode** before starting a full shift; the uploaded shift files are checked automatically afterwards by `pilot_checker.py`.

---

## Versi Bahasa Indonesia (DRAFT — Untuk Pekerja Lapangan)

### Protokol Uji Coba Singkat Sebelum Shift (3 Menit)

Lakukan uji coba singkat ini **setiap kali sebelum memulai shift penuh**, setelah mengganti sarung tangan, atau setelah memasang ulang kabel USB. Jangan mulai pengumpulan data penuh sebelum uji coba ini lolos dan dikonfirmasi supervisor.

**Persiapan:**
- Colokkan sarung tangan PaXini GEN4 menggunakan **kabel data USB-C resmi** (bukan kabel pengisi daya HP).
- Pakai sarung tangan dengan pas, **jangan terlalu kencang** (tali velcro yang terlalu ketat menekan sensor dan membuat angka gaya tidak kembali ke nol).
- Buka aplikasi **Paxini Grip** seperti biasa dan pilih/pindai kode batch pilot yang diberikan supervisor (misal `PILOT`).

| Langkah | Nama Langkah | Yang Harus Dilakukan Pekerja | Tanda Normal / Yang Harus Diperhatikan |
| :---: | :--- | :--- | :--- |
| **1** | **Baseline Tangan Terbuka** *(Open-hand baseline)* | Buka tangan lebar-lebar di udara, jari lurus rileks, **jangan menyentuh roti, meja, atau jari lain**. Tahan diam sampai muncul **Kalibrasi berhasil** (layar hijau). Tunggu 2 detik dalam keadaan tangan tetap terbuka. | Layar hijau **Kalibrasi berhasil**. Jika muncul peringatan *tekanan terdeteksi* atau *baseline bergeser*, kendurkan sedikit tali jari, buka tangan, lalu tekan **Kalibrasi ulang**. |
| **2** | **Cek Keempat Sensor Bernama** *(All four named sensors)* | Lihat tampilan 4 sensor jari di layar sebelum mencubit. Pastikan **keempat sensor jari bernama** tampil lengkap sesuai susunan sarung tangan Anda (`Index-Tip`, `Middle-Tip`, `Ring-Tip`, `Little-Tip` **atau** `Thumb-Tip`, `Index-Tip`, `Middle-Tip`, `Ring-Tip`). | **Wajib 4 sensor lengkap.** Jika hanya muncul 3 sensor (misal `Ring-Tip` atau `Index-Tip` hilang) atau muncul pesan blokir sensor, **STOP** — periksa konektor kabel FPC/USB dan lapor supervisor. |
| **3** | **Tes Sentuh Satu Per Satu Jari** *(Individual finger contact)* | Dengan tangan tidak memegang roti lain, sentuh ringan dan lepas penuh **satu per satu** keempat ujung jari sensor secara bergantian (Jari 1 → lepas penuh → Jari 2 → lepas penuh → Jari 3 → lepas penuh → Jari 4 → lepas penuh) pada 1 roti/kantong pilot. Tahan tiap sentuhan ~1 detik lalu buka tangan penuh 1 detik. | Keempat jari harus merespons (tidak ada jari yang mati / selalu nol) dan kembali rileks saat dilepas. |
| **4** | **Cubitan Roti Normal** *(Normal bread compression)* | Ambil roti di dalam kantong kertas pilot. Lakukan cubitan normal dengan lembut hingga sedang (tidak terlalu ringan dan tidak terlalu keras/mentok), tahan stabil selama **1,5 detik** sampai terdengar instruksi **Lepaskan roti**. | Layar hijau **Sampel berhasil direkam** (tidak muncul *terlalu ringan*, *terlalu keras*, atau *tangan bergerak*). |
| **5** | **Pelepasan Penuh** *(Complete release)* | Segera setelah instruksi **Lepaskan roti**, **lepaskan roti sepenuhnya**, jauhkan jari dari kantong kertas, dan **buka tangan lurus di udara selama minimal 1 detik penuh** sebelum menyentuh roti berikutnya. | Jangan menempelkan jari di kantong/meja saat jeda. Jika muncul peringatan pelepasan tidak penuh (*incomplete release*), buka tangan lebar, cek tali jari tidak ketat, lalu tekan **Kalibrasi ulang**. |
| **6** | **Pengumpulan Berulang (5–8 Kali)** *(Repeated collection)* | Ulangi **Langkah 4 (cubit normal) + Langkah 5 (lepas penuh 1 detik)** sebanyak **5 sampai 8 kali berturut-turut** (gunakan 2–3 kantong roti pilot, maksimal 3 cubitan per kantong). Setelah selesai, pastikan status menunjukkan **Semua data berhasil dikirim** (hijau), lalu tunggu konfirmasi **LOLOS (PASS)** dari supervisor sebelum lanjut ke shift penuh. | Semua 5–8 sampel harus lolos hijau beruntun (terutama sampel ke-4 sampai ke-8, karena *drift* sensor biasanya mulai muncul setelah cubitan ke-4). Jika gagal 2 kali berturut-turut, **STOP** dan lapor supervisor. |

---

## English Version (DRAFT — For YC / QA Supervisor)

### Pre-Shift Short Pilot Protocol (3 Minutes)

Run this short pilot on every Windows station **before starting a full production shift**, after swapping gloves/cables, or after a software update. Workers do **not** run any extra script — they execute the steps inside standard **Paxini Grip Worker Mode**, and YC/QA runs `pilot_checker.py` on the resulting shift archive (locally or after HF sync) to issue a strict **PASS / FAIL** gate before authorizing the full shift.

**Setup:**
- Connect the PaXini GEN4 board via a **verified USB-C data cable** (never a 5A PD charging-only cable).
- Fit the glove snugly without over-tightening fingertip straps (excessive velcro tension causes broad 2-LSB elastomer preload that keeps resting `Fz >= 0.35 N` and triggers `incomplete_release`).
- Launch **Paxini Grip** normally and select/scan the designated pilot batch (e.g., `PILOT`).

| Step | Stage | Worker Action | Pass Expectation / Stop Condition |
| :---: | :--- | :--- | :--- |
| **1** | **Open-hand baseline** | Hold hand fully open in free air, fingers relaxed and straight, touching nothing. Stay still until **Calibration complete** (green). Hold open for 2 more seconds. | Clean open-hand calibration with resting `Fz < 0.35 N` on all 4 sensors. If *pressure detected* or *baseline drift* appears, loosen straps, open hand, and click **Recalibrate**. |
| **2** | **All four named sensors** | Verify on screen that **all 4 named sensors** are present matching an official 4-sensor layout (`Index-Tip`, `Middle-Tip`, `Ring-Tip`, `Little-Tip` **or** `Thumb-Tip`, `Index-Tip`, `Middle-Tip`, `Ring-Tip` — checked by **name**, never array index). | **Exactly 4 verified named sensors.** If a 3-sensor layout appears (e.g., missing `Ring-Tip`) or `Index-Tip` is missing, **STOP** immediately — reseat FPC/USB cables and inspect hardware. |
| **3** | **Individual finger contact** | Touch and fully release each of the 4 named fingertips **one by one** (Finger 1 -> full open-hand release -> Finger 2 -> full release -> Finger 3 -> full release -> Finger 4 -> full release), ~1 s press and ~1 s full open-hand pause per finger. | Confirms all 4 channels are live (no zero-stuck/dead finger) and confirms channel-name wiring matches physical fingertips. |
| **4** | **Normal bread compression** | Perform a normal gentle-to-moderate bread pinch inside a paper bag, holding steadily for **~1.5 s** until **Please release the bread** sounds. | Peak normal force `>= 0.60 N` and `< 24.5 N`, contact duration `0.25–4.5 s`, no saturation or excessive movement spikes, green **Sample recorded**. |
| **5** | **Complete release** | Immediately open the hand completely off the bag and hold **open in free air for >= 1 full second** before the next pinch. | Tail force drops cleanly below `max(0.35 N, 0.30 * peak_fz)` on **every** sensor (no broad 2-LSB preload residual, no premature re-contact). |
| **6** | **Repeated collection (5–8 pinches)** | Repeat **Steps 4 + 5** consecutively for **5 to 8 pinches** across 2–3 pilot bags (max 3 touches/bag). Confirm **All data sent successfully** (green) and wait for YC/QA automated `pilot_checker.py` **PASS** before launching the full shift. | **100% QC pass** across repeated pinches — specifically testing pinches #4–#8 where historical baseline drift on `glove_win_02` and `glove_win_01` first crossed `>= 0.35 N`. Any `incomplete_release`, dead channel, missing named sensor, or drift failure = **FAIL (do not start full shift)**. |

### Automated Verification After Pilot (YC / QA — Zero Worker Burden)
After the worker completes Step 6 and sync finishes, YC/QA runs:
```bash
python glove_win_02_qc_evidence/pilot_checker.py \
  --input <path_to_pilot_shift.zip_or_dir> \
  --remote-snapshot <path_to_hf_snapshot_or_remote_dir>
```
The checker enforces **unmodified existing QC thresholds** (`paxini_grip.episode_qc.QCConfig`) and verifies remote arrival of the pilot files when remote ingestion metadata is supplied.

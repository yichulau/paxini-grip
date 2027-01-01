> During the pre-shift pilot, the authoritative pilot protocol takes precedence. On any warning, stop immediately and call the supervisor. Never recalibrate.

# Paxini Grip — Worker Quick Guide (1 page)

> 🇮🇩 **Bahasa Indonesia:** [`worker_quick_guide_id.md`](worker_quick_guide_id.md) · PDF 1 halaman:
> [`quick_start/Paxini-Grip-Panduan-Cepat-Pekerja-ID.pdf`](quick_start/Paxini-Grip-Panduan-Cepat-Pekerja-ID.pdf)

You do **not** need a keyboard, a terminal, or any passwords. Keep your gloves on.

## The 5 steps

```mermaid
flowchart LR
    A["1 · Plug in glove<br/>(USB data cable)"] --> B["2 · Double-click<br/>Paxini Grip"]
    B --> C["3 · Hold hand open<br/>keep still ~1 s"]
    C --> D["4 · Click Next task<br/>(or scan QR in terminal)"]
    D --> E["5 · Pinch bread gently<br/>then release"]
    E -->|"✅ beep · next specimen"| E
    E -->|"Batch complete 🎉"| D
```

```text
 [1] PLUG IN  ──▶  [2] DOUBLE-CLICK  ──▶  [3] HAND OPEN  ──▶  [4] NEXT TASK / SCAN  ──▶  [5] PINCH ▸ RELEASE
   glove USB        Paxini Grip.app        keep still           once per batch            repeat until done
```

1. **Plug in the glove** with the labelled USB *data* cable (never a phone-charging cable).
2. **Double-click `Paxini Grip`** in the Dock or Applications. The big screen opens by itself.
3. **Hold your hand open and keep still** — no bread in your hand. Calibration takes about one second.
4. **Select the batch once:**
   - When launched from **`Paxini Grip.app`** (zero-terminal mode), click the on-screen **Next task** button to load the next preassigned batch from `batch_tasks.json`.
   - If you use a **USB HID barcode / QR scanner**, launch `paxini-grip worker` in a focused terminal window first (when launched from `Paxini Grip.app`, stdin is detached so USB HID scanners and keyboard shortcuts do not reach the app). Scan the rack tag **once per batch** — every sample after that is filed automatically.
5. **Gently pinch the bread, then release.** Wait for the beep and the green message, then pick up the next specimen.
   The screen counts for you: `12 / 50 specimens`.

## Status colours

| Colour | Meaning | What you do |
| :---: | :--- | :--- |
| 🟢 Green | Connected / Ready / Sample recorded / Synced | Keep going |
| 🔵 Blue | Working (calibrating, syncing) or next instruction | Follow the big instruction |
| 🟡 Amber | Warning: reconnecting, drift warning, queued offline, rejected sample | During the pilot: stop immediately and call the supervisor. Do not recalibrate. |
| 🔴 Red | Glove disconnected, recalibration required, no batch selected, error | Pilot: stop immediately and call the supervisor. Do not recalibrate. |
| ⚪ Grey | Saved on this computer only (no cloud configured) | Nothing — data is safe |

## When you see amber or red

| Message | Do this |
| :--- | :--- |
| **Please connect your glove.** / **Reconnecting** | Pilot: stop immediately and call the supervisor. Do not recalibrate. |
| **Please release the bread.** + *Pressure detected* | Open your hand fully and put the bread down. If this appears during calibration or the pre-shift pilot, stop immediately and call the supervisor. Do not recalibrate. |
| **Recalibration refused: the glove is under pressure** | Stop immediately and call the supervisor. Do not recalibrate. |
| **Hand moved during calibration** | Pilot: stop immediately and call the supervisor. Do not recalibrate. |
| **A fingertip sensor is missing** / *Sensor problem* | Pilot: stop immediately and call the supervisor. Do not recalibrate. |
| **Sensor baseline has drifted** (amber *Drift warning*) | Stop immediately and call the supervisor. Do not recalibrate. |
| **The pinch was too light / too short / too hard / one fingertip** | During the pilot: stop immediately and call the supervisor. Do not recalibrate. |
| **Scan the batch QR code** / *No batch selected* | Click **Next task** (`.app` mode with preassigned `batch_tasks.json`), or scan the rack tag in a focused terminal (`paxini-grip worker`). Pinches without a batch are not saved. |
| **Batch code not recognised** / *conflicts with the verified batch record* | Do not guess — call your supervisor. |
| **Batch complete!** | Click **Next task** for the next preassigned rack (or scan the next rack tag in terminal mode). |
| **Queued offline (n)** | Fine — samples are safe on this computer and upload later. |

## On-screen controls & terminal shortcuts

- **Zero-terminal `Paxini Grip.app` mode:** use the big clickable buttons on screen (**Next task**, **Undo**, **Recalibrate**, **Pause**, **Language**, **Confirm**) with preassigned tasks in `batch_tasks.json`.
- **Focused terminal mode (`paxini-grip worker`):** keyboard shortcuts and USB HID barcode / QR scanners work while the terminal window has focus (stdin is detached when launched from `Paxini Grip.app`).

| Key (terminal focus) | Action |
| :---: | :--- |
| **S** | Scan / type a batch code (a USB HID scanner works directly when the terminal has focus) |
| **N** | Next assigned task |
| **U** | **Undo** the last sample (it will be recorded again) |
| **R** | Recalibrate — do not use during the pilot; stop and call the supervisor |
| **P** | Pause / continue |
| **L** | Language: English → 中文 → Bahasa Melayu → Bahasa Indonesia |
| **1**–**4** | Choose a language directly, anytime (first-launch screen and during work): 1 Bahasa Indonesia · 2 English · 3 中文 · 4 Bahasa Melayu. The same four tiles are always shown on screen — tap one. |
| **C** | Confirm the last sample |

## Key phrases · 关键提示 · Frasa utama · Frasa penting

| English | 中文 | Bahasa Melayu | Bahasa Indonesia |
| :--- | :--- | :--- | :--- |
| Please connect your glove. | 请连接您的手套。 | Sila sambungkan sarung tangan anda. | Silakan hubungkan sarung tangan. |
| Hold your hand open and keep still. | 请张开手并保持不动。 | Buka tangan anda dan jangan bergerak. | Buka tangan dan jangan bergerak. |
| Calibration complete. | 校准完成。 | Kalibrasi selesai. | Kalibrasi berhasil. |
| Please gently pinch the bread. | 请轻轻捏住面包。 | Sila picit roti dengan perlahan. | Cubit roti perlahan. |
| Hold for one and a half seconds. | 保持一秒半。 | Tahan selama satu setengah saat. | Tahan selama satu setengah detik. |
| Please release the bread. | 请松开面包。 | Sila lepaskan roti. | Lepaskan roti. |
| Sample recorded successfully. | 样本记录成功。 | Sampel berjaya direkodkan. | Sampel berhasil direkam. |
| Please try again. | 请重试。 | Sila cuba lagi. | Silakan coba lagi. |
| Go on to the next bread. | 请继续下一个面包。 | Teruskan ke roti seterusnya. | Lanjutkan ke roti berikutnya. |
| Scan the batch QR code or barcode to begin. | 请扫描批次二维码或条形码以开始。 | Imbas kod QR atau kod bar kelompok untuk bermula. | Pindai kode QR atau barcode batch untuk mulai. |
| Batch complete! | 批次完成！ | Kelompok selesai! | Batch selesai! |
| All data sent successfully. | 所有数据已成功发送。 | Semua data berjaya dihantar. | Semua data berhasil dikirim. |
| Today's work is complete. | 今天的工作已完成。 | Kerja hari ini selesai. | Pekerjaan hari ini selesai. |

Every instruction is also **spoken aloud offline** (macOS voices; no internet needed). On the first day the app
asks once: *Choose your language · Pilih bahasa Anda · 请选择语言 · Pilih bahasa anda* — tap your language.

> **Remember:** the screen never decides whether bread is fresh or stale for the records — the batch tag
> (verified by QA) does. Your job is a clean pinch on the right batch.

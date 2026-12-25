# Paxini Grip — Worker Quick Guide (1 page)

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
| 🟡 Amber | Warning: reconnecting, drift warning, queued offline, rejected sample | Read the amber line, then try again |
| 🔴 Red | Glove disconnected, recalibration required, no batch selected, error | See below; ask a supervisor if it stays red |
| ⚪ Grey | Saved on this computer only (no cloud configured) | Nothing — data is safe |

## When you see amber or red

| Message | Do this |
| :--- | :--- |
| **Please connect your glove.** / **Reconnecting** | Re-seat the glove USB cable for 2 seconds. The app reconnects by itself. |
| **Please release the bread.** + *Pressure detected* | Open your hand completely, put the bread down, keep still. |
| **Recalibration refused: the glove is under pressure** | Release the bread first, then click **Recalibrate** (or press **R** in terminal) again. |
| **Hand moved during calibration** | Hold your hand open and still for one second. |
| **A fingertip sensor is missing** / *Sensor problem* | Check the glove cables are clicked in. Tell your supervisor if it repeats. |
| **Sensor baseline has drifted** (amber *Drift warning*) | Put the bread down, open your hand, click **Recalibrate** (or press **R** in terminal). |
| **The pinch was too light / too short / too hard / one fingertip** | Just pinch the same specimen again — nothing was counted. |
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
| **R** | Recalibrate (hand open, no bread) |
| **P** | Pause / continue |
| **L** | Language: English → 中文 → Bahasa Melayu |
| **C** | Confirm the last sample |

## Key phrases · 关键提示 · Frasa utama

| English | 中文 | Bahasa Melayu |
| :--- | :--- | :--- |
| Please connect your glove. | 请连接您的手套。 | Sila sambungkan sarung tangan anda. |
| Hold your hand open and keep still. | 请张开手并保持不动。 | Buka tangan anda dan jangan bergerak. |
| Calibration complete. | 校准完成。 | Kalibrasi selesai. |
| Please gently pinch the bread. | 请轻轻捏住面包。 | Sila picit roti dengan perlahan. |
| Please release the bread. | 请松开面包。 | Sila lepaskan roti. |
| Sample recorded successfully. | 样本记录成功。 | Sampel berjaya direkodkan. |
| Please try again. | 请重试。 | Sila cuba lagi. |
| Scan the batch QR code or barcode to begin. | 请扫描批次二维码或条形码以开始。 | Imbas kod QR atau kod bar kelompok untuk bermula. |
| Batch complete! | 批次完成！ | Kelompok selesai! |

> **Remember:** the screen never decides whether bread is fresh or stale for the records — the batch tag
> (verified by QA) does. Your job is a clean pinch on the right batch.

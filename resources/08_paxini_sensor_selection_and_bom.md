# 08 — PaXini Sensor Selection, Evaluation & Bill of Materials (BOM)

Complete engineering evaluation to pick the exact **PaXini PX-6AX GEN3** sensor SKUs, communication boards, harnesses, and quantities for the **Dec 20 / CES Bread QA & Baker Data Collection** project.

> **Critical Compatibility Rule (Dec 20 Deadline):** PaXini has no official public SDK ready before Dec 20. All verified third-party GitHub Python SDKs (`Jingyi-Z/paxini-sdk`, `Jingyi-Z/lerobot-paxini`) are hardware-verified on **`PX6AX-GEN3`**. **Explicitly confirm `GEN3`** (not an undocumented GEN4 protocol) unless PaXini hands you working Python readout scripts on pickup.

---

## 1. Head-to-Head Comparison of Candidate PaXini GEN3 Sensors for Bread QA

All GEN3 sensors share core tactile performance: **0–25 N normal force**, **±10 N tangential shear**, **0.01 N minimum recognition force** (0.1 N/LSB standard serial wire scale), **0.1 mm spatial resolution**, **IP65**, **0–50 °C operating temp**, and **>10M cycle life**.

What differs is **size, curvature, and distributed taxel count** — which directly decides whether it fits a **human baker's finger**, a **Seeed Studio SO-101 robot jaw**, or a **wide bread loaf QA probe**:

| Sensor Model (GEN3) | Vendor Part Code | Dimensions (L×W×H) | Form Factor | Distributed Taxels | Fit for Human Finger (Baker Glove)? | Fit for Seeed SO-101 / Small Gripper? | Fit for Whole-Loaf / Bagged Bread QA? | `paxini-sdk` Verified? | Verdict |
| :--- | :--- | :--- | :--- | ---: | :--- | :--- | :--- | :--- | :--- |
| **`PX6AX-GEN3-DP-S2015-Elite`** | **`PXSR-STDDP03G`** | **20 × 15 × 10 mm** | Curved fingertip | **52** | **Best** (true human fingertip size) | **Best** (ready-to-print SO-101 jaws exist!) | Good (buns, dough, slices) | **Yes (Hardware verified)** | **#1 Primary Pick (Universal)** |
| **`PX6AX-GEN3-DP-S2716-Core`** | **`PXSR-STDDP03C`** | **27 × 16 × 13 mm** | Curved fingertip | **116** | **Very Good** (16 mm width fits thumb/index) | Good (compact parallel jaw) | **Very Good** (2.2× denser crumb map!) | Registry supported | **#2 Best High-Density Finger** |
| **`PX6AX-GEN3-DP-L3530-Omega`** | **`PXSR-STDDP03A`** | **35 × 30 × 15 mm** | Large dome fingertip | **135** | Too wide (30 mm > finger) | Only large grippers | **Best** (wide loaf & void heatmap!) | **Yes (Hardware verified)** | **Best Benchtop / Big-Gripper QA** |
| **`PX6AX-GEN3-DP-M2826-Omega`** | **`PXSR-STDDP03B`** | **28 × 26 × 14 mm** | Medium-large dome | **127** | Bulky on human finger | Medium/large grippers | **Very Good** | Registry supported | Alternative to `L3530` |
| **`PX6AX-GEN3-CP-M3025-Core`** | **`PXSR-STDCP03B`** | **30 × 25 × 8 mm** | Flat finger pad | **77** | Poor (flat, wide) | **Best for flat parallel jaws** | **Very Good** (flat-sided / bagged loaves) | Registry supported | Best flat industrial jaw pad |
| **`PX6AX-GEN3-IP-M2324-Core`** | **`PXSR-STDIP03A`** | **23 × 24 × 8 mm** | Flat finger pad | **68** | Poor (flat, wide) | Good for medium parallel jaws | Good | Registry supported | Smaller flat jaw pad |
| `PX6AX-GEN3-DP-S1813-Elite/Core` | `PXSR-STDDP03F/D` | 18 × 13 × 10 mm | Small fingertip | 31 / 51 | Fits small fingers | Compact dexterous hands | Small contact area | Registry supported | Fallback if `S2015` out of stock |
| `PX6AX-GEN3-MC-M2020-Elite` | `PXSR-STDMC03A` | 20 × 20 × 8 mm | Palm tile | 9 | No | No | Too coarse (only 9 pts) | Registry supported | **Avoid** (too few taxels) |

---

## 2. Recommended Sensor Strategy (By Role)

### A. Best Single-SKU Choice (Lowest Complexity for Dec 20)
Pick **`PX6AX-GEN3-DP-S2015-Elite` (`PXSR-STDDP03G`, 20×15×10 mm, 52 pts)** across the board:
- One single sensor model works on **BOTH** your **Seeed Studio SO-101 robotic gripper** (using existing open-source 3D-printed jaws from `Jingyi-Z/lerobot-paxini`) **AND** **human baker thumb+index wearable finger thimbles**!
- Directly hardware-verified in `Jingyi-Z/paxini-sdk` (zero protocol guesswork!).
- Only one coordinate file (`PXSR-STDDP03G.xlsx` / `pxsr_stddp03g_points.json`), one firmware profile, and swappable spares between your Shenzhen demo and baker kits!

### B. Best Two-SKU Combo (Maximum CES Visual Wow + Baker Ergonomics)
If PaXini lets you mix two SKUs:
1. **`PX6AX-GEN3-DP-S2015-Elite` (`PXSR-STDDP03G`, 52 pts)** — for the **2-finger Seeed Studio robotic gripper** AND **wearable baker thumb+index pinch kits**.
2. **`PX6AX-GEN3-DP-L3530-Omega` (`PXSR-STDDP03A`, 135 pts)** *(2 units)* — for a **dedicated high-resolution Bread QA indenter / loaf-scanner station** (35×30 mm dome shows a dramatic 135-taxel 3D heatmap of hollow cavities and uneven crumb on the CES monitor!).

*(If `S2015-Elite` is low on stock, **`DP-S2716-Core` (`PXSR-STDDP03C`, 27×16 mm, 116 pts)** is the best drop-in substitute — still human-finger width with even higher taxel density!)*

---

## 3. Communication Boards & Mandatory Accessories (DO NOT FORGET THESE!)

A bare PaXini fingertip **cannot** connect to a computer on its own. Every active kit requires:

| Component | Recommended Model | Why You Need It | Quantity Rule |
| :--- | :--- | :--- | :--- |
| **Multi-Sensor Comm Board *(Primary)*** | **High-Speed Communication Board (`PXSR-STDOTO4B`)** | Connects **2+ fingertips (e.g., thumb + index OR left + right gripper jaws) to 1 USB port**, streams auto-push at **~91 Hz**, and **auto-detects sensor model** via register `0x0030` | **1 board per 2-finger kit** (1 board per gripper or per baker) |
| **Single-Sensor Comm Board *(Optional Spare)*** | **Single-Channel Serial Converter Board** | Plug-and-play USB board for **1 single sensor** (~176 Hz polling) — super handy for quick single-probe benchtop testing | 1–2 spare boards |
| **Sensor Connection Cables / Harnesses** | **GEN3 Fingertip Connection Cable & Matching Harness** | Connects the fingertip FPC to the High-Speed Board slots (e.g. Thumb-Tip + Index-Tip). Fragile if bent < 5 mm! | **1 per sensor + 25% spares** |
| **USB-C Data Cables** | Shielded USB-C data cables (NOT charge-only) | CH340 USB-Serial link at `921600` baud | 1 per board + 2 spares |
| **Vendor Software & Docs Bundle** | **GEN3 Product Bundle ZIP** | Contains `PXSR v1.0.7` (Windows driver + visualizer), Protocol PDF `V1.0.5`, reference Python scripts, and `.xlsx` coordinate files | 1 digital copy from `YH` |

---

## 4. Recommended Bill of Materials (Two Options)

### Option 1 — Lean & Bulletproof (Recommended for Dec 20 Deadline)
Best balance of fast approval, Shenzhen reliability, and 1–2 real Vietnam baker datasets:
- **8× `PX6AX-GEN3-DP-S2015-Elite` (`PXSR-STDDP03G`)** — 2 for Shenzhen Seeed gripper, 2 for Shenzhen human-glove demo, 2 for Vietnam lead baker, 2 hot spares
- **2× `PX6AX-GEN3-DP-L3530-Omega` (`PXSR-STDDP03A`)** — 1 for high-res 135-taxel loaf QA probe + 1 spare
- **5× High-Speed Communication Boards (`PXSR-STDOTO4B`)** (1 per 2-finger pair + 1 spare) + **1× Serial Converter Board** (for the single `L3530-Omega` probe)
- **Matching harnesses / FPC cables (12+ pcs)** + **GEN3 Docs/SDK Bundle ZIP**

### Option 2 — Full 10-Baker Scale Request (If Asking for All 20 Sensors)
- **20× `PX6AX-GEN3-DP-S2015-Elite` (`PXSR-STDDP03G`)** (or split: 18× `DP-S2015-Elite` + 2× `DP-L3530-Omega`)
- **10× High-Speed Communication Boards (`PXSR-STDOTO4B`)** (1 per baker pair of 2 fingers!)
- **24× Matching Fingertip Harnesses / Cables** (20 active + 4 spares)
- **1× GEN3 Product Bundle ZIP**
- *Execution rule:* Keep **at least 2 kits (4 fingertips + 2 boards)** in Shenzhen on Day 1!

---

## 5. Non-PaXini Supporting Components (Taobao / Seeed Studio)

To turn raw PaXini sensors into a **105%–110% CES-grade integrated demo**:
1. **Robotic Gripper / Arm (Seeed Studio):** **SO-101 Follower Arm** (or compact 2-finger Dynamixel/servo parallel gripper) + 3D-printed PaXini `DP-S2015-Elite` jaws (`Jingyi-Z/lerobot-paxini/hardware/`).
2. **Wearable Baker Finger Mounts:** 3D-printed TPU/PLA clip-on finger thimbles + Velcro straps for thumb & index finger (keeps FPC cable flat along the back of the finger with ≥ 5 mm bend radius).
3. **Food-Safe Hygienic Covers:** Ultra-thin powder-free **nitrile finger cots** (fits snugly over `DP-S2015-Elite` with minimal hysteresis; zero-tare after putting on!).
4. **Companion Optical Camera:** Any 1080p USB webcam (or your existing ego-camera) mounted overhead for the **"Optical Sees Identical Loaves vs. PaXini Feels the Defect"** split-screen demo!

---

## 6. Copy-Paste Message Template for `YH` (English + Chinese)

> **Hi YH,**
> Following up on our session — we reviewed the PaXini GEN3 catalog and would like to apply for the following **PX6AX-GEN3** fingertip kits for local pickup in Shenzhen (for our Dec 20 / CES Bread QA & Tactile Baker Data demo):
>
> **Option A (Preferred — 10-sensor lean kit, or scale to 20 if approved):**
> - **Sensors (GEN3 Fingertip):**
>   - `8x` (or `18x`) **`PX6AX-GEN3-DP-S2015-Elite`** (`PXSR-STDDP03G`, 20×15×10 mm, 52 pts) — for robotic gripper jaws & 2-finger baker wearables
>   - `2x` **`PX6AX-GEN3-DP-L3530-Omega`** (`PXSR-STDDP03A`, 35×30×15 mm, 135 pts) — for high-resolution whole-loaf bread QA probing
>   *(If `DP-S2015-Elite` is short on stock, `PX6AX-GEN3-DP-S2716-Core` / `PXSR-STDDP03C` is our backup fingertip choice.)*
> - **Communication Boards:** `5x` (or `10x`) **High-Speed Communication Boards** (`PXSR-STDOTO4B`, 1 board per 2-finger pair) + `1x` **Single-Channel Serial Converter Board**
> - **Cables & Docs:** Matching FPC connection cables / harnesses (plus 2–4 spares) + the **GEN3 Product Bundle ZIP** (Protocol PDF V1.0.5, coordinate `.xlsx` files, and `PXSR v1.0.7` software).
>
> Please let us know when we can pick up the first batch in Shenzhen. Thank you!
>
> ---
> **YH 你好，**
> 刚确认了帕西尼 GEN3 产品型号，针对 12 月 20 日及 CES 面包触觉质检与烘焙数据采集 Demo，我们申请以下 **PX6AX-GEN3 指尖触觉套件**（深圳本地领取）：
> - **触觉传感器（GEN3 指尖款）：**
>   - `PX6AX-GEN3-DP-S2015-Elite`（料号 `PXSR-STDDP03G`，20×15×10mm，52点）：**8个**（若可批全量则申请 **18个**）——用于机械夹爪与烘焙师双指穿戴
>   - `PX6AX-GEN3-DP-L3530-Omega`（料号 `PXSR-STDDP03A`，35×30×15mm，135点）：**2个**——用于高分辨率整条面包内部质检扫描
>   *（如 `DP-S2015-Elite` 库存紧张，可替换为指尖款 `PX6AX-GEN3-DP-S2716-Core` / `PXSR-STDDP03C`）*
> - **通信板：** **高速通信板（High-Speed Communication Board / `PXSR-STDOTO4B`）** **5块**（全量则 **10块**，每2个指尖配1块）+ **单通道串口转换板** **1块**
> - **线束与资料：** 配套 FPC 连接线束（多备 2–4 条备用线）+ **GEN3 产品资料包**（通信协议 V1.0.5、坐标 `.xlsx` 文件、上位机 `PXSR v1.0.7`）。
>
> 确认后请告知我们深圳领取时间，非常感谢！

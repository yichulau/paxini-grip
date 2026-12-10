# Glove: extra parts (minimal)

The glove reuses **board 2, 2 GEN4 tips, the laptop and the VHB tape** that are already in the rig plan. This list is
only what is **new**. Prices are shown only where a Taobao listing page showed one. A listing price is the
price of whichever size or pack the page opened on, so check the SKU before paying. Nothing here is invented.

## Buy
| # | 中文 | English | Qty | Price (verified?) | Where | Why |
|---|---|---|---|---|---|---|
| 1 | 尼龙丁腈浸胶手套（薄款，13针） | Thin nitrile-dipped nylon work glove, snug fit | 1 pair, 2 if cheap | Listing shows **¥2.50** ([君御7150](https://pcdetail.taobao.com/cUkvVXdxSnNBdVNDVlhEb2xoemtSUT09.html), 1 / 12 / 60 pair SKUs) and **¥1.26** ([思唯安 13针](https://pcdetail.taobao.com/ZlV6aFhsQ2s0N1dUZkZDTFRaZjBqQT09.html)); which pack the price is for **was not confirmed** | **Today**: hardware shop 五金店 (the same stop as the L-brackets), any 劳保 stall | The tips are mounted on it. Thin means the pinch still feels like a pinch |
| 2 | 魔术贴自粘绑带 2 cm × 30–40 cm | Velcro self-adhesive strap | 1 | Listing shows **¥5.80** ([旺达粘扣带](https://pcdetail.taobao.com/d05rcWxPRGFNN2pGN2ZXWnNPOWp2Zz09.html)) and **¥5.62** ([金灿灿](https://pcdetail.taobao.com/M0VVeFdTYTBOV2NXNE1WVHpQcFljUT09.html)); size SKU not confirmed | **Today**: any hardware shop, sports shop (运动护腕 wrist band also works) or supermarket | Holds board 2 on the back of the hand or wrist |
| 3 | 医用胶带 (纸胶带 / 透气胶带) | Medical tape, 1 roll | 1 | not priced | **Today**: any pharmacy 药店 | Holds the FPC ribbons along the back of the fingers |

**Already on the rig list, no new purchase:** 3M VHB 4910 tape (one roll covers the rig and the glove; the rig list has it at ¥12), IPA wipes
if you have them (no purchase needed otherwise), the USB cable (the rig plan already lists spare USB cables; check which connector board 2 has).

## Can it all be bought at Huaqiangbei today?
- Items 1 to 3 are everyday items. They are **not electronics**, so don't look for them at the SEG or Huaqiang Electronics World stalls.
  Get 1 and 2 at the **hardware shop** in your itinerary (stop 4), and 3 from any pharmacy on the way.
  None of the three stalls or shops was individually verified, so I'm not naming a store.
- **Nothing here needs Taobao or a courier**, and it doesn't hold up the rig. If the hardware shop has no thin gloves, a
  supermarket cotton work glove is a fine substitute. Use that rather than ordering.

## Not needed (left out on purpose)
- **Buzzer or speaker.** The laptop beeps.
- **A second board.** Board 2 is already in the Paxini kit.
- **Printed finger sleeve or silicone cap.** The glove plus VHB does the job. Try the sleeve only if VHB peels.
- **Disposable nitrile gloves.** Only if the bread will be eaten afterwards.
- **A powered USB hub.** If the glove and the rig run in the same session, the laptop sees the Uno (or ESP32), board 1 and
  board 2, which is three USB devices. Check the laptop. With only two ports, just unplug the rig's controller or
  board 1 for the glove segment, and don't buy a hub for this.
- **A thumb-index gap sensor.** The simulation says it is no better than a clean taxel map (see `docs/glove_design.md`).

## Ask Paxini (free)
- The **length of the FPC ribbons** on the GEN4 tips, and whether longer ones exist. The glove needs about 10 to 15 cm from the back of the
  hand to the fingertip. If the ribbons are shorter, this is the one thing that could block the glove. Measure them first.
- **Taxel resolution and noise** (N per LSB, and the noise of an unloaded taxel): this decides how good the contact-patch features are.

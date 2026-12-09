# Data collection guide for bakers (Vietnam and Indonesia)

Thank you for helping. We only have **3 sensors**, and they stay with the press rig, so **you don't need any electronics**. What we need from you is the thing a machine can't know: **your expert judgement**, attached to carefully labelled bread. Our team presses the same breads (or twin loaves from the same batch) on the rig and matches them with your labels.

> Tiếng Việt / Bahasa Indonesia: a translated one-page version can be made from this guide. The CSV columns stay in English so the software can read them.

## What to send for each sample
Fill one row of [`baker_data_template.csv`](baker_data_template.csv) per sample. Google Sheets or Excel is fine; export it as CSV.

| Column | What to write | Example |
|---|---|---|
| `sample_id` | Country code + number, unique, **also written on the bag** | `VN-014`, `ID-203` |
| `date` | Test date, YYYY-MM-DD | `2026-12-12` |
| `location` | City-country | `HCMC-VN`, `Surabaya-ID` |
| `baker` | Your name or initials | `Sari` |
| `bread_type` | One of: `banh_mi`, `roti_tawar`, `white_sandwich`, `baguette`, `brioche`, `wholemeal`, `sweet_bun`. For dough: `dough_<name>` | `banh_mi` |
| `bake_time` | When it came out of the oven | `2026-12-12 05:30` |
| `test_time` | When you judged it (and photographed it) | `2026-12-12 09:30` |
| `age_h` | Hours between the two (we can compute this) | `4` |
| `storage` | How it was kept, and the temperature | `paper bag 27C`, `plastic bag fridge` |
| `slice_thickness_mm` | If sliced: 12.5 mm is ideal (use a guide) | `12.5` |
| `baker_rating` | **Firmness by hand, 1–5** (scale below) | `2` |
| `baker_freshness` | Your call: `fresh`, `day_old`, `stale` | `fresh` |
| `baker_proof_call` | Dough only: `under`, `proofed`, `over` (your poke test) | `proofed` |
| `crumb_notes` | Free text: open/tight, even/uneven, moist/dry | `big holes near top` |
| `crust_notes` | Crisp, leathery, soft, crackles when pressed? | `crisp, crackles` |
| `photo_files` | File names of the photos (see below) | `VN-014_cut.jpg` |
| `notes` | Anything unusual: recipe change, oven problem | |

### Firmness scale (`baker_rating`)
Press the centre of the slice with **one finger, about 1 cm deep**, the way you normally would.

| 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|
| Very soft, pillowy, springs right back | Soft | Medium, normal for this bread | Firm, some resistance, slow recovery | Very firm or hard, the dent stays |

Rate against **what you'd expect for that bread type**, and stick with the same scale every day. If two bakers rate the same sample, put both on separate rows with the same `sample_id`. Disagreement is useful data.

## The most valuable experiment: one batch, many days
Bake **one batch**, then take samples from it on **day 0 (about 2 h after baking), day 1, day 2, day 3 and day 5**. Keep the storage the same throughout. That gives the clean fresh → stale curve the judges want to see.
* Minimum: 2 bread types × 5 ages × 3 loaves = **30 samples per country**.
* Label every loaf **before** it goes into storage.

## Photos (phone is fine)
For each sample: **top view** of the loaf, and a **cut face** with a ruler or coin for scale. Use daylight and no flash. Name the files `<sample_id>_top.jpg` and `<sample_id>_cut.jpg`. For dough, film a 10-second **poke test** video: `<sample_id>_poke.mp4`.

## Shipping samples to the rig (if possible)
* Use twin loaves from the same batch, sealed in a bag with the `sample_id` on the bag, and the bake time written on it.
* If samples can't travel, your ratings and photos are still used. We bake or buy matching local bread, rate it with the same scale, and use your data to set the grading thresholds.

## Privacy and data ownership
The data belongs to the team (as agreed with Paxini). Bakers' names are only used to compare raters. Write initials if you prefer.

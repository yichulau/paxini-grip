# 02 — PaXini SDKs, Tools, Datasets & Research Links

Curated directory of verified open-source repositories, documentation, and food-science references for building tactile Bread QA with PaXini hardware.

---

## 1. Python SDKs & Drivers (Pick One for Your Stack)

| Resource | Link | Best For | Key Features |
| :--- | :--- | :--- | :--- |
| **`Jingyi-Z/paxini-sdk`** *(Recommended)* | https://github.com/Jingyi-Z/paxini-sdk | **Fastest hackathon bring-up (Windows / macOS / Linux)** | Pure Python (`pyserial`), supports both `HighSpeedHandBoard` (~91 Hz auto-push) & `SingleSensorBoard` (~176 Hz), all 12 GEN3 variants + `(x,y,z)` mm coordinate JSONs, CSV recorder, `rerun-sdk` 3D viewer, 52 offline unit tests |
| **`Jingyi-Z/lerobot-paxini`** | https://github.com/Jingyi-Z/lerobot-paxini | **SO-101 robot arm + LeRobot policy / data collection** | Third-party LeRobot camera plugin (`lerobot_camera_paxini`) & SO-101 follower plugin (`lerobot_robot_so101_paxini`), plus **3D-printable SO-101 gripper jaws** with mounts for two `DP-S2015-Elite` sensors! |
| **`THU-DA-Robotics/paxini_ros2`** | https://github.com/THU-DA-Robotics/paxini_ros2 | **ROS2 Humble / Jazzy robotics stack** | ROS2 Python driver (`numpy`, `pyserial`, `pyyaml`, `open3d`) + includes official Chinese control-box protocol PDF (`V1.5`) |
| **`Gabriel-Ning/paxini_driver`** | https://github.com/Gabriel-Ning/paxini_driver | **Minimal custom serial integration** | Lightweight `paxini.yaml` + `paxini_driver.py` script for quick `test_sensing()` |
| **`Cr1s-art/paxini`** | https://github.com/Cr1s-art/paxini | **Admittance / compliant force control** | Includes `Dex_Admittance` compliant force-control engine, simulator, calibration, and camera-tactile alignment (`Paxini-Align`) |
| **`px-DataCollection/px_omnisharing_dataprocess_kit`** | https://github.com/px-DataCollection/px_omnisharing_dataprocess_kit | **Official PaXini data pipeline & large datasets** | Converts PaXini HDF5 (`DF-1` -> `DF-2` -> `DF-3` LeRobot format); sample datasets on HuggingFace (`paxini/Omnisharing_DB_SampleData`) |
| **`liesliy/tlabel`** | https://github.com/liesliy/tlabel | **Visual tactile dataset annotation** | Sensor-agnostic tactile annotation toolkit (supports PaXini) to quickly label bread contact events (`fresh`, `stale`, `hollow`, `slip`) |

### Quick Install Commands
```bash
# Option 1: Recommended cross-platform Python SDK + 3D Rerun visualizer
git clone https://github.com/Jingyi-Z/paxini-sdk.git
pip install -e "./paxini-sdk[viz]"

# Quick CLI checks once plugged in:
paxini list                                                # discover serial ports
paxini-smoke --port /dev/ttyUSB0 --calibrate               # High-Speed board smoke test
paxini-smoke-serial --port /dev/ttyUSB0 --sensor PXSR-STDDP03G --calibrate  # Serial board
paxini-rerun --port /dev/ttyUSB0 --calibrate               # Live 3D tactile heatmap in Rerun
paxini-record --port /dev/ttyUSB0 --out bread_run.csv --calibrate
```

---

## 2. Official & Community Hardware Documentation

- **PaXini Official Site (GEN3 / ITPU / DexH13):** https://paxini.com/au/ax/gen3 and https://paxini.com/en/robot
- **PaXini OmniSharing DB & Viewer:** https://omnisharingdb.paxini.com/home
- **Robotics Center — PaXini PX-6AX GEN3 Hub:** https://www.roboticscenter.ai/hardware/paxini-gen3
  - Setup Guide (mounting, wiring, PXSR v1.0.7, calibration): https://www.roboticscenter.ai/hardware/paxini-gen3/setup
  - Technical & Practical Guides: https://www.roboticscenter.ai/hardware/paxini-gen3/docs/technical
  - Tactile Sensor Comparison (GelSight vs DIGIT vs PaXini): https://www.roboticscenter.ai/guides/tactile-sensor-comparison
  - Learning Path (Sensing -> Grasp Quality -> Tactile Policy): https://www.roboticscenter.ai/learn/paths/paxini-gen3
- **Awesome Tactile Sensing Index:** https://github.com/TX-Leo/Awesome-Tactile-Sensing

---

## 3. Bakery Science & Robotic Food Tactile QA References

Use these citations in your hackathon pitch deck to ground your metrics in real food-engineering standards:

1. **AACC Standard Method 74-09 / 74-10A (Bread Firmness by Compression):**
   - Industry gold standard for quantifying bread staling by measuring force at 25% compression (`Stable Micro Systems — Bakery Product Texture Analysis`: https://www.stablemicrosystems.com/applications/bakery/).
2. **Texture Profile Analysis (TPA) for Bread Quality:**
   - Quantifies **Hardness (Firmness)**, **Springiness**, **Cohesiveness**, **Resilience**, and **Chewiness** via a controlled two-bite compression cycle (`Texture Technologies TPA Guide`: https://texturetechnologies.com/resources/texture-profile-analysis; `Breadcrumb TPA — Food Technology Corp`: https://www.foodtechcorp.com/publications/breadcrumb-texture-profile-analysis).
3. **Viscoelastic Soft-Object Discrimination via Tactile Time Series:**
   - Demonstrates **>97% classification accuracy** distinguishing soft viscoelastic objects from loading + relaxation tactile pressure dynamics *even without displacement encoders* (`Soft robotic tactile perception of softer objects` — Cambridge Repository: https://api.repository.cam.ac.uk/server/api/core/bitstreams/0ed8a50e-14f5-40c3-b645-9a85af62784b/content).
4. **Tactile Sensing in Agri-Food Quality Control & Non-Destructive Handling:**
   - Comprehensive survey of tactile feature extraction (firmness, ripeness, bruising) and damage-free robotic grasping (`Tactile-Sensing Technologies in Agri-Food`, PMC10490130: https://pmc.ncbi.nlm.nih.gov/articles/PMC10490130/).
   - Foreign-body & internal-defect detection in soft foods via tactile fingertip arrays (`Frontiers in Robotics and AI`, PMC8678492: https://pmc.ncbi.nlm.nih.gov/articles/PMC8678492/).
5. **FAO Bakery Quality Assurance Standards:**
   - Defines crumb firmness + crumb springiness (separating soft-resilient fresh bread from soft-soggy underbaked bread) as the top consumer-perceived quality indicators (`FAO Appendix 2 — Bread QA`: https://www.fao.org/4/v5380e/V5380E0c.htm).

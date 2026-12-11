"""Tests for Gemini Flash-Lite + OpenCV bread vision & touch localization."""
import numpy as np
import pytest

from paxini_grip.vision import synthetic_crust
from paxini_grip.vision_vlm import (
    FastBreadTracker,
    crop_bbox_roi,
    detect_bread_local_cv,
    load_gemini_api_key,
    load_gemini_model,
    locate_touch_in_bbox,
    locate_touch_in_roi,
    parse_gemini_bread_json,
)


def test_parse_gemini_bread_json_handles_fences_and_bbox():
    raw = """```json
    {
      "has_bread": true,
      "bread_type": "Crusty Artisan Baguette",
      "confidence": 0.94,
      "box_2d": [200, 100, 800, 900],
      "visual_quality": "Golden blistered crust, looks fresh",
      "visual_ok": true
    }
    ```"""
    det = parse_gemini_bread_json(raw, img_w=640, img_h=480)
    assert det.has_bread and det.bread_type == "Crusty Artisan Baguette"
    assert det.confidence == pytest.approx(0.94)
    assert det.bbox_xyxy == (64, 96, 576, 384)
    assert det.visual_ok and det.source == "gemini"


def test_parse_gemini_bread_json_handles_fractional_box():
    raw = '{"has_bread": true, "bread_type": "Crusty Roll", "confidence": 0.95, "box_2d": [[0.2, 0.1, 0.8, 0.9]], "visual_quality": "Golden", "visual_ok": true}'
    det = parse_gemini_bread_json(raw, img_w=640, img_h=480)
    assert det.has_bread and det.bbox_xyxy == (64, 96, 576, 384)


def test_parse_gemini_no_bread():
    det = parse_gemini_bread_json('{"has_bread": false, "bread_type": "None", "confidence": 0.9, "box_2d": [0,0,0,0], "visual_quality": "Empty desk", "visual_ok": false}', 640, 480)
    assert not det.has_bread and det.bbox_xyxy is None


def test_dotenv_loading_ignores_placeholder(tmp_path, monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_MODEL", raising=False)
    monkeypatch.chdir(tmp_path)

    (tmp_path / ".env").write_text("GEMINI_API_KEY=paste_your_gemini_api_key_here\nGEMINI_MODEL=gemini-2.5-flash-lite\n")
    assert load_gemini_api_key(tmp_path) is None
    assert load_gemini_model(repo_root=tmp_path) == "gemini-2.5-flash-lite"

    (tmp_path / ".env").write_text("GEMINI_API_KEY=AIzaSyTestKey1234567890\n")
    assert load_gemini_api_key(tmp_path) == "AIzaSyTestKey1234567890"


def test_local_cv_and_touch_localization_in_bbox():
    pytest.importorskip("cv2")
    ref = synthetic_crust(browning=0.6, size=(640, 480))
    det = detect_bread_local_cv(ref)
    assert det.has_bread and det.bbox_xyxy is not None

    # Simulate fingertip entering the right side of the bread bounding box
    x1, y1, x2, y2 = det.bbox_xyxy
    live = ref.copy()
    tx = int(x1 + 0.75 * (x2 - x1))
    ty = int(y1 + 0.50 * (y2 - y1))
    live[ty - 18 : ty + 18, tx - 18 : tx + 18] = (20, 20, 220)

    loc = locate_touch_in_bbox(live, ref, det.bbox_xyxy)
    assert loc is not None
    u_px, v_px, u_norm, v_norm = loc
    assert abs(u_px - tx) < 12 and abs(v_px - ty) < 12
    assert 0.65 < u_norm < 0.85 and 0.40 < v_norm < 0.60


def test_fast_bread_tracker_follows_moving_bread():
    pytest.importorskip("cv2")
    import cv2

    base = synthetic_crust(browning=0.65, size=(640, 480))
    det = detect_bread_local_cv(base)
    assert det.has_bread and det.bbox_xyxy is not None
    x1, y1, x2, y2 = det.bbox_xyxy

    tracker = FastBreadTracker(work_width=320)
    assert tracker.init(base, det.bbox_xyxy)

    # Shift the bread +60 px right and -48 px up across 6 frames (stays inside 640x480 frame)
    cur_box = det.bbox_xyxy
    for step in range(1, 7):
        dx = 10 * step
        dy = -8 * step
        M = np.float32([[1, 0, dx], [0, 1, dy]])
        shifted = cv2.warpAffine(base, M, (640, 480), borderMode=cv2.BORDER_REPLICATE)
        box, score = tracker.update(shifted, allow_adapt=False, smooth=False)
        assert box is not None and score > 0.65
        cur_box = box

    expected_cx = (x1 + x2) * 0.5 + 60
    expected_cy = (y1 + y2) * 0.5 - 48
    got_cx = (cur_box[0] + cur_box[2]) * 0.5
    got_cy = (cur_box[1] + cur_box[3]) * 0.5
    assert abs(got_cx - expected_cx) < 8
    assert abs(got_cy - expected_cy) < 8


def test_aligned_roi_touch_works_on_shifted_bread():
    pytest.importorskip("cv2")
    import cv2

    base = synthetic_crust(browning=0.6, size=(640, 480))
    det = detect_bread_local_cv(base)
    assert det.bbox_xyxy is not None
    ref_roi = crop_bbox_roi(base, det.bbox_xyxy)

    # Shift bread by (+40, +20) AND stamp a fingertip on the left side of the moved bread
    dx, dy = 40, 20
    M = np.float32([[1, 0, dx], [0, 1, dy]])
    moved = cv2.warpAffine(base, M, (640, 480), borderMode=cv2.BORDER_REPLICATE)
    x1, y1, x2, y2 = det.bbox_xyxy
    moved_box = (x1 + dx, y1 + dy, x2 + dx, y2 + dy)
    tx = int(moved_box[0] + 0.25 * (moved_box[2] - moved_box[0]))
    ty = int(moved_box[1] + 0.50 * (moved_box[3] - moved_box[1]))
    moved[ty - 16 : ty + 16, tx - 16 : tx + 16] = (30, 30, 220)

    loc = locate_touch_in_roi(moved, moved_box, ref_roi)
    assert loc is not None
    u_px, v_px, u_norm, v_norm = loc
    assert abs(u_px - tx) < 12 and abs(v_px - ty) < 12
    assert 0.15 < u_norm < 0.38 and 0.38 < v_norm < 0.62


def test_camera_mapper_blueprint():
    pytest.importorskip("rerun")
    from paxini_grip import tactile_mapper

    bp = tactile_mapper.build_mapper_blueprint([("Ring-Tip", "ring_tip"), ("Little-Tip", "little_tip")], with_camera=True)
    assert bp is not None
    strips = tactile_mapper._hud_corner_strips(100, 80, 300, 240)
    assert len(strips) == 8

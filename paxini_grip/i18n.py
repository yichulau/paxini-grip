"""Localisation catalogue for Worker Mode: English (``en``), Mandarin (``zh``), Bahasa Malaysia (``ms``)
and Bahasa Indonesia (``id`` / ``id-ID``).

Single source of truth for every worker-facing string:

- All canonical Phase 1 :data:`paxini_grip.worker_hardware.PROMPT_KEYS`
  (connect glove, calibrate, pinch, release, recorded, try again, safety guidance).
- Worker Mode HUD labels, status badges, batch selection prompts, quality / error
  guidance, undo / correction confirmations, audio cue labels and sync statuses.

Usage::

    from paxini_grip.i18n import t
    t("pinch_bread", "zh")                       # -> "请轻轻捏住面包。"
    t("task_progress", "ms", done=12, target=50) # -> "12 / 50 spesimen"

Rules:
- ``t()`` never crashes the live worker loop on an unknown or unsupported
  *language*: it cleanly falls back to English. Unknown *keys* raise ``KeyError``
  (programming error, caught by the unit-test parity checks).
- :func:`missing_translations` / :func:`assert_catalog_complete` let tests assert
  100% key parity and non-empty strings across ``en``, ``zh``, ``ms`` and ``id``.
- Bahasa Indonesia (``id``) is written in natural, everyday Indonesian for factory
  workers and is never a copy of the Bahasa Malaysia strings (no ``sila`` / ``cuba`` /
  ``berjaya`` / ``sambungkan`` false friends; enforced by ``tests/test_i18n_indonesian.py``).
- The built-in fallback stays English (``DEFAULT_LANGUAGE``); Indonesian deployments set
  ``PAXINI_DEFAULT_LANGUAGE=id-ID`` (see :mod:`paxini_grip.language_prefs`).
"""
from __future__ import annotations

from typing import Dict, List, Mapping, Optional, Tuple

DEFAULT_LANGUAGE = "en"
SUPPORTED_LANGUAGES: Tuple[str, ...] = ("en", "zh", "ms", "id")

# BCP-47 tags shown to admins / used for docs (``id`` -> ``id-ID``).
LANGUAGE_TAGS: Dict[str, str] = {"en": "en", "zh": "zh-CN", "ms": "ms-MY", "id": "id-ID"}

LANGUAGE_ALIASES: Dict[str, str] = {
    "en": "en",
    "en_us": "en",
    "en_gb": "en",
    "english": "en",
    "zh": "zh",
    "zh_cn": "zh",
    "zh_hans": "zh",
    "zh_sg": "zh",
    "zh_my": "zh",
    "cn": "zh",
    "chinese": "zh",
    "mandarin": "zh",
    "ms": "ms",
    "ms_my": "ms",
    "bm": "ms",
    "malay": "ms",
    "bahasa": "ms",
    "bahasa_malaysia": "ms",
    "bahasa_melayu": "ms",
    "melayu": "ms",
    "id": "id",
    "id_id": "id",
    "in": "id",  # legacy ISO 639 / Java locale code for Indonesian
    "in_id": "id",
    "ind": "id",
    "indonesian": "id",
    "indonesia": "id",
    "bahasa_indonesia": "id",
}

# ---------------------------------------------------------------------------
# English (canonical) catalogue
# ---------------------------------------------------------------------------

_EN: Dict[str, str] = {
    # ---- Phase 1 canonical PROMPT_KEYS (must stay in sync with worker_hardware) ----
    "connect_glove": "Please connect your glove.",
    "glove_connected": "Glove connected.",
    "hold_hand_open": "Hold your hand open and keep still.",
    "calibration_complete": "Calibration complete.",
    "pinch_bread": "Please gently pinch the bread.",
    "release_bread": "Please release the bread.",
    "sample_recorded": "Sample recorded successfully.",
    "try_again": "Please try again.",
    "pressure_detected_release": (
        "Pressure detected on glove. Open your hand, release the bread, and try again."
    ),
    "hand_moved_retry": (
        "Hand moved during calibration. Hold your hand open and keep still, then please try again."
    ),
    "sensor_fault_check": "Sensor fault detected. Check the glove cables and please try again.",
    "missing_finger": (
        "A fingertip sensor is missing. Check the glove cables and please try again."
    ),
    "baseline_drift": (
        "Sensor baseline has drifted. Stop immediately and call the supervisor. Do not recalibrate."
    ),
    "reconnecting_glove": "Glove disconnected. Reconnecting — please connect your glove.",
    "sampling_rate_warning": (
        "Glove data rate is outside the expected range. Check the USB data cable."
    ),
    # ---- Worker Mode HUD labels ----
    "app_title": "Paxini Grip · Worker Mode",
    "admin_title": "Administrator / Diagnostic Mode",
    "view_worker": "Worker",
    "view_tactile": "Live touch",
    "view_diagnostics": "Diagnostics",
    "hud_instruction": "Instruction",
    "hud_glove_status": "Glove",
    "hud_calibration_status": "Calibration",
    "hud_product": "Product",
    "hud_batch": "Batch",
    "hud_condition": "Verified condition",
    "hud_task": "Task",
    "hud_specimen": "Next specimen",
    "hud_accepted": "Accepted samples",
    "hud_saved": "Saved recordings",
    "hud_training_eligible": "Training-eligible",
    "hud_rejected": "Rejected samples",
    "hud_today": "Today's progress",
    "hud_sync": "Cloud sync",
    "hud_sync_last_ok": "Last upload",
    "hud_sync_error_detail": "Upload issue",
    "hud_last_result": "Last result",
    "hud_sensor_health": "Sensor health",
    "hud_piece_progress": "Piece & touch",
    "hud_collection_protocol": "Collection protocol",
    "hud_shortcuts": "Shortcuts",
    "hud_language": "Language",
    "value_none": "—",
    "task_progress": "{done} / {target} specimens",
    "piece_touch_progress": "Piece {piece} · {age_h}h · Touch {touch}/{touches_target}",
    "today_progress": "{accepted} accepted · {rejected} rejected today",
    # ---- Status badges ----
    "status_glove_connected": "Connected",
    "status_glove_reconnecting": "Reconnecting",
    "status_glove_disconnected": "Disconnected",
    "status_health_healthy": "Healthy",
    "status_health_degraded": "Check sensors",
    "status_health_fault": "Sensor fault",
    "status_cal_ready": "Ready",
    "status_cal_calibrating": "Calibrating",
    "status_cal_drift_warning": "Drift warning",
    "status_cal_required": "Recalibration required",
    "status_sync_synced": "Synced",
    "status_sync_queued_offline": "Queued offline ({count})",
    "status_sync_syncing": "Syncing",
    "status_sync_error": "Sync error — data kept safely on this computer",
    "status_sync_error_pending": "Sync error ({count} pending) — data kept safely on this computer",
    "status_sync_disabled": "Saved on this computer",
    "status_sync_disabled_pending": "Not uploaded ({count} pending) — sync not configured",
    "status_paused": "Paused",
    "status_batch_complete": "Batch complete",
    "alert_missing_finger": "Fingertip missing",
    "alert_baseline_drift": "Baseline drift",
    "alert_dead_taxel": "Weak finger sensor — check glove",
    "alert_stuck_baseline": "Sensor not at zero — stop immediately and call the supervisor. Do not recalibrate",
    "pre_shift_sensor_blocked": "Sensor missing: {sensors}.",
    "pre_shift_sensor_blocked_detail": "Recording blocked until all sensors respond ({sensors}). Check glove cables.",
    "protocol_interleave_prompt": (
        "Mix bread types and freshness within each calibration and batch — do not record only one class."
    ),
    "protocol_rotation_prompt": (
        "Rotate gloves ({gloves}), operators, and bakeries across sessions."
    ),
    "single_class_interleave_warning": (
        "Same class repeated ({count}x). Interleave a different bread type or freshness next."
    ),
    "piece_touch_limit_reached": "Piece limit reached ({limit}/{limit}). Switch piece.",
    "piece_touch_limit_detail": (
        "Piece {piece} reached {limit} touches this session. Switch bread and confirm to continue."
    ),
    "change_bread_prompt": "Switch to the next bread.",
    "change_bread_detail": "{limit}/{limit} pinches done. Switch bread, then press 'Bread changed'.",
    "bread_changed_ready": "Bread changed. Ready to pinch.",
    "specimen_age_required": "Age required (AGE_H). Enter AGE_H.",
    "specimen_age_required_detail": (
        "Cannot record {piece} without AGE_H for a stale or aged batch. Provide AGE_H=24/48/72."
    ),
    "storage_age_unknown": "unknown",
    "schedule_missing_supervisor": "No task schedule. Ask your supervisor.",
    "schedule_missing_supervisor_detail": (
        "Collection is blocked to prevent mislabelled data. Ask your supervisor to install the task schedule."
    ),
    "all_tasks_complete": "All tasks complete!",
    "alert_recalibration_refused_under_load": (
        "Recalibration refused: the glove is under pressure. Open your hand and release the bread first."
    ),
    # ---- Batch selection prompts ----
    "batch_none_selected": "No batch selected.",
    "batch_scan_prompt": "No task schedule. Ask your supervisor.",
    "batch_select_prompt": "Press 'Next task' to begin.",
    "batch_selected": "Task {batch_id} ready: {product}.",
    "batch_resumed": "Task {batch_id} resumed at sample {index}.",
    "batch_complete": "Task complete! {target} samples done. Press Next task.",
    "batch_invalid_code": "Batch code not recognised. Ask your supervisor.",
    "batch_conflict": "This batch code conflicts with the verified batch record. Ask your supervisor.",
    "batch_not_ready_no_record": "Sample not recorded: press 'Next task' first.",
    "task_unknown": "Task {task_id} is not in today's schedule.",
    "no_assigned_tasks": "No assigned tasks are left. Ask your supervisor.",
    # ---- Quality / error guidance ----
    "sample_saved_degraded": "Saved (needs review for training).",
    "sample_rejected": "Sample rejected.",
    "quality_too_light": "The pinch was too light. Please pinch a little firmer.",
    "quality_too_short": "The pinch was too short. Hold the pinch for a moment, then release.",
    "quality_too_long": "The pinch was too long. Pinch, then release within a few seconds.",
    "quality_too_hard": "The pinch was too hard. Please pinch more gently.",
    "quality_one_finger": "Only one fingertip touched. Pinch with all fingertips.",
    "quality_incomplete_release": "Release the bread fully before the next pinch.",
    "quality_sensor_fault": "Sensor problem during the sample. Check the glove cables.",
    "next_specimen": "Next: specimen {index} of {target}.",
    # ---- Undo / correction / supervisor confirmations ----
    "confirm_saved": "Sample confirmed.",
    "undo_done": "Last sample undone. Specimen {specimen_id} will be recorded again.",
    "undo_rejected_done": "Last rejected attempt removed.",
    "undo_nothing": "Nothing to undo.",
    "undo_failed": "Could not undo the last sample: dataset record is missing or unreadable. Ask your supervisor.",
    "correction_saved": "Correction saved for specimen {specimen_id}.",
    "supervisor_verified": "Supervisor {supervisor_id} verified batch {batch_id}.",
    "paused": "Paused. Press P to continue.",
    "resumed": "Continuing.",
    "language_switched": "Language: {language}",
    "shortcuts_help": "N next task · C bread changed · U undo · R recalibrate · P pause · L language",
    # ---- Audio cue labels ----
    "audio_connected": "Glove connected sound",
    "audio_calibrated": "Calibration complete sound",
    "audio_sample_accepted": "Sample accepted sound",
    "audio_sample_rejected": "Sample rejected sound",
    "audio_batch_complete": "Batch complete sound",
    "audio_error": "Error sound",
    "audio_undo": "Undo sound",
    "audio_scan": "Batch scanned sound",
    # ---- Verified condition labels (bread QUALITY, never product identity) ----
    "condition_verified_fresh": "Independently verified fresh",
    "condition_verified_stale": "Independently verified stale",
    "condition_verified_underproofed": "Independently verified underproofed",
    "condition_verified_overproofed": "Independently verified overproofed",
    "condition_verified_soft": "Independently verified soft",
    "condition_verified_firm": "Independently verified firm",
    # ---- Large on-screen control buttons ----
    "button_next_task": "Next task",
    "button_undo": "Undo",
    "button_recalibrate": "Recalibrate",
    "button_pause": "Pause",
    "button_resume": "Resume",
    "button_language": "Language",
    "button_confirm": "Confirm",
    "button_changed_bread": "Bread changed",
    "scan_manual_prompt": "Scan or type the batch code, then press Enter: ",
    # ---- Section 6 Collection-First Pilot Mode banner / experimental feedback ----
    "pilot_banner_title": "🧪 PILOT DATA COLLECTION MODE",
    "pilot_banner_objective": (
        "Objective: collect clean, independently labelled physical recordings."
    ),
    "pilot_banner_disclaimer": (
        "Live model predictions are EXPERIMENTAL FEEDBACK ONLY. "
        "Never use them for production pass/fail quality decisions."
    ),
    "hud_model_feedback": "Model feedback (experimental)",
    "model_feedback_value": (
        "{label} · {confidence}% — experimental feedback only, not a production decision"
    ),
    # ---- Hands-free voice workflow cues / shift lifecycle ----
    "hold_pinch": "Hold for one and a half seconds.",
    "next_bread": "Go on to the next bread.",
    "all_data_sent": "All data sent successfully.",
    "shift_complete": "Today's work is complete.",
    "batch_ready": "Batch ready.",
    # ---- First-launch language selector ----
    "choose_language": "Choose your language",
    "choose_language_hint": "Tap a language button below.",
    "language_saved": "Language saved: {language}",
    # ---- Language names ----
    "language_name": "English",
}

# ---------------------------------------------------------------------------
# Mandarin Chinese (Simplified)
# ---------------------------------------------------------------------------

_ZH: Dict[str, str] = {
    "connect_glove": "请连接您的手套。",
    "glove_connected": "手套已连接。",
    "hold_hand_open": "请张开手并保持不动。",
    "calibration_complete": "校准完成。",
    "pinch_bread": "请轻轻捏住面包。",
    "release_bread": "请松开面包。",
    "sample_recorded": "样本记录成功。",
    "try_again": "请重试。",
    "pressure_detected_release": "检测到手套受压。请张开手、松开面包，然后重试。",
    "hand_moved_retry": "校准期间手部移动。请张开手并保持不动，然后重试。",
    "sensor_fault_check": "检测到传感器故障。请检查手套线缆，然后重试。",
    "missing_finger": "缺少一个指尖传感器。请检查手套线缆，然后重试。",
    "baseline_drift": "传感器基线已漂移。请立即停止并呼叫主管。不要重新校准。",
    "reconnecting_glove": "手套已断开。正在重新连接——请连接您的手套。",
    "sampling_rate_warning": "手套数据速率超出预期范围。请检查 USB 数据线。",
    "app_title": "Paxini Grip · 工人模式",
    "admin_title": "管理员 / 诊断模式",
    "view_worker": "工人",
    "view_tactile": "实时触觉",
    "view_diagnostics": "诊断",
    "hud_instruction": "操作提示",
    "hud_glove_status": "手套",
    "hud_calibration_status": "校准",
    "hud_product": "产品",
    "hud_batch": "批次",
    "hud_condition": "已验证状态",
    "hud_task": "任务",
    "hud_specimen": "下一个样品",
    "hud_accepted": "已接受样本",
    "hud_saved": "已保存记录",
    "hud_training_eligible": "可用于训练",
    "hud_rejected": "已拒绝样本",
    "hud_today": "今日进度",
    "hud_sync": "云同步",
    "hud_sync_last_ok": "上次上传",
    "hud_sync_error_detail": "上传问题",
    "hud_last_result": "上次结果",
    "hud_sensor_health": "传感器状态",
    "hud_piece_progress": "样品与触碰",
    "hud_collection_protocol": "采集规范",
    "hud_shortcuts": "快捷键",
    "hud_language": "语言",
    "value_none": "—",
    "task_progress": "{done} / {target} 个样品",
    "piece_touch_progress": "第 {piece} 个 · {age_h}小时 · 第 {touch}/{touches_target} 次",
    "today_progress": "今日已接受 {accepted} 个 · 已拒绝 {rejected} 个",
    "status_glove_connected": "已连接",
    "status_glove_reconnecting": "正在重新连接",
    "status_glove_disconnected": "未连接",
    "status_health_healthy": "正常",
    "status_health_degraded": "请检查传感器",
    "status_health_fault": "传感器故障",
    "status_cal_ready": "就绪",
    "status_cal_calibrating": "正在校准",
    "status_cal_drift_warning": "漂移警告",
    "status_cal_required": "需要重新校准",
    "status_sync_synced": "已同步",
    "status_sync_queued_offline": "离线排队中（{count}）",
    "status_sync_syncing": "正在同步",
    "status_sync_error": "同步出错——数据已安全保存在本机",
    "status_sync_error_pending": "同步出错（{count} 条待同步）——数据已安全保存在本机",
    "status_sync_disabled": "已保存在本机",
    "status_sync_disabled_pending": "未上传（{count} 条待同步）——尚未配置云同步",
    "status_paused": "已暂停",
    "status_batch_complete": "批次已完成",
    "alert_missing_finger": "缺少指尖",
    "alert_baseline_drift": "基线漂移",
    "alert_dead_taxel": "指尖传感器偏弱——请检查手套",
    "alert_stuck_baseline": "传感器未归零——请立即停止并呼叫主管。不要重新校准",
    "pre_shift_sensor_blocked": "缺少传感器：{sensors}。",
    "pre_shift_sensor_blocked_detail": "所有预期传感器响应前已阻止录制（{sensors}）。请检查手套线缆。",
    "protocol_interleave_prompt": "每次校准和每个批次请穿插不同面包种类与新鲜度，不要整批只录同一类别。",
    "protocol_rotation_prompt": "请在不同场次间轮换手套（{gloves}）、操作员和面包店。",
    "single_class_interleave_warning": "同一类别已连续录制 {count} 次。请穿插其他面包种类或新鲜度。",
    "piece_touch_limit_reached": "该样品已达 {limit}/{limit} 次上限，请更换样品。",
    "piece_touch_limit_detail": "样品 {piece} 本场已达 {limit} 次触碰上限。请更换面包并确认继续。",
    "change_bread_prompt": "请换到下一个面包。",
    "change_bread_detail": "当前面包已完成 {limit}/{limit} 次按压。换好后请按“已更换面包”。",
    "bread_changed_ready": "已更换面包，请继续采集。",
    "specimen_age_required": "需要填写存放时长（AGE_H）。",
    "specimen_age_required_detail": "陈化或熟成批次必须提供 AGE_H 才能录制 {piece}（如 AGE_H=24/48/72）。",
    "storage_age_unknown": "未知",
    "schedule_missing_supervisor": "未找到任务计划。请联系主管。",
    "schedule_missing_supervisor_detail": "为防止标签错误，已阻止采集。请让主管安装任务计划。",
    "all_tasks_complete": "所有任务已完成！",
    "alert_recalibration_refused_under_load": "已拒绝重新校准：手套正在受压。请先张开手并松开面包。",
    "batch_none_selected": "尚未选择批次。",
    "batch_scan_prompt": "未找到任务计划。请联系主管。",
    "batch_select_prompt": "请按“下一个任务”开始。",
    "batch_selected": "已选择任务 {batch_id}：{product}。",
    "batch_resumed": "任务 {batch_id} 已从第 {index} 个样品继续。",
    "batch_complete": "任务完成！已记录 {target} 个样品。请按“下一个任务”。",
    "batch_invalid_code": "无法识别批次码。请询问主管。",
    "batch_conflict": "该批次码与已验证的批次记录冲突。请询问主管。",
    "batch_not_ready_no_record": "样本未记录：请先按“下一个任务”。",
    "task_unknown": "任务 {task_id} 不在今日计划中。",
    "no_assigned_tasks": "没有剩余的已分配任务。请询问主管。",
    "sample_saved_degraded": "已保存（训练前需审核）。",
    "sample_rejected": "样本被拒绝。",
    "quality_too_light": "捏得太轻了。请稍微用力一点。",
    "quality_too_short": "捏的时间太短。请保持片刻后再松开。",
    "quality_too_long": "捏的时间太长。请捏住后在几秒内松开。",
    "quality_too_hard": "捏得太用力了。请更轻一些。",
    "quality_one_finger": "只有一个指尖接触到。请用所有指尖捏住。",
    "quality_incomplete_release": "请先完全松开面包，然后再捏。",
    "quality_sensor_fault": "采样时传感器出现问题。请检查手套线缆。",
    "next_specimen": "下一个：第 {index} 个样品，共 {target} 个。",
    "confirm_saved": "样本已确认。",
    "undo_done": "已撤销上一个样本。样品 {specimen_id} 将重新记录。",
    "undo_rejected_done": "已删除上一次被拒绝的尝试。",
    "undo_nothing": "没有可撤销的内容。",
    "undo_failed": "无法撤销上一个样本：数据集记录缺失或无法读取。请询问主管。",
    "correction_saved": "已保存样品 {specimen_id} 的更正。",
    "supervisor_verified": "主管 {supervisor_id} 已验证批次 {batch_id}。",
    "paused": "已暂停。按 P 继续。",
    "resumed": "继续。",
    "language_switched": "语言：{language}",
    "shortcuts_help": "N 下一个任务 · C 已更换面包 · U 撤销 · R 重新校准 · P 暂停 · L 语言",
    "audio_connected": "手套连接提示音",
    "audio_calibrated": "校准完成提示音",
    "audio_sample_accepted": "样本接受提示音",
    "audio_sample_rejected": "样本拒绝提示音",
    "audio_batch_complete": "批次完成提示音",
    "audio_error": "错误提示音",
    "audio_undo": "撤销提示音",
    "audio_scan": "批次扫描提示音",
    "condition_verified_fresh": "已独立验证：新鲜",
    "condition_verified_stale": "已独立验证：陈旧",
    "condition_verified_underproofed": "已独立验证：发酵不足",
    "condition_verified_overproofed": "已独立验证：发酵过度",
    "condition_verified_soft": "已独立验证：松软",
    "condition_verified_firm": "已独立验证：紧实",
    "button_next_task": "下一个任务",
    "button_undo": "撤销",
    "button_recalibrate": "重新校准",
    "button_pause": "暂停",
    "button_resume": "继续",
    "button_language": "语言",
    "button_confirm": "确认",
    "button_changed_bread": "已更换面包",
    "scan_manual_prompt": "请扫描或输入批次码，然后按回车：",
    "pilot_banner_title": "🧪 试点数据采集模式",
    "pilot_banner_objective": "当前目标：采集干净、经独立标注的真实物理记录。",
    "pilot_banner_disclaimer": "实时模型预测仅为实验性反馈，绝不能用于生产合格/不合格质量判定。",
    "hud_model_feedback": "模型反馈（实验性）",
    "model_feedback_value": "{label} · {confidence}%——仅为实验性反馈，并非生产判定",
    "hold_pinch": "保持一秒半。",
    "next_bread": "请继续下一个面包。",
    "all_data_sent": "所有数据已成功发送。",
    "shift_complete": "今天的工作已完成。",
    "batch_ready": "批次已就绪。",
    "choose_language": "请选择语言",
    "choose_language_hint": "请点击下方的语言按钮。",
    "language_saved": "已保存语言：{language}",
    "language_name": "中文",
}

# ---------------------------------------------------------------------------
# Bahasa Malaysia
# ---------------------------------------------------------------------------

_MS: Dict[str, str] = {
    "connect_glove": "Sila sambungkan sarung tangan anda.",
    "glove_connected": "Sarung tangan telah disambungkan.",
    "hold_hand_open": "Buka tangan anda dan jangan bergerak.",
    "calibration_complete": "Kalibrasi selesai.",
    "pinch_bread": "Sila picit roti dengan perlahan.",
    "release_bread": "Sila lepaskan roti.",
    "sample_recorded": "Sampel berjaya direkodkan.",
    "try_again": "Sila cuba lagi.",
    "pressure_detected_release": (
        "Tekanan dikesan pada sarung tangan. Buka tangan anda, lepaskan roti, dan cuba lagi."
    ),
    "hand_moved_retry": (
        "Tangan bergerak semasa kalibrasi. Buka tangan anda dan jangan bergerak, kemudian sila cuba lagi."
    ),
    "sensor_fault_check": "Kerosakan sensor dikesan. Periksa kabel sarung tangan dan sila cuba lagi.",
    "missing_finger": (
        "Satu sensor hujung jari tidak dikesan. Periksa kabel sarung tangan dan sila cuba lagi."
    ),
    "baseline_drift": (
        "Garis dasar sensor telah berubah. Berhenti serta-merta dan panggil penyelia. Jangan kalibrasi semula."
    ),
    "reconnecting_glove": (
        "Sarung tangan terputus. Menyambung semula — sila sambungkan sarung tangan anda."
    ),
    "sampling_rate_warning": (
        "Kadar data sarung tangan di luar julat yang dijangka. Periksa kabel data USB."
    ),
    "app_title": "Paxini Grip · Mod Pekerja",
    "admin_title": "Mod Pentadbir / Diagnostik",
    "view_worker": "Pekerja",
    "view_tactile": "Sentuhan langsung",
    "view_diagnostics": "Diagnostik",
    "hud_instruction": "Arahan",
    "hud_glove_status": "Sarung tangan",
    "hud_calibration_status": "Kalibrasi",
    "hud_product": "Produk",
    "hud_batch": "Kelompok",
    "hud_condition": "Keadaan disahkan",
    "hud_task": "Tugasan",
    "hud_specimen": "Spesimen seterusnya",
    "hud_accepted": "Sampel diterima",
    "hud_saved": "Rakaman disimpan",
    "hud_training_eligible": "Layak latihan",
    "hud_rejected": "Sampel ditolak",
    "hud_today": "Kemajuan hari ini",
    "hud_sync": "Penyegerakan awan",
    "hud_sync_last_ok": "Muat naik terakhir",
    "hud_sync_error_detail": "Isu muat naik",
    "hud_last_result": "Keputusan terakhir",
    "hud_sensor_health": "Kesihatan sensor",
    "hud_piece_progress": "Kepingan & sentuhan",
    "hud_collection_protocol": "Protokol kutipan",
    "hud_shortcuts": "Pintasan",
    "hud_language": "Bahasa",
    "value_none": "—",
    "task_progress": "{done} / {target} spesimen",
    "piece_touch_progress": "Kepingan {piece} · {age_h}j · Sentuhan {touch}/{touches_target}",
    "today_progress": "{accepted} diterima · {rejected} ditolak hari ini",
    "status_glove_connected": "Disambungkan",
    "status_glove_reconnecting": "Menyambung semula",
    "status_glove_disconnected": "Tidak disambungkan",
    "status_health_healthy": "Sihat",
    "status_health_degraded": "Semak sensor",
    "status_health_fault": "Sensor rosak",
    "status_cal_ready": "Sedia",
    "status_cal_calibrating": "Sedang dikalibrasi",
    "status_cal_drift_warning": "Amaran anjakan",
    "status_cal_required": "Kalibrasi semula diperlukan",
    "status_sync_synced": "Telah disegerakkan",
    "status_sync_queued_offline": "Dalam giliran luar talian ({count})",
    "status_sync_syncing": "Sedang menyegerak",
    "status_sync_error": "Ralat penyegerakan — data disimpan dengan selamat dalam komputer ini",
    "status_sync_error_pending": "Ralat penyegerakan ({count} menunggu) — data disimpan selamat dalam komputer ini",
    "status_sync_disabled": "Disimpan dalam komputer ini",
    "status_sync_disabled_pending": "Belum dimuat naik ({count} menunggu) — penyegerakan belum dikonfigurasi",
    "status_paused": "Dijeda",
    "status_batch_complete": "Kelompok selesai",
    "alert_missing_finger": "Hujung jari tiada",
    "alert_baseline_drift": "Anjakan garis dasar",
    "alert_dead_taxel": "Sensor jari lemah — semak sarung tangan",
    "alert_stuck_baseline": "Sensor tidak sifar — berhenti serta-merta dan panggil penyelia. Jangan kalibrasi semula",
    "pre_shift_sensor_blocked": "Sensor tiada: {sensors}.",
    "pre_shift_sensor_blocked_detail": "Rakaman disekat sehingga semua sensor bertindak balas ({sensors}). Periksa kabel sarung tangan.",
    "protocol_interleave_prompt": (
        "Selang-selikan jenis roti dan kesegaran dalam setiap kalibrasi dan kelompok — jangan rekod satu kelas sahaja."
    ),
    "protocol_rotation_prompt": (
        "Gilirkan sarung tangan ({gloves}), pengendali dan kedai roti antara sesi."
    ),
    "single_class_interleave_warning": (
        "Kelas sama berulang ({count}x). Selang-selikan jenis roti atau kesegaran lain."
    ),
    "piece_touch_limit_reached": "Had kepingan dicapai ({limit}/{limit}). Tukar kepingan.",
    "piece_touch_limit_detail": (
        "Kepingan {piece} telah mencapai had {limit} sentuhan sesi ini. Tukar roti dan sahkan untuk teruskan."
    ),
    "change_bread_prompt": "Tukar ke roti seterusnya.",
    "change_bread_detail": "Sudah {limit}/{limit} cubitan. Tukar roti, lalu tekan 'Sudah tukar roti'.",
    "bread_changed_ready": "Roti telah ditukar. Sedia untuk mencubit.",
    "specimen_age_required": "Umur diperlukan (AGE_H). Masukkan AGE_H.",
    "specimen_age_required_detail": (
        "Tidak boleh merekod {piece} tanpa AGE_H untuk kelompok basi/berumur. Berikan AGE_H=24/48/72."
    ),
    "storage_age_unknown": "tidak diketahui",
    "schedule_missing_supervisor": "Tiada jadual tugasan. Hubungi penyelia.",
    "schedule_missing_supervisor_detail": (
        "Pengumpulan disekat bagi mengelakkan salah label. Minta penyelia memasang jadual tugasan."
    ),
    "all_tasks_complete": "Semua tugasan selesai!",
    "alert_recalibration_refused_under_load": (
        "Kalibrasi semula ditolak: sarung tangan sedang ditekan. Buka tangan dan lepaskan roti dahulu."
    ),
    "batch_none_selected": "Tiada kelompok dipilih.",
    "batch_scan_prompt": "Tiada jadual tugasan. Hubungi penyelia.",
    "batch_select_prompt": "Tekan 'Tugasan seterusnya' untuk bermula.",
    "batch_selected": "Tugasan {batch_id} dipilih: {product}.",
    "batch_resumed": "Tugasan {batch_id} disambung semula pada spesimen {index}.",
    "batch_complete": "Tugasan selesai! {target} spesimen direkodkan. Tekan Tugasan seterusnya.",
    "batch_invalid_code": "Kod kelompok tidak dikenali. Tanya penyelia anda.",
    "batch_conflict": "Kod kelompok ini bercanggah dengan rekod kelompok yang disahkan. Tanya penyelia anda.",
    "batch_not_ready_no_record": "Sampel tidak direkodkan: tekan 'Tugasan seterusnya' dahulu.",
    "task_unknown": "Tugasan {task_id} tiada dalam jadual hari ini.",
    "no_assigned_tasks": "Tiada lagi tugasan yang ditetapkan. Tanya penyelia anda.",
    "sample_saved_degraded": "Disimpan (perlu semakan latihan).",
    "sample_rejected": "Sampel ditolak.",
    "quality_too_light": "Picitan terlalu ringan. Sila picit sedikit lebih kuat.",
    "quality_too_short": "Picitan terlalu singkat. Tahan picitan seketika, kemudian lepaskan.",
    "quality_too_long": "Picitan terlalu lama. Picit, kemudian lepaskan dalam beberapa saat.",
    "quality_too_hard": "Picitan terlalu kuat. Sila picit dengan lebih perlahan.",
    "quality_one_finger": "Hanya satu hujung jari menyentuh. Picit dengan semua hujung jari.",
    "quality_incomplete_release": "Lepaskan roti sepenuhnya sebelum picitan seterusnya.",
    "quality_sensor_fault": "Masalah sensor semasa sampel. Periksa kabel sarung tangan.",
    "next_specimen": "Seterusnya: spesimen {index} daripada {target}.",
    "confirm_saved": "Sampel disahkan.",
    "undo_done": "Sampel terakhir dibatalkan. Spesimen {specimen_id} akan direkodkan semula.",
    "undo_rejected_done": "Cubaan terakhir yang ditolak telah dibuang.",
    "undo_nothing": "Tiada apa-apa untuk dibatalkan.",
    "undo_failed": "Tidak dapat membatalkan sampel terakhir: rekod set data tiada atau tidak boleh dibaca. Tanya penyelia anda.",
    "correction_saved": "Pembetulan disimpan untuk spesimen {specimen_id}.",
    "supervisor_verified": "Penyelia {supervisor_id} telah mengesahkan kelompok {batch_id}.",
    "paused": "Dijeda. Tekan P untuk meneruskan.",
    "resumed": "Diteruskan.",
    "language_switched": "Bahasa: {language}",
    "shortcuts_help": "N tugasan seterusnya · C sudah tukar roti · U batal · R kalibrasi semula · P jeda · L bahasa",
    "audio_connected": "Bunyi sarung tangan disambungkan",
    "audio_calibrated": "Bunyi kalibrasi selesai",
    "audio_sample_accepted": "Bunyi sampel diterima",
    "audio_sample_rejected": "Bunyi sampel ditolak",
    "audio_batch_complete": "Bunyi kelompok selesai",
    "audio_error": "Bunyi ralat",
    "audio_undo": "Bunyi batal",
    "audio_scan": "Bunyi kelompok diimbas",
    "condition_verified_fresh": "Disahkan secara bebas: segar",
    "condition_verified_stale": "Disahkan secara bebas: basi",
    "condition_verified_underproofed": "Disahkan secara bebas: kurang naik",
    "condition_verified_overproofed": "Disahkan secara bebas: terlebih naik",
    "condition_verified_soft": "Disahkan secara bebas: lembut",
    "condition_verified_firm": "Disahkan secara bebas: pejal",
    "button_next_task": "Tugasan seterusnya",
    "button_undo": "Batal",
    "button_recalibrate": "Kalibrasi semula",
    "button_pause": "Jeda",
    "button_resume": "Teruskan",
    "button_language": "Bahasa",
    "button_confirm": "Sahkan",
    "button_changed_bread": "Sudah tukar roti",
    "scan_manual_prompt": "Imbas atau taip kod kelompok, kemudian tekan Enter: ",
    "pilot_banner_title": "🧪 MOD PENGUMPULAN DATA PERINTIS",
    "pilot_banner_objective": (
        "Objektif: kumpul rakaman fizikal yang bersih dan dilabel secara bebas."
    ),
    "pilot_banner_disclaimer": (
        "Ramalan model secara langsung ialah MAKLUM BALAS PERCUBAAN SAHAJA. "
        "Jangan sekali-kali gunakannya untuk keputusan kualiti lulus/gagal pengeluaran."
    ),
    "hud_model_feedback": "Maklum balas model (percubaan)",
    "model_feedback_value": (
        "{label} · {confidence}% — maklum balas percubaan sahaja, bukan keputusan pengeluaran"
    ),
    "hold_pinch": "Tahan selama satu setengah saat.",
    "next_bread": "Teruskan ke roti seterusnya.",
    "all_data_sent": "Semua data berjaya dihantar.",
    "shift_complete": "Kerja hari ini selesai.",
    "batch_ready": "Kelompok sedia.",
    "choose_language": "Pilih bahasa anda",
    "choose_language_hint": "Tekan butang bahasa di bawah.",
    "language_saved": "Bahasa disimpan: {language}",
    "language_name": "Bahasa Melayu",
}

# ---------------------------------------------------------------------------
# Bahasa Indonesia (id-ID) — natural everyday Indonesian for factory workers.
# NEVER copy Bahasa Malaysia here (no sila / cuba / berjaya / sambungkan / imbas /
# kelompok / penyelia / ralat / butang / tetapan / paparan / peranti).
# ---------------------------------------------------------------------------

_ID: Dict[str, str] = {
    # ---- Phase 1 canonical prompts (spoken verbatim by the offline voice guide) ----
    "connect_glove": "Silakan hubungkan sarung tangan.",
    "glove_connected": "Sarung tangan terhubung.",
    "hold_hand_open": "Buka tangan dan jangan bergerak.",
    "calibration_complete": "Kalibrasi berhasil.",
    "pinch_bread": "Cubit roti perlahan.",
    "release_bread": "Lepaskan roti.",
    "sample_recorded": "Sampel berhasil direkam.",
    "try_again": "Silakan coba lagi.",
    "pressure_detected_release": (
        "Sarung tangan sedang tertekan. Buka tangan, lepaskan roti, lalu coba lagi."
    ),
    "hand_moved_retry": (
        "Tangan bergerak saat kalibrasi. Buka tangan dan jangan bergerak, lalu coba lagi."
    ),
    "sensor_fault_check": "Ada masalah pada sensor. Periksa kabel sarung tangan, lalu coba lagi.",
    "missing_finger": (
        "Satu sensor ujung jari tidak terbaca. Periksa kabel sarung tangan, lalu coba lagi."
    ),
    "baseline_drift": (
        "Garis dasar sensor bergeser. Berhenti segera dan panggil supervisor. Jangan kalibrasi ulang."
    ),
    "reconnecting_glove": "Sarung tangan terlepas. Silakan hubungkan sarung tangan.",
    "sampling_rate_warning": "Data sarung tangan tidak lancar. Periksa kabel data USB.",
    # ---- Worker Mode HUD labels ----
    "app_title": "Paxini Grip · Mode Pekerja",
    "admin_title": "Mode Admin / Diagnostik",
    "view_worker": "Pekerja",
    "view_tactile": "Sentuhan langsung",
    "view_diagnostics": "Diagnostik",
    "hud_instruction": "Petunjuk",
    "hud_glove_status": "Sarung tangan",
    "hud_calibration_status": "Kalibrasi",
    "hud_product": "Produk",
    "hud_batch": "Batch",
    "hud_condition": "Kondisi terverifikasi",
    "hud_task": "Tugas",
    "hud_specimen": "Sampel berikutnya",
    "hud_accepted": "Sampel diterima",
    "hud_saved": "Rekaman tersimpan",
    "hud_training_eligible": "Siap pelatihan",
    "hud_rejected": "Sampel ditolak",
    "hud_today": "Hasil hari ini",
    "hud_sync": "Kirim data",
    "hud_sync_last_ok": "Terakhir terkirim",
    "hud_sync_error_detail": "Kendala kirim",
    "hud_last_result": "Hasil terakhir",
    "hud_sensor_health": "Kondisi sensor",
    "hud_piece_progress": "Roti & sentuhan",
    "hud_collection_protocol": "Aturan pengumpulan",
    "hud_shortcuts": "Tombol pintas",
    "hud_language": "Bahasa",
    "value_none": "—",
    "task_progress": "{done} / {target} sampel",
    "piece_touch_progress": "Roti {piece} · {age_h} jam · Sentuhan {touch}/{touches_target}",
    "today_progress": "Hari ini: {accepted} tersimpan · {rejected} ditolak",
    # ---- Status badges ----
    "status_glove_connected": "Terhubung",
    "status_glove_reconnecting": "Menghubungkan ulang",
    "status_glove_disconnected": "Tidak terhubung",
    "status_health_healthy": "Baik",
    "status_health_degraded": "Periksa sensor",
    "status_health_fault": "Sensor bermasalah",
    "status_cal_ready": "Siap",
    "status_cal_calibrating": "Sedang kalibrasi",
    "status_cal_drift_warning": "Peringatan: sensor bergeser",
    "status_cal_required": "Perlu kalibrasi ulang",
    "status_sync_synced": "Semua data terkirim",
    "status_sync_queued_offline": "Tersimpan, menunggu internet ({count})",
    "status_sync_syncing": "Sedang mengirim data",
    "status_sync_error": "Gagal mengirim — data tetap aman di komputer ini",
    "status_sync_error_pending": "Gagal kirim ({count} menunggu) — data tetap aman di komputer ini",
    "status_sync_disabled": "Tersimpan di komputer ini",
    "status_sync_disabled_pending": "Belum terkirim ({count} menunggu) — unggah belum aktif",
    "status_paused": "Dijeda",
    "status_batch_complete": "Batch selesai",
    "alert_missing_finger": "Ujung jari tidak terbaca",
    "alert_baseline_drift": "Sensor bergeser",
    "alert_dead_taxel": "Sensor jari melemah — periksa sarung tangan",
    "alert_stuck_baseline": "Sensor tidak nol — berhenti segera dan panggil supervisor. Jangan kalibrasi ulang",
    "pre_shift_sensor_blocked": "Sensor tidak terbaca: {sensors}.",
    "pre_shift_sensor_blocked_detail": "Rekaman diblokir sampai semua sensor merespons ({sensors}). Periksa kabel sarung tangan.",
    "protocol_interleave_prompt": (
        "Campur jenis roti dan tingkat kesegaran di tiap kalibrasi serta sesi — jangan satu jenis saja."
    ),
    "protocol_rotation_prompt": (
        "Gilir sarung tangan ({gloves}), operator, dan toko roti di tiap sesi."
    ),
    "single_class_interleave_warning": (
        "Kelas sama berulang ({count}x). Campur jenis roti atau kesegaran lain sekarang."
    ),
    "piece_touch_limit_reached": "Batas {limit}/{limit} tercapai. Ganti roti.",
    "piece_touch_limit_detail": (
        "Potongan {piece} sudah {limit} sentuhan. Ganti roti lalu tekan 'Sudah ganti roti'."
    ),
    "change_bread_prompt": "Ganti ke roti berikutnya.",
    "change_bread_detail": "Sudah {limit}/{limit} cubitan. Ganti roti lalu tekan 'Sudah ganti roti'.",
    "bread_changed_ready": "Roti sudah diganti. Silakan cubit.",
    "specimen_age_required": "Umur wajib diisi (AGE_H). Isi AGE_H.",
    "specimen_age_required_detail": (
        "Tidak bisa merekam {piece} tanpa AGE_H untuk batch basi/berumur. Isi AGE_H=24/48/72."
    ),
    "storage_age_unknown": "belum diketahui",
    "schedule_missing_supervisor": "Belum ada jadwal tugas. Hubungi supervisor.",
    "schedule_missing_supervisor_detail": (
        "Pengumpulan diblokir agar data tidak salah label. Minta supervisor memasang jadwal tugas."
    ),
    "all_tasks_complete": "Semua tugas selesai!",
    "alert_recalibration_refused_under_load": (
        "Kalibrasi ulang belum bisa: sarung tangan tertekan. Buka tangan, lepaskan roti dulu."
    ),
    # ---- Batch selection prompts ----
    "batch_none_selected": "Belum ada batch yang dipilih.",
    "batch_scan_prompt": "Belum ada jadwal tugas. Hubungi supervisor.",
    "batch_select_prompt": "Tekan 'Tugas berikutnya' untuk mulai.",
    "batch_selected": "Tugas {batch_id} siap: {product}.",
    "batch_resumed": "Tugas {batch_id} dilanjutkan dari sampel {index}.",
    "batch_complete": "Tugas selesai! {target} sampel. Tekan Tugas berikutnya.",
    "batch_invalid_code": "Kode batch tidak dikenali. Hubungi supervisor.",
    "batch_conflict": "Kode batch ini tidak cocok dengan catatan batch. Hubungi supervisor.",
    "batch_not_ready_no_record": "Sampel tidak direkam: tekan 'Tugas berikutnya'.",
    "task_unknown": "Tugas {task_id} tidak ada di jadwal hari ini.",
    "no_assigned_tasks": "Tidak ada tugas lagi. Tanya supervisor.",
    # ---- Quality / error guidance ----
    "sample_saved_degraded": "Tersimpan (belum siap pelatihan).",
    "sample_rejected": "Sampel ditolak.",
    "quality_too_light": "Cubitan terlalu pelan. Cubit sedikit lebih kuat.",
    "quality_too_short": "Cubitan terlalu cepat. Tahan sebentar, lalu lepaskan.",
    "quality_too_long": "Cubitan terlalu lama. Cubit, lalu lepaskan dalam beberapa detik.",
    "quality_too_hard": "Cubitan terlalu keras. Cubit lebih lembut.",
    "quality_one_finger": "Hanya satu ujung jari yang menyentuh. Cubit dengan semua ujung jari.",
    "quality_incomplete_release": "Lepaskan roti sepenuhnya, lalu coba lagi.",
    "quality_sensor_fault": "Sensor bermasalah saat merekam. Periksa kabel sarung tangan.",
    "next_specimen": "Berikutnya: sampel {index} dari {target}.",
    # ---- Undo / correction / supervisor confirmations ----
    "confirm_saved": "Sampel sudah dikonfirmasi.",
    "undo_done": "Sampel terakhir dibatalkan. Sampel {specimen_id} akan direkam ulang.",
    "undo_rejected_done": "Percobaan terakhir yang ditolak sudah dihapus.",
    "undo_nothing": "Tidak ada yang bisa dibatalkan.",
    "undo_failed": "Sampel terakhir tidak bisa dibatalkan karena datanya rusak. Tanya supervisor.",
    "correction_saved": "Koreksi untuk sampel {specimen_id} sudah disimpan.",
    "supervisor_verified": "Supervisor {supervisor_id} sudah memverifikasi batch {batch_id}.",
    "paused": "Dijeda. Tekan P untuk melanjutkan.",
    "resumed": "Dilanjutkan.",
    "language_switched": "Bahasa: {language}",
    "shortcuts_help": "N tugas berikutnya · C sudah ganti roti · U batal · R kalibrasi ulang · P jeda · L bahasa",
    # ---- Audio cue labels ----
    "audio_connected": "Bunyi sarung tangan terhubung",
    "audio_calibrated": "Bunyi kalibrasi berhasil",
    "audio_sample_accepted": "Bunyi sampel diterima",
    "audio_sample_rejected": "Bunyi sampel ditolak",
    "audio_batch_complete": "Bunyi batch selesai",
    "audio_error": "Bunyi kesalahan",
    "audio_undo": "Bunyi batal",
    "audio_scan": "Bunyi batch dipindai",
    # ---- Verified condition labels (bread QUALITY, never product identity) ----
    "condition_verified_fresh": "Terverifikasi: segar",
    "condition_verified_stale": "Terverifikasi: basi",
    "condition_verified_underproofed": "Terverifikasi: kurang mengembang",
    "condition_verified_overproofed": "Terverifikasi: terlalu mengembang",
    "condition_verified_soft": "Terverifikasi: lembut",
    "condition_verified_firm": "Terverifikasi: padat",
    # ---- Large on-screen control buttons ----
    "button_next_task": "Tugas berikutnya",
    "button_undo": "Batal",
    "button_recalibrate": "Kalibrasi ulang",
    "button_pause": "Jeda",
    "button_resume": "Lanjutkan",
    "button_language": "Bahasa",
    "button_confirm": "Konfirmasi",
    "button_changed_bread": "Sudah ganti roti",
    "scan_manual_prompt": "Pindai atau ketik kode batch, lalu tekan Enter: ",
    # ---- Collection-First Pilot Mode banner / experimental feedback ----
    "pilot_banner_title": "🧪 MODE PENGUMPULAN DATA UJI COBA",
    "pilot_banner_objective": (
        "Tujuan: mengumpulkan rekaman fisik yang bersih dan diberi label secara independen."
    ),
    "pilot_banner_disclaimer": (
        "Prediksi model secara langsung HANYA UMPAN BALIK UJI COBA. "
        "Jangan pernah dipakai untuk keputusan kualitas lulus/gagal produksi."
    ),
    "hud_model_feedback": "Umpan balik model (uji coba)",
    "model_feedback_value": (
        "{label} · {confidence}% — hanya umpan balik uji coba, bukan keputusan produksi"
    ),
    # ---- Hands-free voice workflow cues / shift lifecycle ----
    "hold_pinch": "Tahan selama satu setengah detik.",
    "next_bread": "Lanjutkan ke roti berikutnya.",
    "all_data_sent": "Semua data berhasil dikirim.",
    "shift_complete": "Pekerjaan hari ini selesai.",
    "batch_ready": "Batch siap.",
    # ---- First-launch language selector ----
    "choose_language": "Pilih bahasa Anda",
    "choose_language_hint": "Tekan tombol bahasa di bawah.",
    "language_saved": "Bahasa disimpan: {language}",
    "language_name": "Bahasa Indonesia",
}

CATALOG: Dict[str, Dict[str, str]] = {"en": _EN, "zh": _ZH, "ms": _MS, "id": _ID}


class _SafeFormatDict(dict):
    """Leave unknown ``{placeholders}`` visible instead of raising inside the live HUD."""

    def __missing__(self, key: str) -> str:  # pragma: no cover - trivial
        return "{" + key + "}"


def is_supported_language(lang: Optional[str]) -> bool:
    if lang is None:
        return False
    key = str(lang).strip().lower().replace("-", "_").replace(" ", "_")
    return LANGUAGE_ALIASES.get(key) in SUPPORTED_LANGUAGES


def normalize_language(lang: Optional[str], *, strict: bool = False) -> str:
    """Map a language code or alias (``"BM"``, ``"zh-CN"``, ``"id-ID"``) to ``en`` / ``zh`` / ``ms`` / ``id``.

    Unsupported languages fall back to English unless ``strict=True`` (then ``ValueError``).
    """
    if lang is None or not str(lang).strip():
        if strict:
            raise ValueError("Language code must be non-empty (supported: en, zh, ms, id)")
        return DEFAULT_LANGUAGE
    key = str(lang).strip().lower().replace("-", "_").replace(" ", "_")
    resolved = LANGUAGE_ALIASES.get(key)
    if resolved in SUPPORTED_LANGUAGES:
        return resolved
    if strict:
        raise ValueError(
            f"Unsupported language {lang!r}; supported languages: {', '.join(SUPPORTED_LANGUAGES)}"
        )
    return DEFAULT_LANGUAGE


def validate_language(lang: str) -> str:
    """Strict validation used by CLI / provisioning (raises ``ValueError``)."""
    return normalize_language(lang, strict=True)


def t(key: str, lang: Optional[str] = DEFAULT_LANGUAGE, /, **kwargs: object) -> str:
    """Translate ``key`` into ``lang`` with clean fallback to English.

    Raises ``KeyError`` only when ``key`` does not exist in the English catalogue.
    """
    if key not in _EN:
        raise KeyError(f"Unknown i18n key {key!r}")
    code = normalize_language(lang)
    template = CATALOG.get(code, _EN).get(key) or _EN[key]
    if kwargs:
        try:
            return template.format_map(_SafeFormatDict({k: v for k, v in kwargs.items()}))
        except (ValueError, IndexError):
            return template
    return template


def language_tag(lang: Optional[str]) -> str:
    """BCP-47 tag for a (normalised) language code, e.g. ``"id"`` -> ``"id-ID"``."""
    return LANGUAGE_TAGS[normalize_language(lang)]


def has_key(key: str) -> bool:
    return key in _EN


def all_keys() -> Tuple[str, ...]:
    return tuple(_EN.keys())


def next_language(lang: Optional[str]) -> str:
    """Cycle ``en -> zh -> ms -> id -> en`` (single-key language switch)."""
    code = normalize_language(lang)
    idx = SUPPORTED_LANGUAGES.index(code)
    return SUPPORTED_LANGUAGES[(idx + 1) % len(SUPPORTED_LANGUAGES)]


def prompt_overrides_for(lang: Optional[str]) -> Dict[str, str]:
    """Localised overrides for :class:`SafeCalibrationManager(prompt_overrides=...)`."""
    from .worker_hardware import PROMPT_KEYS

    return {key: t(key, lang) for key in PROMPT_KEYS}


def missing_translations(
    catalog: Optional[Mapping[str, Mapping[str, str]]] = None,
) -> Dict[str, List[str]]:
    """Return ``{lang: [problem keys]}`` for missing, extra, empty, or placeholder-mismatched strings."""
    import string

    cat = catalog if catalog is not None else CATALOG
    base = cat.get("en", {})
    problems: Dict[str, List[str]] = {}

    def fields(s: str) -> set:
        return {f for _, f, _, _ in string.Formatter().parse(s) if f}

    for lang in SUPPORTED_LANGUAGES:
        table = cat.get(lang, {})
        issues: List[str] = []
        for key, en_text in base.items():
            val = table.get(key)
            if val is None:
                issues.append(f"missing:{key}")
            elif not str(val).strip():
                issues.append(f"empty:{key}")
            elif fields(str(val)) != fields(str(en_text)):
                issues.append(f"placeholders:{key}")
        for key in table:
            if key not in base:
                issues.append(f"extra:{key}")
        if issues:
            problems[lang] = issues
    return problems


def assert_catalog_complete() -> None:
    """Raise ``AssertionError`` unless en/zh/ms/id have 100% key parity and non-empty strings."""
    from .worker_hardware import PROMPT_KEYS

    problems = missing_translations()
    missing_prompts = [k for k in PROMPT_KEYS if k not in _EN]
    if missing_prompts:
        problems.setdefault("en", []).extend(f"missing_prompt_key:{k}" for k in missing_prompts)
    if problems:
        raise AssertionError(f"Incomplete i18n catalogue: {problems}")


__all__ = [
    "CATALOG",
    "DEFAULT_LANGUAGE",
    "LANGUAGE_ALIASES",
    "LANGUAGE_TAGS",
    "SUPPORTED_LANGUAGES",
    "all_keys",
    "assert_catalog_complete",
    "has_key",
    "is_supported_language",
    "language_tag",
    "missing_translations",
    "next_language",
    "normalize_language",
    "prompt_overrides_for",
    "t",
    "validate_language",
]

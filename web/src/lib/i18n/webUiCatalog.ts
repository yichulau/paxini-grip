/**
 * Web collector UI strings (Phase 2 worker UX), merged into `CATALOG`.
 *
 * Kept separate from the Worker Mode keys extracted from `paxini_grip/i18n.py`
 * so those stay a 1:1 copy. Every key must exist in all four languages with the
 * same `{placeholders}` (enforced by `tests/capture.test.ts`).
 */

export const WEB_UI_CATALOG = {
  en: {
    web_subtitle: "Web collector",
    web_collection_only:
      "Collection only: records labelled bread pinches and uploads them. No model is trained or changed on this page.",
    web_demo_badge: "DEMO",
    web_dismiss: "Dismiss",
    web_step_connect: "Connect glove",
    web_step_calibrate: "Calibrate",
    web_step_labels: "Ground-truth labels",
    web_step_record: "Record pinches",
    web_step_upload: "Upload",
    web_unsupported_title: "This browser cannot connect to the glove",
    web_unsupported_mobile:
      "Phones and tablets are not supported. Use a Windows, macOS or Linux laptop with Google Chrome or Microsoft Edge.",
    web_insecure_context:
      "The glove only works on a secure page (https://) or on localhost. Open the official collector link.",
    web_unsupported_still: "You can still try Demo mode and upload recordings saved earlier on this computer.",
    web_connect_hint_cable:
      "Plug the glove's High-Speed board into this laptop with a USB-C data cable (not a charge-only cable).",
    web_connect_hint_click: "Click Connect Glove and choose the Paxini device in the browser's list.",
    web_connect_hint_close_other: "Close desktop Worker Mode or any other tab that uses the glove first.",
    web_connecting: "Connecting…",
    web_reconnect: "Reconnect glove",
    web_connected_detail: "{fingers} fingertips ({names}) · firmware {firmware}",
    web_rate_label: "Data rate",
    web_glove_lost:
      "Glove disconnected. Plug the USB cable back in: it reconnects automatically, or click Reconnect glove. Calibrate again before recording.",
    web_sensor_warning:
      "The glove reported sensor warning {code}. Recording continues with the healthy fingertips; check the fingertip cables.",
    web_err_no_port_selected: "No glove was selected. Click Connect Glove again and choose the Paxini device.",
    web_err_permission:
      "The browser blocked access to the glove. Allow serial port access for this site, then try again.",
    web_err_port_busy:
      "The glove is already in use by another tab or program (for example desktop Worker Mode). Close it, then click Connect Glove again.",
    web_err_no_response:
      "The glove did not answer. Check that the cable is a USB data cable, unplug and re-plug the board, then try again.",
    web_err_no_fingers: "The board reports no fingertip sensors. Check the fingertip ribbon cables, then reconnect.",
    web_err_stalled:
      "No data from the glove for a few seconds. Unplug and re-plug the USB cable, then click Reconnect glove.",
    web_err_generic: "Something went wrong: {message}",
    web_calibrate_hint_open: "Open your hand fully.",
    web_calibrate_hint_free_air:
      "Hold it in the air: fingertips must not touch the bread, the bag, the table or each other.",
    web_calibrate_hint_still: "Keep still and click Calibrate. It takes about one second.",
    web_calibrated_at: "(at {time})",
    web_calibrate_needed: "Calibrate the glove with your hand open in the air.",
    web_labels_hint_verified:
      "Only choose labels that were independently verified (batch ticket or supervisor).",
    web_labels_hint_never_guess: "Never guess, and never judge by touch.",
    web_labels_ready: "Ready",
    web_labels_incomplete: "Incomplete",
    web_task_freshness: "Freshness",
    web_task_product_identity: "Product identity",
    web_choose: "Choose…",
    web_freshness_not_verified: "Not verified",
    web_batch_id_hint: "As printed on the batch ticket.",
    web_operator_hint:
      "Your worker code, e.g. worker_07. Never your name or email: it is replaced by a pseudonym.",
    web_label_required_batch: "Enter the batch ID.",
    web_label_invalid_batch: "Batch ID may only use letters, numbers, - _ and . (no spaces).",
    web_label_required_operator: "Enter your worker code.",
    web_label_invalid_operator: "Use your worker code (letters, numbers, - _ .), not your name or email.",
    web_label_required_product: "Choose the product.",
    web_label_required_freshness: "Choose the verified freshness.",
    web_labels_needed: "Complete the ground-truth labels.",
    web_labels_changed_paused:
      "Labels changed, so recording was paused. Check the labels, then press Start recording.",
    web_press_start: "Press Start recording when the bread is ready.",
    web_recording_on: "Recording",
    web_recording_as: "Recording as: {labels} · next specimen {specimen}",
    web_start_recording: "Start recording",
    web_record_one_bread_rule:
      "One pinch per bread. After each accepted pinch, move on to the next bread.",
    web_last_result_accepted:
      "{specimen_id} · peak {peak} N · {drops} crust crack(s) · {area} mm² · {seconds} s contact",
    web_pinch_interrupted: "The pinch in progress was discarded. Pinch the same bread again.",
    web_saving_failed:
      "Could not save the recording in this browser: {message}. Free up disk space, then pinch again.",
    web_live_waiting: "Waiting for glove data…",
    web_live_aria: "Live fingertip pressure map",
    web_meter_force: "Force now: {value} N",
    web_meter_range: "Accepted peak: {min}–{max} N",
    web_metric_force: "Force",
    web_metric_shear: "Shear",
    web_metric_area: "Contact area",
    web_metric_pressure: "Peak pressure",
    web_simulate_soft: "Simulate soft pinch",
    web_simulate_firm: "Simulate firm pinch",
    web_undo_uploaded:
      "That recording was already uploaded, so it cannot be undone here. Tell your supervisor.",
    web_public_notice_title: "Uploads are public.",
    web_public_notice_body:
      "Uploaded recordings are published to a public Hugging Face dataset that anyone on the internet can download:",
    web_public_ack: "I understand that uploaded recordings are public.",
    web_access_secret_hint:
      "Ask your supervisor. This is not a Hugging Face token: never paste a Hugging Face token here.",
    web_access_secret_required: "Enter the upload access secret.",
    web_err_hf_token:
      "This looks like a Hugging Face or other API token. Do not enter it here. Enter the upload access secret from your supervisor.",
    web_auto_upload: "Upload automatically 20 seconds after the last recording (Undo works until then)",
    web_upload_waiting: "{count} recording(s) waiting on this computer.",
    web_upload_need_ack: "Tick the public-dataset box to upload.",
    web_upload_progress: "Uploading part {part} of {total}…",
    web_download_backup: "Download backup (.zip)",
    web_backup_hint:
      "Backup saves a copy of unsent recordings to a file. They stay in the upload queue.",
    web_upload_partial: "Uploaded {done} recording(s); {left} still waiting. Press Upload now to retry.",
    web_upload_err_auth:
      "The upload access secret was rejected. Check it with your supervisor. Recordings are kept on this computer.",
    web_upload_err_server:
      "The upload service is not set up yet. Recordings are kept on this computer. Tell your supervisor.",
    web_upload_err_hf_upstream:
      "The upload server could not write to the dataset (server or Hugging Face configuration issue). Recordings are kept on this computer. Tell your supervisor.",
    web_upload_err_too_large:
      "A recording is too large to upload. It is kept on this computer: use Download backup and give the file to your supervisor.",
    web_upload_err_offline:
      "No internet connection. Recordings are kept on this computer and will be sent when the connection returns.",
    web_upload_err_rejected:
      "The server refused the upload: {message}. Recordings are kept on this computer. Tell your supervisor.",
    web_upload_err_generic:
      "Upload failed: {message}. Recordings are kept on this computer. Press Upload now to retry.",
    web_service_ready: "Service ready",
    web_service_checking: "Checking service…",
    web_service_not_configured: "Service not set up",
    web_service_unreachable: "Service unreachable",
    web_pending_title: "Recordings on this computer",
    web_pending_empty: "No recordings waiting.",
    web_col_time: "Time",
    web_col_specimen: "Specimen",
    web_col_label: "Labels",
    web_col_status: "Status",
    web_status_waiting: "Waiting to upload",
    web_status_failed: "Not sent yet ({attempts} tries): {error}",
    web_status_undone: "Undone (uploaded for audit, excluded from training)",
    web_status_demo: "Demo only, never uploaded",
    web_restored_pending:
      "{count} unsent recording(s) from an earlier session were found on this computer. They will be sent with your next upload.",
    web_storage_unavailable:
      "This browser cannot save recordings (private window or blocked storage). Use a normal Chrome or Edge window.",
    web_demo_upload_disabled: "Demo mode: recordings stay in this browser and can never be uploaded.",
    web_demo_count: "{count} demo recording(s) in this browser.",
    web_demo_real_waiting: "{count} real recording(s) are waiting: exit demo to upload them.",
    web_clear_demo: "Clear demo recordings",
    web_exit_demo: "Exit demo",
    web_rerun_loading: "Starting the Rerun 3D viewer…",
    web_rerun_error_title: "The Rerun 3D viewer could not start.",
    web_rerun_error_gpu:
      "This browser has no WebGPU or WebGL 2 graphics. In Chrome or Edge, turn on Settings → System → “Use graphics acceleration when available”, then reload.",
    web_rerun_error_detail: "Details: {message}",
    web_rerun_reload: "Reload page",
    web_shift_label: "Shift",
    web_shortcuts_label: "Shortcuts:",
    web_shortcut_pause: "start / pause",
  },
  zh: {
    web_subtitle: "网页采集器",
    web_collection_only: "仅用于数据采集：记录带标签的面包捏压数据并上传。本页面不会训练或更改任何模型。",
    web_demo_badge: "演示",
    web_dismiss: "关闭",
    web_step_connect: "连接手套",
    web_step_calibrate: "校准",
    web_step_labels: "真实标签",
    web_step_record: "记录捏压",
    web_step_upload: "上传",
    web_unsupported_title: "此浏览器无法连接手套",
    web_unsupported_mobile:
      "不支持手机和平板。请在 Windows、macOS 或 Linux 笔记本电脑上使用 Google Chrome 或 Microsoft Edge。",
    web_insecure_context: "手套只能在安全页面（https://）或 localhost 上使用。请打开官方采集器链接。",
    web_unsupported_still: "您仍可试用演示模式，并上传此前保存在本电脑上的记录。",
    web_connect_hint_cable: "用 USB-C 数据线（不是仅充电线）将手套的高速通信板连接到这台笔记本电脑。",
    web_connect_hint_click: "点击“连接手套”，在浏览器列表中选择 Paxini 设备。",
    web_connect_hint_close_other: "请先关闭桌面版工人模式或其他正在使用手套的标签页。",
    web_connecting: "正在连接…",
    web_reconnect: "重新连接手套",
    web_connected_detail: "{fingers} 个指尖（{names}）· 固件 {firmware}",
    web_rate_label: "数据速率",
    web_glove_lost: "手套已断开。请重新插入 USB 线：会自动重新连接，或点击“重新连接手套”。记录前请重新校准。",
    web_sensor_warning: "手套报告传感器警告 {code}。将继续使用正常的指尖记录；请检查指尖排线。",
    web_err_no_port_selected: "未选择手套。请再次点击“连接手套”并选择 Paxini 设备。",
    web_err_permission: "浏览器阻止了对手套的访问。请允许此网站访问串口，然后重试。",
    web_err_port_busy: "手套正被其他标签页或程序（例如桌面版工人模式）占用。请关闭后再点击“连接手套”。",
    web_err_no_response: "手套没有响应。请确认使用的是 USB 数据线，拔下并重新插入通信板，然后重试。",
    web_err_no_fingers: "通信板未检测到指尖传感器。请检查指尖排线，然后重新连接。",
    web_err_stalled: "数秒内未收到手套数据。请拔下并重新插入 USB 线，然后点击“重新连接手套”。",
    web_err_generic: "出现问题：{message}",
    web_calibrate_hint_open: "完全张开手。",
    web_calibrate_hint_free_air: "将手悬空：指尖不能接触面包、纸袋、桌面，也不能互相接触。",
    web_calibrate_hint_still: "保持不动并点击“校准”，大约需要一秒。",
    web_calibrated_at: "（{time}）",
    web_calibrate_needed: "请张开手悬空，校准手套。",
    web_labels_hint_verified: "只能选择经过独立核实的标签（批次单或主管确认）。",
    web_labels_hint_never_guess: "切勿猜测，也不要凭手感判断。",
    web_labels_ready: "已就绪",
    web_labels_incomplete: "未完成",
    web_task_freshness: "新鲜度",
    web_task_product_identity: "产品类型",
    web_choose: "请选择…",
    web_freshness_not_verified: "未核实",
    web_batch_id_hint: "按批次单上印的编号填写。",
    web_operator_hint: "您的工号，例如 worker_07。不要填写姓名或邮箱：系统会替换为匿名代号。",
    web_label_required_batch: "请输入批次号。",
    web_label_invalid_batch: "批次号只能使用字母、数字以及 - _ .（不能有空格）。",
    web_label_required_operator: "请输入您的工号。",
    web_label_invalid_operator: "请使用工号（字母、数字、- _ .），不要填写姓名或邮箱。",
    web_label_required_product: "请选择产品。",
    web_label_required_freshness: "请选择已核实的新鲜度。",
    web_labels_needed: "请填写完整的真实标签。",
    web_labels_changed_paused: "标签已更改，记录已暂停。请检查标签后按“开始记录”。",
    web_press_start: "面包准备好后，请按“开始记录”。",
    web_recording_on: "记录中",
    web_recording_as: "当前记录：{labels} · 下一个样品 {specimen}",
    web_start_recording: "开始记录",
    web_record_one_bread_rule: "每个面包只捏一次。每次捏压被接受后，请换下一个面包。",
    web_last_result_accepted: "{specimen_id} · 峰值 {peak} N · {drops} 次表皮碎裂 · {area} mm² · 接触 {seconds} 秒",
    web_pinch_interrupted: "进行中的捏压已作废。请再捏一次同一个面包。",
    web_saving_failed: "无法在此浏览器中保存记录：{message}。请释放磁盘空间后重新捏压。",
    web_live_waiting: "正在等待手套数据…",
    web_live_aria: "实时指尖压力图",
    web_meter_force: "当前力：{value} N",
    web_meter_range: "合格峰值：{min}–{max} N",
    web_metric_force: "力",
    web_metric_shear: "剪切力",
    web_metric_area: "接触面积",
    web_metric_pressure: "峰值压强",
    web_simulate_soft: "模拟轻捏",
    web_simulate_firm: "模拟重捏",
    web_undo_uploaded: "该记录已上传，无法在此撤销。请告知主管。",
    web_public_notice_title: "上传内容是公开的。",
    web_public_notice_body: "上传的记录会发布到公开的 Hugging Face 数据集，互联网上任何人都可以下载：",
    web_public_ack: "我了解上传的记录是公开的。",
    web_access_secret_hint: "请向主管索取。这不是 Hugging Face 令牌：切勿在此粘贴 Hugging Face 令牌。",
    web_access_secret_required: "请输入上传访问密钥。",
    web_err_hf_token: "这看起来像 Hugging Face 或其他 API 令牌。请勿在此输入，请输入主管提供的上传访问密钥。",
    web_auto_upload: "最后一次记录 20 秒后自动上传（在此之前可以撤销）",
    web_upload_waiting: "本电脑上有 {count} 条记录等待上传。",
    web_upload_need_ack: "请勾选公开数据集确认框后再上传。",
    web_upload_progress: "正在上传第 {part} / {total} 部分…",
    web_download_backup: "下载备份 (.zip)",
    web_backup_hint: "备份会把未发送的记录另存为文件，它们仍保留在上传队列中。",
    web_upload_partial: "已上传 {done} 条记录；还有 {left} 条等待上传。请按“立即上传”重试。",
    web_upload_err_auth: "上传访问密钥被拒绝。请与主管核对。记录仍保存在本电脑上。",
    web_upload_err_server: "上传服务尚未配置。记录仍保存在本电脑上。请告知主管。",
    web_upload_err_hf_upstream: "上传服务器无法写入数据集（服务器或 Hugging Face 配置问题）。记录仍保存在本电脑上。请告知主管。",
    web_upload_err_too_large: "有一条记录太大，无法上传。它仍保存在本电脑上：请使用“下载备份”并把文件交给主管。",
    web_upload_err_offline: "没有网络连接。记录仍保存在本电脑上，网络恢复后会自动发送。",
    web_upload_err_rejected: "服务器拒绝了上传：{message}。记录仍保存在本电脑上。请告知主管。",
    web_upload_err_generic: "上传失败：{message}。记录仍保存在本电脑上。请按“立即上传”重试。",
    web_service_ready: "服务就绪",
    web_service_checking: "正在检查服务…",
    web_service_not_configured: "服务未配置",
    web_service_unreachable: "无法连接服务",
    web_pending_title: "本电脑上的记录",
    web_pending_empty: "没有等待上传的记录。",
    web_col_time: "时间",
    web_col_specimen: "样品",
    web_col_label: "标签",
    web_col_status: "状态",
    web_status_waiting: "等待上传",
    web_status_failed: "尚未发送（已尝试 {attempts} 次）：{error}",
    web_status_undone: "已撤销（上传用于审计，不用于训练）",
    web_status_demo: "仅演示，永不上传",
    web_restored_pending: "在本电脑上发现之前会话中 {count} 条未发送的记录。它们会在下次上传时一并发送。",
    web_storage_unavailable: "此浏览器无法保存记录（无痕窗口或存储被阻止）。请使用普通的 Chrome 或 Edge 窗口。",
    web_demo_upload_disabled: "演示模式：记录只保存在此浏览器中，永远不能上传。",
    web_demo_count: "此浏览器中有 {count} 条演示记录。",
    web_demo_real_waiting: "有 {count} 条真实记录等待上传：请退出演示后上传。",
    web_clear_demo: "清除演示记录",
    web_exit_demo: "退出演示",
    web_rerun_loading: "正在启动 Rerun 3D 查看器…",
    web_rerun_error_title: "Rerun 3D 查看器无法启动。",
    web_rerun_error_gpu:
      "此浏览器不支持 WebGPU 或 WebGL 2 图形。请在 Chrome 或 Edge 中打开“设置 → 系统 → 使用图形加速（如果可用）”，然后重新加载。",
    web_rerun_error_detail: "详情：{message}",
    web_rerun_reload: "重新加载页面",
    web_shift_label: "班次",
    web_shortcuts_label: "快捷键：",
    web_shortcut_pause: "开始 / 暂停",
  },
  ms: {
    web_subtitle: "Pengumpul web",
    web_collection_only:
      "Pengumpulan sahaja: merakam picitan roti berlabel dan memuat naiknya. Tiada model dilatih atau diubah di halaman ini.",
    web_demo_badge: "DEMO",
    web_dismiss: "Tutup",
    web_step_connect: "Sambung sarung tangan",
    web_step_calibrate: "Kalibrasi",
    web_step_labels: "Label sebenar",
    web_step_record: "Rakam picitan",
    web_step_upload: "Muat naik",
    web_unsupported_title: "Pelayar ini tidak boleh bersambung dengan sarung tangan",
    web_unsupported_mobile:
      "Telefon dan tablet tidak disokong. Gunakan komputer riba Windows, macOS atau Linux dengan Google Chrome atau Microsoft Edge.",
    web_insecure_context:
      "Sarung tangan hanya berfungsi pada halaman selamat (https://) atau localhost. Buka pautan pengumpul rasmi.",
    web_unsupported_still:
      "Anda masih boleh mencuba Mod Demo dan memuat naik rakaman yang disimpan sebelum ini di komputer ini.",
    web_connect_hint_cable:
      "Pasangkan papan High-Speed sarung tangan ke komputer riba ini dengan kabel data USB-C (bukan kabel cas sahaja).",
    web_connect_hint_click: "Klik Sambung Sarung Tangan dan pilih peranti Paxini dalam senarai pelayar.",
    web_connect_hint_close_other:
      "Tutup Mod Pekerja desktop atau tab lain yang menggunakan sarung tangan terlebih dahulu.",
    web_connecting: "Menyambung…",
    web_reconnect: "Sambung semula sarung tangan",
    web_connected_detail: "{fingers} hujung jari ({names}) · perisian tegar {firmware}",
    web_rate_label: "Kadar data",
    web_glove_lost:
      "Sarung tangan terputus. Pasang semula kabel USB: ia akan bersambung semula secara automatik, atau klik Sambung semula sarung tangan. Kalibrasi semula sebelum merakam.",
    web_sensor_warning:
      "Sarung tangan melaporkan amaran sensor {code}. Rakaman diteruskan dengan hujung jari yang sihat; periksa kabel hujung jari.",
    web_err_no_port_selected:
      "Tiada sarung tangan dipilih. Klik Sambung Sarung Tangan sekali lagi dan pilih peranti Paxini.",
    web_err_permission:
      "Pelayar menyekat akses kepada sarung tangan. Benarkan akses port bersiri untuk laman ini, kemudian cuba lagi.",
    web_err_port_busy:
      "Sarung tangan sedang digunakan oleh tab atau program lain (contohnya Mod Pekerja desktop). Tutupnya, kemudian klik Sambung Sarung Tangan sekali lagi.",
    web_err_no_response:
      "Sarung tangan tidak menjawab. Pastikan kabel ialah kabel data USB, cabut dan pasang semula papan, kemudian cuba lagi.",
    web_err_no_fingers:
      "Papan tidak mengesan sensor hujung jari. Periksa kabel reben hujung jari, kemudian sambung semula.",
    web_err_stalled:
      "Tiada data daripada sarung tangan selama beberapa saat. Cabut dan pasang semula kabel USB, kemudian klik Sambung semula sarung tangan.",
    web_err_generic: "Berlaku masalah: {message}",
    web_calibrate_hint_open: "Buka tangan anda sepenuhnya.",
    web_calibrate_hint_free_air:
      "Angkat di udara: hujung jari tidak boleh menyentuh roti, beg, meja atau satu sama lain.",
    web_calibrate_hint_still: "Jangan bergerak dan klik Kalibrasi. Ia mengambil kira-kira satu saat.",
    web_calibrated_at: "(pada {time})",
    web_calibrate_needed: "Kalibrasi sarung tangan dengan tangan terbuka di udara.",
    web_labels_hint_verified:
      "Pilih hanya label yang telah disahkan secara bebas (tiket kelompok atau penyelia).",
    web_labels_hint_never_guess: "Jangan sesekali meneka, dan jangan menilai dengan sentuhan.",
    web_labels_ready: "Sedia",
    web_labels_incomplete: "Belum lengkap",
    web_task_freshness: "Kesegaran",
    web_task_product_identity: "Identiti produk",
    web_choose: "Pilih…",
    web_freshness_not_verified: "Tidak disahkan",
    web_batch_id_hint: "Seperti yang dicetak pada tiket kelompok.",
    web_operator_hint:
      "Kod pekerja anda, cth. worker_07. Jangan guna nama atau e-mel: ia akan diganti dengan nama samaran.",
    web_label_required_batch: "Masukkan ID kelompok.",
    web_label_invalid_batch: "ID kelompok hanya boleh menggunakan huruf, nombor, - _ dan . (tanpa ruang).",
    web_label_required_operator: "Masukkan kod pekerja anda.",
    web_label_invalid_operator: "Gunakan kod pekerja anda (huruf, nombor, - _ .), bukan nama atau e-mel.",
    web_label_required_product: "Pilih produk.",
    web_label_required_freshness: "Pilih kesegaran yang disahkan.",
    web_labels_needed: "Lengkapkan label sebenar.",
    web_labels_changed_paused:
      "Label berubah, jadi rakaman dijeda. Semak label, kemudian tekan Mula merakam.",
    web_press_start: "Tekan Mula merakam apabila roti sudah sedia.",
    web_recording_on: "Merakam",
    web_recording_as: "Merakam sebagai: {labels} · spesimen seterusnya {specimen}",
    web_start_recording: "Mula merakam",
    web_record_one_bread_rule:
      "Satu picitan bagi setiap roti. Selepas setiap picitan diterima, teruskan ke roti seterusnya.",
    web_last_result_accepted:
      "{specimen_id} · puncak {peak} N · {drops} retakan kerak · {area} mm² · sentuhan {seconds} s",
    web_pinch_interrupted: "Picitan yang sedang berjalan telah dibuang. Picit roti yang sama sekali lagi.",
    web_saving_failed:
      "Tidak dapat menyimpan rakaman dalam pelayar ini: {message}. Kosongkan ruang cakera, kemudian picit sekali lagi.",
    web_live_waiting: "Menunggu data sarung tangan…",
    web_live_aria: "Peta tekanan hujung jari secara langsung",
    web_meter_force: "Daya sekarang: {value} N",
    web_meter_range: "Puncak diterima: {min}–{max} N",
    web_metric_force: "Daya",
    web_metric_shear: "Ricih",
    web_metric_area: "Luas sentuhan",
    web_metric_pressure: "Tekanan puncak",
    web_simulate_soft: "Simulasi picitan lembut",
    web_simulate_firm: "Simulasi picitan kuat",
    web_undo_uploaded:
      "Rakaman itu sudah dimuat naik, jadi tidak boleh dibatalkan di sini. Beritahu penyelia anda.",
    web_public_notice_title: "Muat naik adalah awam.",
    web_public_notice_body:
      "Rakaman yang dimuat naik diterbitkan ke set data Hugging Face awam yang boleh dimuat turun oleh sesiapa sahaja di internet:",
    web_public_ack: "Saya faham bahawa rakaman yang dimuat naik adalah awam.",
    web_access_secret_hint:
      "Minta daripada penyelia anda. Ini bukan token Hugging Face: jangan sekali-kali tampal token Hugging Face di sini.",
    web_access_secret_required: "Masukkan rahsia akses muat naik.",
    web_err_hf_token:
      "Ini kelihatan seperti token Hugging Face atau token API lain. Jangan masukkannya di sini. Masukkan rahsia akses muat naik daripada penyelia anda.",
    web_auto_upload: "Muat naik secara automatik 20 saat selepas rakaman terakhir (Batal masih boleh sehingga itu)",
    web_upload_waiting: "{count} rakaman sedang menunggu di komputer ini.",
    web_upload_need_ack: "Tandakan kotak set data awam untuk memuat naik.",
    web_upload_progress: "Memuat naik bahagian {part} daripada {total}…",
    web_download_backup: "Muat turun sandaran (.zip)",
    web_backup_hint:
      "Sandaran menyimpan salinan rakaman yang belum dihantar ke dalam fail. Rakaman kekal dalam baris gilir muat naik.",
    web_upload_partial:
      "{done} rakaman dimuat naik; {left} masih menunggu. Tekan Muat naik sekarang untuk mencuba lagi.",
    web_upload_err_auth:
      "Rahsia akses muat naik ditolak. Semak dengan penyelia anda. Rakaman disimpan di komputer ini.",
    web_upload_err_server:
      "Perkhidmatan muat naik belum disediakan. Rakaman disimpan di komputer ini. Beritahu penyelia anda.",
    web_upload_err_hf_upstream:
      "Pelayan muat naik tidak dapat menulis ke set data (masalah konfigurasi pelayan atau Hugging Face). Rakaman disimpan di komputer ini. Beritahu penyelia anda.",
    web_upload_err_too_large:
      "Satu rakaman terlalu besar untuk dimuat naik. Ia disimpan di komputer ini: gunakan Muat turun sandaran dan berikan fail itu kepada penyelia anda.",
    web_upload_err_offline:
      "Tiada sambungan internet. Rakaman disimpan di komputer ini dan akan dihantar apabila sambungan kembali.",
    web_upload_err_rejected:
      "Pelayan menolak muat naik: {message}. Rakaman disimpan di komputer ini. Beritahu penyelia anda.",
    web_upload_err_generic:
      "Muat naik gagal: {message}. Rakaman disimpan di komputer ini. Tekan Muat naik sekarang untuk mencuba lagi.",
    web_service_ready: "Perkhidmatan sedia",
    web_service_checking: "Menyemak perkhidmatan…",
    web_service_not_configured: "Perkhidmatan belum disediakan",
    web_service_unreachable: "Perkhidmatan tidak dapat dihubungi",
    web_pending_title: "Rakaman di komputer ini",
    web_pending_empty: "Tiada rakaman menunggu.",
    web_col_time: "Masa",
    web_col_specimen: "Spesimen",
    web_col_label: "Label",
    web_col_status: "Status",
    web_status_waiting: "Menunggu muat naik",
    web_status_failed: "Belum dihantar ({attempts} cubaan): {error}",
    web_status_undone: "Dibatalkan (dimuat naik untuk audit, dikecualikan daripada latihan)",
    web_status_demo: "Demo sahaja, tidak pernah dimuat naik",
    web_restored_pending:
      "{count} rakaman yang belum dihantar daripada sesi sebelumnya ditemui di komputer ini. Ia akan dihantar bersama muat naik anda yang seterusnya.",
    web_storage_unavailable:
      "Pelayar ini tidak dapat menyimpan rakaman (tetingkap peribadi atau storan disekat). Gunakan tetingkap Chrome atau Edge biasa.",
    web_demo_upload_disabled: "Mod demo: rakaman kekal dalam pelayar ini dan tidak boleh dimuat naik.",
    web_demo_count: "{count} rakaman demo dalam pelayar ini.",
    web_demo_real_waiting: "{count} rakaman sebenar sedang menunggu: keluar daripada demo untuk memuat naiknya.",
    web_clear_demo: "Padam rakaman demo",
    web_exit_demo: "Keluar demo",
    web_rerun_loading: "Memulakan pemapar 3D Rerun…",
    web_rerun_error_title: "Pemapar 3D Rerun tidak dapat dimulakan.",
    web_rerun_error_gpu:
      "Pelayar ini tiada grafik WebGPU atau WebGL 2. Dalam Chrome atau Edge, hidupkan Tetapan → Sistem → “Gunakan pecutan grafik apabila tersedia”, kemudian muat semula.",
    web_rerun_error_detail: "Butiran: {message}",
    web_rerun_reload: "Muat semula halaman",
    web_shift_label: "Syif",
    web_shortcuts_label: "Pintasan:",
    web_shortcut_pause: "mula / jeda",
  },
  id: {
    web_subtitle: "Pengumpul web",
    web_collection_only:
      "Hanya pengumpulan data: merekam cubitan roti berlabel lalu mengirimkannya. Tidak ada model yang dilatih atau diubah di halaman ini.",
    web_demo_badge: "DEMO",
    web_dismiss: "Tutup",
    web_step_connect: "Hubungkan sarung tangan",
    web_step_calibrate: "Kalibrasi",
    web_step_labels: "Label terverifikasi",
    web_step_record: "Rekam cubitan",
    web_step_upload: "Kirim",
    web_unsupported_title: "Browser ini tidak dapat terhubung ke sarung tangan",
    web_unsupported_mobile:
      "Ponsel dan tablet tidak didukung. Gunakan laptop Windows, macOS, atau Linux dengan Google Chrome atau Microsoft Edge.",
    web_insecure_context:
      "Sarung tangan hanya berfungsi di halaman aman (https://) atau localhost. Buka tautan pengumpul resmi.",
    web_unsupported_still:
      "Anda tetap bisa mencoba Mode Demo dan mengirim rekaman yang tersimpan sebelumnya di komputer ini.",
    web_connect_hint_cable:
      "Colokkan papan High-Speed sarung tangan ke laptop ini dengan kabel data USB-C (bukan kabel khusus pengisian daya).",
    web_connect_hint_click: "Klik Hubungkan Sarung Tangan lalu pilih perangkat Paxini di daftar browser.",
    web_connect_hint_close_other: "Tutup dulu Mode Pekerja desktop atau tab lain yang memakai sarung tangan.",
    web_connecting: "Menghubungkan…",
    web_reconnect: "Hubungkan ulang sarung tangan",
    web_connected_detail: "{fingers} ujung jari ({names}) · firmware {firmware}",
    web_rate_label: "Laju data",
    web_glove_lost:
      "Sarung tangan terputus. Colokkan kembali kabel USB: akan terhubung ulang otomatis, atau klik Hubungkan ulang sarung tangan. Kalibrasi ulang sebelum merekam.",
    web_sensor_warning:
      "Sarung tangan melaporkan peringatan sensor {code}. Perekaman berlanjut dengan ujung jari yang normal; periksa kabel ujung jari.",
    web_err_no_port_selected:
      "Tidak ada sarung tangan yang dipilih. Klik Hubungkan Sarung Tangan lagi lalu pilih perangkat Paxini.",
    web_err_permission:
      "Browser memblokir akses ke sarung tangan. Izinkan akses port serial untuk situs ini, lalu coba lagi.",
    web_err_port_busy:
      "Sarung tangan sedang dipakai tab atau program lain (misalnya Mode Pekerja desktop). Tutup dulu, lalu klik Hubungkan Sarung Tangan lagi.",
    web_err_no_response:
      "Sarung tangan tidak merespons. Pastikan kabelnya kabel data USB, cabut dan colokkan kembali papan, lalu coba lagi.",
    web_err_no_fingers:
      "Papan tidak mendeteksi sensor ujung jari. Periksa kabel pita ujung jari, lalu hubungkan ulang.",
    web_err_stalled:
      "Tidak ada data dari sarung tangan selama beberapa detik. Cabut dan colokkan kembali kabel USB, lalu klik Hubungkan ulang sarung tangan.",
    web_err_generic: "Terjadi masalah: {message}",
    web_calibrate_hint_open: "Buka tangan Anda sepenuhnya.",
    web_calibrate_hint_free_air:
      "Angkat di udara: ujung jari tidak boleh menyentuh roti, kantong, meja, atau satu sama lain.",
    web_calibrate_hint_still: "Tahan diam lalu klik Kalibrasi. Prosesnya sekitar satu detik.",
    web_calibrated_at: "(pukul {time})",
    web_calibrate_needed: "Kalibrasi sarung tangan dengan tangan terbuka di udara.",
    web_labels_hint_verified:
      "Pilih hanya label yang sudah diverifikasi secara independen (tiket batch atau supervisor).",
    web_labels_hint_never_guess: "Jangan menebak, dan jangan menilai dari sentuhan.",
    web_labels_ready: "Siap",
    web_labels_incomplete: "Belum lengkap",
    web_task_freshness: "Kesegaran",
    web_task_product_identity: "Jenis produk",
    web_choose: "Pilih…",
    web_freshness_not_verified: "Belum diverifikasi",
    web_batch_id_hint: "Sesuai yang tercetak di tiket batch.",
    web_operator_hint:
      "Kode pekerja Anda, mis. worker_07. Jangan nama atau email: akan diganti dengan nama samaran.",
    web_label_required_batch: "Masukkan ID batch.",
    web_label_invalid_batch: "ID batch hanya boleh berisi huruf, angka, - _ dan . (tanpa spasi).",
    web_label_required_operator: "Masukkan kode pekerja Anda.",
    web_label_invalid_operator: "Gunakan kode pekerja (huruf, angka, - _ .), bukan nama atau email.",
    web_label_required_product: "Pilih produk.",
    web_label_required_freshness: "Pilih kesegaran yang terverifikasi.",
    web_labels_needed: "Lengkapi label terverifikasi.",
    web_labels_changed_paused:
      "Label berubah, jadi perekaman dijeda. Periksa label, lalu tekan Mulai merekam.",
    web_press_start: "Tekan Mulai merekam saat roti sudah siap.",
    web_recording_on: "Merekam",
    web_recording_as: "Merekam sebagai: {labels} · sampel berikutnya {specimen}",
    web_start_recording: "Mulai merekam",
    web_record_one_bread_rule:
      "Satu cubitan per roti. Setelah setiap cubitan diterima, lanjutkan ke roti berikutnya.",
    web_last_result_accepted:
      "{specimen_id} · puncak {peak} N · {drops} retakan kulit · {area} mm² · kontak {seconds} dtk",
    web_pinch_interrupted: "Cubitan yang sedang berlangsung dibatalkan. Cubit roti yang sama sekali lagi.",
    web_saving_failed:
      "Tidak dapat menyimpan rekaman di browser ini: {message}. Kosongkan ruang disk, lalu cubit lagi.",
    web_live_waiting: "Menunggu data sarung tangan…",
    web_live_aria: "Peta tekanan ujung jari langsung",
    web_meter_force: "Gaya saat ini: {value} N",
    web_meter_range: "Puncak yang diterima: {min}–{max} N",
    web_metric_force: "Gaya",
    web_metric_shear: "Geser",
    web_metric_area: "Luas kontak",
    web_metric_pressure: "Tekanan puncak",
    web_simulate_soft: "Simulasi cubitan lembut",
    web_simulate_firm: "Simulasi cubitan kuat",
    web_undo_uploaded:
      "Rekaman itu sudah terkirim, jadi tidak bisa dibatalkan di sini. Beri tahu supervisor Anda.",
    web_public_notice_title: "Kiriman bersifat publik.",
    web_public_notice_body:
      "Rekaman yang dikirim diterbitkan ke dataset Hugging Face publik yang dapat diunduh siapa pun di internet:",
    web_public_ack: "Saya mengerti bahwa rekaman yang dikirim bersifat publik.",
    web_access_secret_hint:
      "Minta ke supervisor Anda. Ini bukan token Hugging Face: jangan pernah menempelkan token Hugging Face di sini.",
    web_access_secret_required: "Masukkan kode akses unggah.",
    web_err_hf_token:
      "Ini terlihat seperti token Hugging Face atau token API lain. Jangan masukkan di sini. Masukkan kode akses unggah dari supervisor Anda.",
    web_auto_upload: "Kirim otomatis 20 detik setelah rekaman terakhir (Batal masih bisa sampai saat itu)",
    web_upload_waiting: "{count} rekaman menunggu di komputer ini.",
    web_upload_need_ack: "Centang kotak dataset publik untuk mengirim.",
    web_upload_progress: "Mengirim bagian {part} dari {total}…",
    web_download_backup: "Unduh cadangan (.zip)",
    web_backup_hint:
      "Cadangan menyimpan salinan rekaman yang belum terkirim ke sebuah file. Rekaman tetap ada di antrean kirim.",
    web_upload_partial: "{done} rekaman terkirim; {left} masih menunggu. Tekan Kirim sekarang untuk mencoba lagi.",
    web_upload_err_auth:
      "Kode akses unggah ditolak. Periksa dengan supervisor Anda. Rekaman tetap tersimpan di komputer ini.",
    web_upload_err_server:
      "Layanan unggah belum disiapkan. Rekaman tetap tersimpan di komputer ini. Beri tahu supervisor Anda.",
    web_upload_err_hf_upstream:
      "Server pengiriman tidak bisa menulis ke dataset (masalah pengaturan server atau Hugging Face). Rekaman tetap tersimpan di komputer ini. Beri tahu supervisor Anda.",
    web_upload_err_too_large:
      "Ada rekaman yang terlalu besar untuk dikirim. Rekaman tetap tersimpan di komputer ini: gunakan Unduh cadangan dan serahkan file-nya ke supervisor Anda.",
    web_upload_err_offline:
      "Tidak ada koneksi internet. Rekaman tetap tersimpan di komputer ini dan akan dikirim saat koneksi kembali.",
    web_upload_err_rejected:
      "Server menolak kiriman: {message}. Rekaman tetap tersimpan di komputer ini. Beri tahu supervisor Anda.",
    web_upload_err_generic:
      "Gagal mengirim: {message}. Rekaman tetap tersimpan di komputer ini. Tekan Kirim sekarang untuk mencoba lagi.",
    web_service_ready: "Layanan siap",
    web_service_checking: "Memeriksa layanan…",
    web_service_not_configured: "Layanan belum disiapkan",
    web_service_unreachable: "Layanan tidak terjangkau",
    web_pending_title: "Rekaman di komputer ini",
    web_pending_empty: "Tidak ada rekaman yang menunggu.",
    web_col_time: "Waktu",
    web_col_specimen: "Sampel",
    web_col_label: "Label",
    web_col_status: "Status",
    web_status_waiting: "Menunggu dikirim",
    web_status_failed: "Belum terkirim ({attempts} percobaan): {error}",
    web_status_undone: "Dibatalkan (dikirim untuk audit, tidak dipakai untuk pelatihan)",
    web_status_demo: "Hanya demo, tidak pernah dikirim",
    web_restored_pending:
      "Ditemukan {count} rekaman belum terkirim dari sesi sebelumnya di komputer ini. Rekaman itu akan ikut terkirim pada pengiriman berikutnya.",
    web_storage_unavailable:
      "Browser ini tidak dapat menyimpan rekaman (jendela pribadi atau penyimpanan diblokir). Gunakan jendela Chrome atau Edge biasa.",
    web_demo_upload_disabled: "Mode demo: rekaman tetap di browser ini dan tidak akan pernah bisa dikirim.",
    web_demo_count: "{count} rekaman demo di browser ini.",
    web_demo_real_waiting: "{count} rekaman asli sedang menunggu: keluar dari demo untuk mengirimnya.",
    web_clear_demo: "Hapus rekaman demo",
    web_exit_demo: "Keluar demo",
    web_rerun_loading: "Memulai penampil 3D Rerun…",
    web_rerun_error_title: "Penampil 3D Rerun tidak dapat dimulai.",
    web_rerun_error_gpu:
      "Browser ini tidak mendukung grafis WebGPU atau WebGL 2. Di Chrome atau Edge, aktifkan Setelan → Sistem → “Gunakan akselerasi grafis jika tersedia”, lalu muat ulang.",
    web_rerun_error_detail: "Detail: {message}",
    web_rerun_reload: "Muat ulang halaman",
    web_shift_label: "Shift",
    web_shortcuts_label: "Pintasan:",
    web_shortcut_pause: "mulai / jeda",
  },
} as const;

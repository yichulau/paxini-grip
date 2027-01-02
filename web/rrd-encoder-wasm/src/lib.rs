//! Client-side Rerun 0.47.0 RRD & Blueprint WASM encoder for Paxini Grip Web Worker Mode.
//!
//! Encodes official Rerun 0.47.0 `LogMsg` streams (`SetStoreInfo`, `ArrowMsg`,
//! `BlueprintActivationCommand`) into standard `.rrd` byte buffers ready for
//! `@rerun-io/web-viewer`'s `LogChannel.sendRrd(...)` and readable by Python `rerun-sdk==0.47.0`.

use re_build_info::CrateVersion;
use re_chunk::{Chunk, RowId, TimePoint, Timeline};
use re_log_encoding::rrd::Encoder;
use re_log_encoding::EncodingOptions;
use re_log_msg::{BlueprintActivationCommand, LogMsg, SetStoreInfo, StoreInfo, StoreSource};
use re_log_types::{ApplicationId, EntityPath, RecordingId, StoreId, StoreKind};
use re_sdk_types::archetypes::{Arrows3D, Clear, Image, Points3D, Scalars, SeriesLines, TextDocument};
use re_sdk_types::blueprint::archetypes::{
    Background, ContainerBlueprint, LineGrid3D, PanelBlueprint, Rulers, TimePanelBlueprint,
    ViewBlueprint, ViewContents, ViewportBlueprint,
};
use re_sdk_types::blueprint::components::{
    BackgroundKind, ContainerKind, PanelState, QueryExpression, ViewClass,
};
use re_sdk_types::components::Color;
use re_sdk_types::encodings::Uuid as RrUuid;
use re_types_core::AsComponents;
use serde::Deserialize;
use uuid::Uuid;
use wasm_bindgen::prelude::*;

const RERUN_VERSION: CrateVersion<'static> = CrateVersion::LOCAL;
const TIMELINE_NAME: &str = "session_s";

fn encoding_options() -> EncodingOptions {
    EncodingOptions::PROTOBUF_UNCOMPRESSED
}

fn encode_messages(messages: &[LogMsg]) -> Result<Vec<u8>, JsValue> {
    let mut encoder = Encoder::new_eager(RERUN_VERSION, encoding_options(), Vec::new())
        .map_err(|e| JsValue::from_str(&format!("RRD encoder init failed: {e}")))?;
    for msg in messages {
        encoder
            .append(msg)
            .map_err(|e| JsValue::from_str(&format!("RRD encode append failed: {e}")))?;
    }
    encoder
        .finish()
        .map_err(|e| JsValue::from_str(&format!("RRD encode finish failed: {e}")))?;
    encoder
        .into_inner()
        .map_err(|e| JsValue::from_str(&format!("RRD encode unwrap failed: {e}")))
}

fn timepoint_for_sec(time_s: f64) -> TimePoint {
    let nanos = (time_s * 1e9).round() as i64;
    let timeline = Timeline::new_duration(TIMELINE_NAME);
    TimePoint::from([(timeline, nanos)])
}

fn chunk_to_msg(store_id: &StoreId, chunk: Chunk) -> Result<LogMsg, JsValue> {
    let arrow_msg = chunk
        .to_arrow_msg()
        .map_err(|e| JsValue::from_str(&format!("Chunk to ArrowMsg failed: {e}")))?;
    Ok(LogMsg::ArrowMsg(store_id.clone(), arrow_msg))
}

fn build_chunk(
    entity_path: &str,
    timepoint: TimePoint,
    archetype: &dyn AsComponents,
) -> Result<Chunk, JsValue> {
    Chunk::builder(EntityPath::from(entity_path))
        .with_archetype(RowId::new(), timepoint, archetype)
        .build()
        .map_err(|e| JsValue::from_str(&format!("Chunk build failed for {entity_path}: {e}")))
}

fn make_uuid(seed: u128) -> Uuid {
    // Deterministic RFC-4122 v4-formatted UUID from seed so blueprint IDs stay reproducible.
    let mut bytes = seed.to_be_bytes();
    bytes[6] = (bytes[6] & 0x0f) | 0x40;
    bytes[8] = (bytes[8] & 0x3f) | 0x80;
    Uuid::from_bytes(bytes)
}

fn rr_uuid(u: Uuid) -> RrUuid {
    RrUuid::from(*u.as_bytes())
}

#[derive(Deserialize)]
struct FingerSpec {
    name: String,
    slug: String,
}

#[derive(Deserialize)]
struct WorkerBlueprintConfig {
    app_title: String,
    instruction_title: String,
    tactile_title: String,
    worker_title: String,
    force_title: String,
    fingers: Vec<FingerSpec>,
    control_keys: Vec<String>,
    language_keys: Vec<String>,
    #[serde(default)]
    language_selection: bool,
    #[serde(default = "default_true")]
    banner: bool,
}

fn default_true() -> bool {
    true
}

#[derive(Deserialize)]
struct FingerFrameInput {
    slug: String,
    fz_n: f32,
    shear_n: f32,
    area_mm2: f32,
    /// Flat `[x0,y0,z0, x1,y1,z1, ...]`
    positions: Vec<f32>,
    /// Flat `[r0,g0,b0, r1,g1,b1, ...]`
    colors: Vec<u8>,
    radii: Vec<f32>,
    /// Flat `[ox0,oy0,oz0, ...]`
    arrow_origins: Vec<f32>,
    /// Flat `[vx0,vy0,vz0, ...]`
    arrow_vectors: Vec<f32>,
    /// Flat `[r0,g0,b0, ...]`
    arrow_colors: Vec<u8>,
}

#[wasm_bindgen]
pub struct RrdSession {
    app_id: ApplicationId,
    recording_store_id: StoreId,
    blueprint_counter: u64,
}

#[wasm_bindgen]
impl RrdSession {
    #[wasm_bindgen(constructor)]
    pub fn new(app_id: &str, recording_id: &str) -> Self {
        let app = ApplicationId::new_or_unknown(app_id);
        let rec_id = RecordingId::from(recording_id.to_owned());
        let store_id = StoreId::new(StoreKind::Recording, app.clone(), rec_id);
        Self {
            app_id: app,
            recording_store_id: store_id,
            blueprint_counter: 0,
        }
    }

    /// Encode the initial `SetStoreInfo` message for the recording store.
    #[wasm_bindgen(js_name = encodeSessionInit)]
    pub fn encode_session_init(&self) -> Result<Vec<u8>, JsValue> {
        let info = StoreInfo {
            store_id: self.recording_store_id.clone(),
            store_source: StoreSource::Other("paxini-web-collector".to_owned()),
            store_version: Some(RERUN_VERSION),
        };
        let msg = LogMsg::SetStoreInfo(SetStoreInfo {
            row_id: *RowId::new(),
            info,
        });
        encode_messages(&[msg])
    }

    /// Encode the Worker Mode Rerun Blueprint (matching `paxini_grip/rerun_ui.py::build_worker_mode_blueprint`).
    #[wasm_bindgen(js_name = encodeWorkerBlueprint)]
    pub fn encode_worker_blueprint(&mut self, config_json: &str) -> Result<Vec<u8>, JsValue> {
        let cfg: WorkerBlueprintConfig = serde_json::from_str(config_json)
            .map_err(|e| JsValue::from_str(&format!("Invalid blueprint JSON: {e}")))?;

        self.blueprint_counter = self.blueprint_counter.wrapping_add(1);
        let bp_rec_id = RecordingId::from(format!("bp_{}", self.blueprint_counter));
        let bp_store_id = StoreId::new(StoreKind::Blueprint, self.app_id.clone(), bp_rec_id);

        let mut msgs: Vec<LogMsg> = Vec::with_capacity(64);
        msgs.push(LogMsg::SetStoreInfo(SetStoreInfo {
            row_id: *RowId::new(),
            info: StoreInfo {
                store_id: bp_store_id.clone(),
                store_source: StoreSource::Other("paxini-web-collector".to_owned()),
                store_version: Some(RERUN_VERSION),
            },
        }));

        let mut next_seed: u128 = (self.blueprint_counter as u128) << 64 | 0x5041_5849_4E49_0001;
        let mut alloc_uuid = || -> Uuid {
            next_seed = next_seed.wrapping_add(1);
            make_uuid(next_seed)
        };

        let tp = TimePoint::STATIC;
        let ink_bg = Color::from_rgb(16, 38, 44);

        let push_view = |msgs: &mut Vec<LogMsg>,
                         view_id: Uuid,
                         class_id: &str,
                         name: &str,
                         origin: &str,
                         bg_color: Option<Color>,
                         hide_grid_3d: bool,
                         hide_2d_chrome: bool|
         -> Result<EntityPath, JsValue> {
            let base = format!("/view/{view_id}");
            let mut vb = ViewBlueprint::new(ViewClass::from(class_id))
                .with_display_name(name)
                .with_space_origin(origin);
            if hide_2d_chrome {
                vb = vb.with_titlebar(false).with_tooltips(false);
            }
            msgs.push(chunk_to_msg(&bp_store_id, build_chunk(&base, tp.clone(), &vb)?)?);

            let vc = ViewContents::new([QueryExpression::from("+ $origin/**")]);
            msgs.push(chunk_to_msg(
                &bp_store_id,
                build_chunk(&format!("{base}/ViewContents"), tp.clone(), &vc)?,
            )?);

            if let Some(col) = bg_color {
                let bg = Background::new(BackgroundKind::SolidColor).with_color(col);
                msgs.push(chunk_to_msg(
                    &bp_store_id,
                    build_chunk(&format!("{base}/Background"), tp.clone(), &bg)?,
                )?);
            }
            if hide_grid_3d {
                let grid = LineGrid3D::new().with_visible(false);
                msgs.push(chunk_to_msg(
                    &bp_store_id,
                    build_chunk(&format!("{base}/LineGrid3D"), tp.clone(), &grid)?,
                )?);
            }
            if hide_2d_chrome {
                let rulers = Rulers::new().with_visible(false);
                msgs.push(chunk_to_msg(
                    &bp_store_id,
                    build_chunk(&format!("{base}/Rulers"), tp.clone(), &rulers)?,
                )?);
            }
            Ok(EntityPath::from(base))
        };

        let push_container = |msgs: &mut Vec<LogMsg>,
                              cid: Uuid,
                              kind: ContainerKind,
                              name: Option<&str>,
                              contents: Vec<EntityPath>,
                              col_shares: Option<Vec<f32>>,
                              row_shares: Option<Vec<f32>>|
         -> Result<EntityPath, JsValue> {
            let base = format!("/container/{cid}");
            let mut cb = ContainerBlueprint::new(kind)
                .with_contents(contents.iter().map(|p| p.to_string()));
            if let Some(n) = name {
                cb = cb.with_display_name(n);
            }
            if let Some(cs) = col_shares {
                cb = cb.with_col_shares(cs);
            }
            if let Some(rs) = row_shares {
                cb = cb.with_row_shares(rs);
            }
            msgs.push(chunk_to_msg(&bp_store_id, build_chunk(&base, tp.clone(), &cb)?)?);
            Ok(EntityPath::from(base))
        };

        // 1. Instruction banner view
        let instruction_view = if cfg.banner {
            push_view(
                &mut msgs,
                alloc_uuid(),
                "2D",
                &cfg.instruction_title,
                "worker/banner",
                Some(ink_bg),
                false,
                true,
            )?
        } else {
            push_view(
                &mut msgs,
                alloc_uuid(),
                "TextDocument",
                &cfg.instruction_title,
                "worker/instruction",
                None,
                false,
                false,
            )?
        };

        // 2. Status Markdown view
        let status_view = push_view(
            &mut msgs,
            alloc_uuid(),
            "TextDocument",
            &cfg.app_title,
            "worker/status",
            None,
            false,
            false,
        )?;

        // 3. Tactile right-side view (3D fingertip domes + Fz time series, or instruction fallback)
        let tactile_node = if !cfg.fingers.is_empty() {
            let mut dome_paths = Vec::with_capacity(cfg.fingers.len());
            for f in &cfg.fingers {
                let short_name = f.name.split('-').next().unwrap_or(&f.name);
                let p = push_view(
                    &mut msgs,
                    alloc_uuid(),
                    "3D",
                    short_name,
                    &format!("sensor/{}/surface", f.slug),
                    Some(ink_bg),
                    true,
                    false,
                )?;
                dome_paths.push(p);
            }
            let domes_container = push_container(
                &mut msgs,
                alloc_uuid(),
                ContainerKind::Horizontal,
                None,
                dome_paths,
                None,
                None,
            )?;
            let fz_view = push_view(
                &mut msgs,
                alloc_uuid(),
                "TimeSeries",
                &cfg.force_title,
                "signals/fz",
                None,
                false,
                false,
            )?;
            push_container(
                &mut msgs,
                alloc_uuid(),
                ContainerKind::Vertical,
                Some(&cfg.tactile_title),
                vec![domes_container, fz_view],
                None,
                Some(vec![0.72, 0.28]),
            )?
        } else {
            push_view(
                &mut msgs,
                alloc_uuid(),
                "TextDocument",
                &cfg.tactile_title,
                "worker/instruction",
                None,
                false,
                false,
            )?
        };

        // 4. Body horizontal split (status 38% | tactile 62%)
        let body_container = push_container(
            &mut msgs,
            alloc_uuid(),
            ContainerKind::Horizontal,
            None,
            vec![status_view, tactile_node],
            Some(vec![0.36, 0.64]),
            None,
        )?;

        // 5. Control rows (matching desktop Worker Mode: worker controls row + persistent language bar)
        let mut root_rows = vec![instruction_view, body_container];

        if !cfg.language_selection && !cfg.control_keys.is_empty() {
            let mut tile_paths = Vec::with_capacity(cfg.control_keys.len());
            for key in &cfg.control_keys {
                let p = push_view(
                    &mut msgs,
                    alloc_uuid(),
                    "2D",
                    key,
                    &format!("worker/controls/{key}"),
                    Some(ink_bg),
                    false,
                    true,
                )?;
                tile_paths.push(p);
            }
            let ctrl_row = push_container(
                &mut msgs,
                alloc_uuid(),
                ContainerKind::Horizontal,
                None,
                tile_paths,
                None,
                None,
            )?;
            root_rows.push(ctrl_row);
        }

        if !cfg.language_keys.is_empty() {
            let mut lang_paths = Vec::with_capacity(cfg.language_keys.len());
            for key in &cfg.language_keys {
                let p = push_view(
                    &mut msgs,
                    alloc_uuid(),
                    "2D",
                    key,
                    &format!("worker/controls/{key}"),
                    Some(ink_bg),
                    false,
                    true,
                )?;
                lang_paths.push(p);
            }
            let lang_row = push_container(
                &mut msgs,
                alloc_uuid(),
                ContainerKind::Horizontal,
                None,
                lang_paths,
                None,
                None,
            )?;
            root_rows.push(lang_row);
        }

        let row_shares = match root_rows.len() {
            2 => vec![0.20, 0.80],
            3 => vec![0.18, 0.70, 0.12],
            _ => vec![0.17, 0.63, 0.11, 0.09],
        };

        let root_id = alloc_uuid();
        push_container(
            &mut msgs,
            root_id,
            ContainerKind::Vertical,
            Some(&cfg.worker_title),
            root_rows,
            None,
            Some(row_shares),
        )?;

        // 6. ViewportBlueprint + collapsed side/time panels
        let viewport = ViewportBlueprint::new()
            .with_root_container(rr_uuid(root_id))
            .with_auto_layout(false)
            .with_auto_views(false);
        msgs.push(chunk_to_msg(
            &bp_store_id,
            build_chunk("/viewport", tp.clone(), &viewport)?,
        )?);

        let time_panel = TimePanelBlueprint::new().with_state(PanelState::Collapsed);
        msgs.push(chunk_to_msg(
            &bp_store_id,
            build_chunk("/time_panel", tp.clone(), &time_panel)?,
        )?);

        let bp_panel = PanelBlueprint::new().with_state(PanelState::Collapsed);
        msgs.push(chunk_to_msg(
            &bp_store_id,
            build_chunk("/blueprint_panel", tp.clone(), &bp_panel)?,
        )?);

        let sel_panel = PanelBlueprint::new().with_state(PanelState::Collapsed);
        msgs.push(chunk_to_msg(
            &bp_store_id,
            build_chunk("/selection_panel", tp.clone(), &sel_panel)?,
        )?);

        msgs.push(LogMsg::BlueprintActivationCommand(BlueprintActivationCommand {
            blueprint_id: bp_store_id,
            make_active: true,
            make_default: true,
        }));

        encode_messages(&msgs)
    }

    /// Encode static `SeriesLines` styling for a signal trace (e.g. `signals/fz/thumb_tip`).
    #[wasm_bindgen(js_name = encodeSeriesLinesStatic)]
    pub fn encode_series_lines_static(
        &self,
        entity_path: &str,
        name: &str,
        r: u8,
        g: u8,
        b: u8,
        width: f32,
    ) -> Result<Vec<u8>, JsValue> {
        let arch = SeriesLines::new()
            .with_colors([Color::from_rgb(r, g, b)])
            .with_names([name])
            .with_widths([width]);
        let chunk = build_chunk(entity_path, TimePoint::STATIC, &arch)?;
        encode_messages(&[chunk_to_msg(&self.recording_store_id, chunk)?])
    }

    /// Encode static fingertip 3D dome shell (`Points3D`).
    #[wasm_bindgen(js_name = encodeShellPoints3DStatic)]
    pub fn encode_shell_points3d_static(
        &self,
        entity_path: &str,
        positions_flat: &[f32],
        r: u8,
        g: u8,
        b: u8,
        radius: f32,
    ) -> Result<Vec<u8>, JsValue> {
        let pts: Vec<[f32; 3]> = positions_flat
            .chunks_exact(3)
            .map(|c| [c[0], c[1], c[2]])
            .collect();
        let colors = vec![Color::from_rgb(r, g, b); pts.len()];
        let arch = Points3D::new(pts).with_colors(colors).with_radii([radius]);
        let chunk = build_chunk(entity_path, TimePoint::STATIC, &arch)?;
        encode_messages(&[chunk_to_msg(&self.recording_store_id, chunk)?])
    }

    /// Encode static `Clear::flat()` for retiring a clicked control tile entity path.
    #[wasm_bindgen(js_name = encodeClearStatic)]
    pub fn encode_clear_static(&self, entity_path: &str) -> Result<Vec<u8>, JsValue> {
        let arch = Clear::flat();
        let chunk = build_chunk(entity_path, TimePoint::STATIC, &arch)?;
        encode_messages(&[chunk_to_msg(&self.recording_store_id, chunk)?])
    }

    /// Encode a static RGBA `Image` (used for clickable Worker Mode control & language tiles).
    #[wasm_bindgen(js_name = encodeImageStatic)]
    pub fn encode_image_static(
        &self,
        entity_path: &str,
        width: u32,
        height: u32,
        rgba: &[u8],
    ) -> Result<Vec<u8>, JsValue> {
        let arch = Image::from_rgba32(rgba.to_vec(), [width, height]);
        let chunk = build_chunk(entity_path, TimePoint::STATIC, &arch)?;
        encode_messages(&[chunk_to_msg(&self.recording_store_id, chunk)?])
    }

    /// Encode a temporal RGBA `Image` (used for the Worker Mode instruction banner).
    #[wasm_bindgen(js_name = encodeImage)]
    pub fn encode_image(
        &self,
        entity_path: &str,
        time_s: f64,
        width: u32,
        height: u32,
        rgba: &[u8],
    ) -> Result<Vec<u8>, JsValue> {
        let arch = Image::from_rgba32(rgba.to_vec(), [width, height]);
        let chunk = build_chunk(entity_path, timepoint_for_sec(time_s), &arch)?;
        encode_messages(&[chunk_to_msg(&self.recording_store_id, chunk)?])
    }

    /// Encode a Markdown `TextDocument` (used for `worker/status` and `worker/instruction`).
    #[wasm_bindgen(js_name = encodeTextDocument)]
    pub fn encode_text_document(
        &self,
        entity_path: &str,
        time_s: f64,
        markdown: &str,
    ) -> Result<Vec<u8>, JsValue> {
        let arch = TextDocument::from_markdown(markdown);
        let chunk = build_chunk(entity_path, timepoint_for_sec(time_s), &arch)?;
        encode_messages(&[chunk_to_msg(&self.recording_store_id, chunk)?])
    }

    /// Encode a complete multi-finger tactile frame (`Points3D`, `Arrows3D`, `Scalars` for Fz/Shear/Area)
    /// in a single `.rrd` byte packet for minimal bridge overhead.
    #[wasm_bindgen(js_name = encodeTactileFrame)]
    pub fn encode_tactile_frame(
        &self,
        time_s: f64,
        fingers_json: &str,
    ) -> Result<Vec<u8>, JsValue> {
        let fingers: Vec<FingerFrameInput> = serde_json::from_str(fingers_json)
            .map_err(|e| JsValue::from_str(&format!("Invalid tactile frame JSON: {e}")))?;

        let tp = timepoint_for_sec(time_s);
        let mut msgs: Vec<LogMsg> = Vec::with_capacity(fingers.len() * 5);

        for f in fingers {
            // Signals: Fz, Shear, Area
            let fz_chunk = build_chunk(
                &format!("signals/fz/{}", f.slug),
                tp.clone(),
                &Scalars::new([f.fz_n as f64]),
            )?;
            msgs.push(chunk_to_msg(&self.recording_store_id, fz_chunk)?);

            let shear_chunk = build_chunk(
                &format!("signals/shear/{}", f.slug),
                tp.clone(),
                &Scalars::new([f.shear_n as f64]),
            )?;
            msgs.push(chunk_to_msg(&self.recording_store_id, shear_chunk)?);

            let area_chunk = build_chunk(
                &format!("signals/area/{}", f.slug),
                tp.clone(),
                &Scalars::new([f.area_mm2 as f64]),
            )?;
            msgs.push(chunk_to_msg(&self.recording_store_id, area_chunk)?);

            // 3D taxel cloud
            if !f.positions.is_empty() {
                let pts: Vec<[f32; 3]> = f
                    .positions
                    .chunks_exact(3)
                    .map(|c| [c[0], c[1], c[2]])
                    .collect();
                let cols: Vec<Color> = f
                    .colors
                    .chunks_exact(3)
                    .map(|c| Color::from_rgb(c[0], c[1], c[2]))
                    .collect();
                let arch = Points3D::new(pts).with_colors(cols).with_radii(f.radii);
                let chunk = build_chunk(
                    &format!("sensor/{}/surface/taxels", f.slug),
                    tp.clone(),
                    &arch,
                )?;
                msgs.push(chunk_to_msg(&self.recording_store_id, chunk)?);
            }

            // 3D outward force + shear arrows
            let origins: Vec<[f32; 3]> = f
                .arrow_origins
                .chunks_exact(3)
                .map(|c| [c[0], c[1], c[2]])
                .collect();
            let vectors: Vec<[f32; 3]> = f
                .arrow_vectors
                .chunks_exact(3)
                .map(|c| [c[0], c[1], c[2]])
                .collect();
            let arrow_arch = if origins.is_empty() {
                Arrows3D::from_vectors(Vec::<[f32; 3]>::new())
                    .with_origins(Vec::<[f32; 3]>::new())
            } else {
                let cols: Vec<Color> = f
                    .arrow_colors
                    .chunks_exact(3)
                    .map(|c| Color::from_rgb(c[0], c[1], c[2]))
                    .collect();
                Arrows3D::from_vectors(vectors)
                    .with_origins(origins)
                    .with_colors(cols)
                    .with_radii([0.12_f32])
            };
            let arrow_chunk = build_chunk(
                &format!("sensor/{}/surface/arrows", f.slug),
                tp.clone(),
                &arrow_arch,
            )?;
            msgs.push(chunk_to_msg(&self.recording_store_id, arrow_chunk)?);
        }

        encode_messages(&msgs)
    }
}

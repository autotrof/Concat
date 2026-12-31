// SPDX-License-Identifier: AGPL-3.0-or-later
// SPDX-FileCopyrightText: 2026 Concat contributors

//! Track Object: AI visual object tracker powered by OpenCV Zoo's **VitTrack**
//! Vision Transformer ONNX model (`object_tracking_vittrack_2023sep.onnx`,
//! compiled into `concat-vision`), with automatic fallback to pure-Rust NCC
//! template matching if ONNX Runtime is unavailable.
//!
//! Tracks a user-selected region of interest forward, backward, or both from
//! the playhead frame, then writes smooth `OffsetX` / `OffsetY` keyframes onto
//! either another visual clip (text, sticker, image, video overlay) or the
//! source clip itself (object lock / stabilization) in one undoable edit.

use std::path::PathBuf;
use std::rc::Rc;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};

use concat_core::frame::Frame;
use concat_core::time::{FrameRate, Rational};
use concat_doc::commands::{Command, KeyProperty};
use concat_doc::model::{Ease, ItemId};
use concat_host::{TrackRect, VitTracker};
use concat_media::decode::{DecodeOptions, Decoder, FrameSource};
use slint::{Image, ModelRc, SharedString, VecModel};

use crate::doc_view;
use crate::host::{image_of, spawn_long_in_project};
use crate::studio::Studio;
use crate::ui::TrackerData;

/// Maximum analysis width in pixels. VitTrack crops 2x/4x patches directly
/// from this frame, so 480px gives sharp detail while keeping memory modest.
const ANALYSIS_MAX_W: u32 = 480;
/// Analysis sampling rate in frames per second.
const SAMPLE_FPS: u32 = 15;
/// Hard ceiling on decoded analysis frames to cap memory for backward/both passes.
const MAX_FRAMES: usize = 300;
/// Search radius around the last tracked center, in analysis pixels.
const SEARCH_RADIUS: i32 = 30;
/// Minimum NCC score required to accept a match; below this, hold position.
const MIN_CONFIDENCE: f32 = 0.35;
/// Above this NCC score, slowly blend the template to handle lighting shifts.
const ADAPT_CONFIDENCE: f32 = 0.72;
const ADAPT_ALPHA: f32 = 0.08;

/// Tracking direction relative to the anchor frame (playhead).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TrackDirection {
    Forward,
    Backward,
    Both,
}

impl TrackDirection {
    pub fn from_index(idx: i32) -> Self {
        match idx {
            1 => Self::Backward,
            2 => Self::Both,
            _ => Self::Forward,
        }
    }

    pub fn to_index(self) -> i32 {
        match self {
            Self::Forward => 0,
            Self::Backward => 1,
            Self::Both => 2,
        }
    }
}

/// Normalized region of interest `[0, 1]` inside the source frame.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TrackBox {
    /// Left edge `0..=1`.
    pub x: f32,
    /// Top edge `0..=1`.
    pub y: f32,
    /// Width `0..=1`.
    pub w: f32,
    /// Height `0..=1`.
    pub h: f32,
}

impl Default for TrackBox {
    fn default() -> Self {
        Self {
            x: 0.4,
            y: 0.35,
            w: 0.2,
            h: 0.25,
        }
    }
}

impl TrackBox {
    pub fn normalized(self) -> Self {
        let w = self.w.clamp(0.04, 0.85);
        let h = self.h.clamp(0.04, 0.85);
        let x = self.x.clamp(0.0, 1.0 - w);
        let y = self.y.clamp(0.0, 1.0 - h);
        Self { x, y, w, h }
    }

    pub fn center(self) -> (f32, f32) {
        (self.x + self.w * 0.5, self.y + self.h * 0.5)
    }
}

/// One candidate clip that can receive tracking keyframes.
#[derive(Clone, Debug)]
pub struct TrackTargetOption {
    /// `None` means "Self (Lock on Object)".
    pub item: Option<ItemId>,
    pub label: String,
}

/// One tracked position sample at a timeline timestamp.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TrackSample {
    /// Timeline seconds.
    pub timeline_secs: f64,
    /// Object center normalized `[0, 1]`.
    pub obj_x: f32,
    pub obj_y: f32,
    /// Displacement from the anchor center in normalized frame units.
    pub dx: f64,
    pub dy: f64,
    /// Match confidence in `[-1, 1]`.
    pub confidence: f32,
}

/// Result returned from the background tracking worker.
pub struct TrackResult {
    pub target_item: ItemId,
    pub attach_self: bool,
    pub maintain_offset: bool,
    pub samples: Result<Vec<TrackSample>, String>,
}

/// State of the Track Object dialog.
#[derive(Default)]
pub struct TrackerPane {
    pub open: bool,
    pub source_item: Option<ItemId>,
    pub anchor_timeline_secs: f64,
    pub clip_start_secs: f64,
    pub clip_end_secs: f64,
    pub source_speed: f64,
    pub media_path: Option<PathBuf>,
    pub frame_aspect: f32,
    pub preview: Option<Image>,
    pub preview_loading: bool,
    pub roi: TrackBox,
    pub direction: TrackDirection,
    pub maintain_offset: bool,
    pub target_options: Vec<TrackTargetOption>,
    pub target_index: usize,
    pub running: bool,
    pub progress: Arc<AtomicU32>,
    pub cancel: Arc<AtomicBool>,
    pub status: String,
}

impl Default for TrackDirection {
    fn default() -> Self {
        Self::Forward
    }
}

/// Grayscale float image in `[0, 1]` for fast NCC template matching.
#[derive(Clone, Debug)]
pub struct GrayFrame {
    pub width: usize,
    pub height: usize,
    pub data: Vec<f32>,
}

impl GrayFrame {
    pub fn from_rgba(pixels: &[u8], width: u32, height: u32) -> Self {
        let w = width as usize;
        let h = height as usize;
        let mut data = Vec::with_capacity(w * h);
        for px in pixels.chunks_exact(4).take(w * h) {
            let l = (0.299 * px[0] as f32 + 0.587 * px[1] as f32 + 0.114 * px[2] as f32) / 255.0;
            data.push(l);
        }
        data.resize(w * h, 0.0);
        Self {
            width: w,
            height: h,
            data,
        }
    }

    #[inline]
    fn at(&self, x: usize, y: usize) -> f32 {
        self.data[y * self.width + x]
    }
}

/// Extract a rectangular template from `frame` centered at `(cx, cy)`.
fn extract_template(
    frame: &GrayFrame,
    cx: i32,
    cy: i32,
    tw: usize,
    th: usize,
) -> (Vec<f32>, f32, f32) {
    let half_w = (tw / 2) as i32;
    let half_h = (th / 2) as i32;
    let mut patch = Vec::with_capacity(tw * th);
    let mut sum = 0.0f32;
    for dy in 0..th as i32 {
        let y = (cy - half_h + dy).clamp(0, frame.height as i32 - 1) as usize;
        for dx in 0..tw as i32 {
            let x = (cx - half_w + dx).clamp(0, frame.width as i32 - 1) as usize;
            let v = frame.at(x, y);
            patch.push(v);
            sum += v;
        }
    }
    let n = (tw * th).max(1) as f32;
    let mean = sum / n;
    let mut var = 0.0f32;
    for v in &mut patch {
        *v -= mean;
        var += (*v) * (*v);
    }
    (patch, mean, var.sqrt())
}

/// Compute zero-mean normalized cross-correlation (NCC) of `template` centered at `(cx, cy)`.
/// Returns `-1.0` if out of bounds or flat patch.
fn ncc_at(
    frame: &GrayFrame,
    cx: i32,
    cy: i32,
    tw: usize,
    th: usize,
    template_zm: &[f32],
    template_norm: f32,
    stride: usize,
) -> f32 {
    if template_norm < 1e-4 {
        return 0.0;
    }
    let half_w = (tw / 2) as i32;
    let half_h = (th / 2) as i32;
    let x0 = cx - half_w;
    let y0 = cy - half_h;
    if x0 < 0
        || y0 < 0
        || x0 + tw as i32 > frame.width as i32
        || y0 + th as i32 > frame.height as i32
    {
        return -1.0;
    }

    let mut sum = 0.0f32;
    let mut count = 0usize;
    let mut y = 0;
    while y < th {
        let row = (y0 as usize + y) * frame.width + x0 as usize;
        let mut x = 0;
        while x < tw {
            sum += frame.data[row + x];
            count += 1;
            x += stride;
        }
        y += stride;
    }
    if count == 0 {
        return -1.0;
    }
    let mean = sum / count as f32;

    let mut dot = 0.0f32;
    let mut norm_f = 0.0f32;
    let mut norm_t = 0.0f32;
    let mut y = 0;
    while y < th {
        let row = (y0 as usize + y) * frame.width + x0 as usize;
        let trow = y * tw;
        let mut x = 0;
        while x < tw {
            let fv = frame.data[row + x] - mean;
            let tv = template_zm[trow + x];
            dot += fv * tv;
            norm_f += fv * fv;
            norm_t += tv * tv;
            x += stride;
        }
        y += stride;
    }
    let denom = (norm_f * norm_t).sqrt();
    if denom < 1e-5 {
        return 0.0;
    }
    (dot / denom).clamp(-1.0, 1.0)
}

/// Parabolic sub-pixel peak offset from three evenly spaced samples `(left, center, right)`.
fn parabolic_offset(left: f32, center: f32, right: f32) -> f32 {
    let denom = left - 2.0 * center + right;
    if denom.abs() < 1e-6 {
        return 0.0;
    }
    (0.5 * (left - right) / denom).clamp(-0.5, 0.5)
}

/// Track a template sequentially along an iterator of frame indices, starting
/// at `anchor_idx` (whose center is `(start_cx, start_cy)`).
fn track_sequence(
    frames: &[GrayFrame],
    indices: &[usize],
    start_cx: f32,
    start_cy: f32,
    tw: usize,
    th: usize,
) -> Vec<(usize, f32, f32, f32)> {
    let Some(&first_idx) = indices.first() else {
        return Vec::new();
    };
    let (mut tpl, _, mut tpl_norm) = extract_template(
        &frames[first_idx],
        start_cx.round() as i32,
        start_cy.round() as i32,
        tw,
        th,
    );

    let mut cx = start_cx;
    let mut cy = start_cy;
    let mut out = Vec::with_capacity(indices.len());
    out.push((first_idx, cx, cy, 1.0));

    for &idx in &indices[1..] {
        let frame = &frames[idx];
        let half_w = (tw / 2) as i32;
        let half_h = (th / 2) as i32;
        let base_x = cx.round() as i32;
        let base_y = cy.round() as i32;
        let min_x = half_w.max(base_x - SEARCH_RADIUS);
        let max_x = ((frame.width as i32 - 1) - half_w).min(base_x + SEARCH_RADIUS);
        let min_y = half_h.max(base_y - SEARCH_RADIUS);
        let max_y = ((frame.height as i32 - 1) - half_h).min(base_y + SEARCH_RADIUS);

        // Coarse pass (step 2) for speed, sampling every 2nd pixel in the patch.
        let mut best_x = base_x.clamp(min_x, max_x.max(min_x));
        let mut best_y = base_y.clamp(min_y, max_y.max(min_y));
        let mut best_score = -2.0f32;
        let patch_stride = if tw * th > 1600 { 2 } else { 1 };

        let mut y = min_y;
        while y <= max_y {
            let mut x = min_x;
            while x <= max_x {
                let s = ncc_at(frame, x, y, tw, th, &tpl, tpl_norm, patch_stride);
                if s > best_score {
                    best_score = s;
                    best_x = x;
                    best_y = y;
                }
                x += 2;
            }
            y += 2;
        }

        // Fine pass (step 1) in a small window around the coarse peak.
        let f_min_x = half_w.max(best_x - 3);
        let f_max_x = ((frame.width as i32 - 1) - half_w).min(best_x + 3);
        let f_min_y = half_h.max(best_y - 3);
        let f_max_y = ((frame.height as i32 - 1) - half_h).min(best_y + 3);
        let mut fine_x = best_x;
        let mut fine_y = best_y;
        let mut fine_score = -2.0f32;
        for y in f_min_y..=f_max_y {
            for x in f_min_x..=f_max_x {
                let s = ncc_at(frame, x, y, tw, th, &tpl, tpl_norm, 1);
                if s > fine_score {
                    fine_score = s;
                    fine_x = x;
                    fine_y = y;
                }
            }
        }

        if fine_score >= MIN_CONFIDENCE {
            let sx_l = ncc_at(frame, fine_x - 1, fine_y, tw, th, &tpl, tpl_norm, 1);
            let sx_r = ncc_at(frame, fine_x + 1, fine_y, tw, th, &tpl, tpl_norm, 1);
            let sy_u = ncc_at(frame, fine_x, fine_y - 1, tw, th, &tpl, tpl_norm, 1);
            let sy_d = ncc_at(frame, fine_x, fine_y + 1, tw, th, &tpl, tpl_norm, 1);
            let dx_sub = if sx_l > -0.9 && sx_r > -0.9 {
                parabolic_offset(sx_l, fine_score, sx_r)
            } else {
                0.0
            };
            let dy_sub = if sy_u > -0.9 && sy_d > -0.9 {
                parabolic_offset(sy_u, fine_score, sy_d)
            } else {
                0.0
            };
            cx = (fine_x as f32 + dx_sub)
                .clamp(half_w as f32, (frame.width - 1) as f32 - half_w as f32);
            cy = (fine_y as f32 + dy_sub)
                .clamp(half_h as f32, (frame.height - 1) as f32 - half_h as f32);

            // Gentle template adaptation under high confidence.
            if fine_score >= ADAPT_CONFIDENCE {
                let (fresh, _, _) = extract_template(frame, fine_x, fine_y, tw, th);
                let mut norm_sq = 0.0f32;
                for (old, new) in tpl.iter_mut().zip(fresh.iter()) {
                    *old = (1.0 - ADAPT_ALPHA) * *old + ADAPT_ALPHA * *new;
                    norm_sq += (*old) * (*old);
                }
                tpl_norm = norm_sq.sqrt();
            }
        }
        out.push((idx, cx, cy, fine_score.max(0.0)));
    }
    out
}

/// Core pure-Rust tracking function over in-memory grayscale frames.
pub fn track_frames(
    frames: &[GrayFrame],
    timestamps: &[f64],
    anchor_idx: usize,
    roi: TrackBox,
    direction: TrackDirection,
) -> Vec<TrackSample> {
    if frames.is_empty() || frames.len() != timestamps.len() || anchor_idx >= frames.len() {
        return Vec::new();
    }
    let roi = roi.normalized();
    let fw = frames[anchor_idx].width as f32;
    let fh = frames[anchor_idx].height as f32;
    let (acx_n, acy_n) = roi.center();
    let start_cx = acx_n * fw;
    let start_cy = acy_n * fh;
    let tw = ((roi.w * fw).round() as usize)
        .clamp(12, frames[anchor_idx].width.saturating_sub(2).max(12));
    let th = ((roi.h * fh).round() as usize)
        .clamp(12, frames[anchor_idx].height.saturating_sub(2).max(12));

    let mut raw: Vec<(usize, f32, f32, f32)> = Vec::new();

    if matches!(direction, TrackDirection::Backward | TrackDirection::Both) {
        let back: Vec<usize> = (0..=anchor_idx).rev().collect();
        let mut pts = track_sequence(frames, &back, start_cx, start_cy, tw, th);
        pts.reverse();
        if matches!(direction, TrackDirection::Both) {
            pts.pop(); // anchor is added by forward pass
        }
        raw.extend(pts);
    }
    if matches!(direction, TrackDirection::Forward | TrackDirection::Both) {
        let fwd: Vec<usize> = (anchor_idx..frames.len()).collect();
        let pts = track_sequence(frames, &fwd, start_cx, start_cy, tw, th);
        raw.extend(pts);
    }

    raw.into_iter()
        .map(|(idx, cx, cy, confidence)| {
            let obj_x = cx / fw;
            let obj_y = cy / fh;
            TrackSample {
                timeline_secs: timestamps[idx],
                obj_x,
                obj_y,
                dx: (obj_x - acx_n) as f64,
                dy: (obj_y - acy_n) as f64,
                confidence,
            }
        })
        .collect()
}

fn decode_preview_frame(path: PathBuf, source_secs: f64) -> Option<(Frame, f32)> {
    let at = Rational::approximate(source_secs.max(0.0)).unwrap_or(Rational::ZERO);
    let opts = DecodeOptions::default()
        .starting_at(at)
        .limited_to(1)
        .scaled_to(640, 360)
        .in_software();
    let mut decoder = Decoder::open(&path, &opts).ok()?;
    let frame = decoder.next_frame().ok()??;
    let aspect = (frame.width().max(1) as f32) / (frame.height().max(1) as f32);
    Some((frame, aspect))
}

/// Run VitTrack (ONNX Vision Transformer) across an ordered list of frame indices.
fn track_sequence_vit(
    tracker: &mut VitTracker,
    frames: &[(Vec<u8>, u32, u32)],
    indices: &[usize],
    roi: TrackBox,
) -> Result<Vec<(usize, f32, f32, f32)>, String> {
    let Some(&first_idx) = indices.first() else {
        return Ok(Vec::new());
    };
    let (ref first_px, fw, fh) = frames[first_idx];
    let init_rect = TrackRect {
        x: roi.x * fw as f32,
        y: roi.y * fh as f32,
        w: roi.w * fw as f32,
        h: roi.h * fh as f32,
    };
    tracker.init(first_px, fw, fh, init_rect);
    let (cx0, cy0) = init_rect.center();

    let mut out = Vec::with_capacity(indices.len());
    out.push((first_idx, cx0, cy0, 1.0));

    for &idx in &indices[1..] {
        let (ref px, w, h) = frames[idx];
        let (_located, rect, score) = tracker.update(px, w, h)?;
        let (cx, cy) = rect.center();
        out.push((idx, cx, cy, score.clamp(0.0, 1.0)));
    }
    Ok(out)
}

fn decode_and_track(
    path: PathBuf,
    range_start_tl: f64,
    range_end_tl: f64,
    anchor_tl: f64,
    clip_start_tl: f64,
    source_in_secs: f64,
    speed: f64,
    roi: TrackBox,
    direction: TrackDirection,
    aspect: f32,
    progress: Arc<AtomicU32>,
    cancel: Arc<AtomicBool>,
) -> Result<Vec<TrackSample>, String> {
    let speed = if speed.is_finite() && speed > 0.01 {
        speed
    } else {
        1.0
    };
    let roi = roi.normalized();
    let span_tl = (range_end_tl - range_start_tl).max(0.05);
    let target_fps = (SAMPLE_FPS as f64)
        .min((MAX_FRAMES as f64) / span_tl)
        .clamp(2.0, SAMPLE_FPS as f64);
    let src_start = (source_in_secs + (range_start_tl - clip_start_tl) * speed).max(0.0);
    let rate =
        FrameRate::approximated(target_fps * speed).unwrap_or(FrameRate::from_int(SAMPLE_FPS));
    let w = ANALYSIS_MAX_W;
    let h = ((ANALYSIS_MAX_W as f32 / aspect.max(0.25)).round() as u32).clamp(96, 480) & !1;
    let max_decode = ((span_tl * target_fps).ceil() as u64).clamp(2, MAX_FRAMES as u64);
    let start_rat = Rational::approximate(src_start).unwrap_or(Rational::ZERO);

    let opts = DecodeOptions::default()
        .starting_at(start_rat)
        .limited_to(max_decode)
        .scaled_to(w, h)
        .at_rate(rate)
        .in_software();

    let mut decoder =
        Decoder::open(&path, &opts).map_err(|e| format!("Could not open video: {e}"))?;

    // Fast streaming path for Forward tracking using VitTrack (minimal RAM!).
    if matches!(direction, TrackDirection::Forward) {
        if let Ok(mut tracker) = VitTracker::load() {
            let mut samples = Vec::new();
            let mut idx = 0usize;
            let (acx_n, acy_n) = roi.center();
            while let Some(frame) = decoder
                .next_frame()
                .map_err(|e| format!("Decode failed: {e}"))?
            {
                if cancel.load(Ordering::Relaxed) {
                    return Err("Tracking cancelled.".to_owned());
                }
                let tl_t = range_start_tl + (idx as f64) / target_fps;
                if tl_t > range_end_tl + 0.05 {
                    break;
                }
                let fw = frame.width() as f32;
                let fh = frame.height() as f32;
                let (obj_x, obj_y, score) = if idx == 0 {
                    let init_rect = TrackRect {
                        x: roi.x * fw,
                        y: roi.y * fh,
                        w: roi.w * fw,
                        h: roi.h * fh,
                    };
                    tracker.init(frame.pixels(), frame.width(), frame.height(), init_rect);
                    let (cx, cy) = init_rect.center();
                    (cx / fw, cy / fh, 1.0)
                } else {
                    let (_, rect, score) =
                        tracker.update(frame.pixels(), frame.width(), frame.height())?;
                    let (cx, cy) = rect.center();
                    (cx / fw, cy / fh, score.clamp(0.0, 1.0))
                };
                samples.push(TrackSample {
                    timeline_secs: tl_t.clamp(range_start_tl, range_end_tl),
                    obj_x,
                    obj_y,
                    dx: (obj_x - acx_n) as f64,
                    dy: (obj_y - acy_n) as f64,
                    confidence: score,
                });
                idx += 1;
                let p = (idx as f32 / max_decode as f32).clamp(0.0, 0.99);
                progress.store(p.to_bits(), Ordering::Relaxed);
            }
            if samples.len() < 2 {
                return Err("Not enough frames to track in this clip range.".to_owned());
            }
            progress.store(1.0f32.to_bits(), Ordering::Relaxed);
            return Ok(samples);
        }
    }

    // Buffered path (Backward / Both, or NCC fallback when ONNX is unavailable).
    let mut rgba_frames: Vec<(Vec<u8>, u32, u32)> = Vec::new();
    let mut timestamps = Vec::new();
    let mut idx = 0usize;

    while let Some(frame) = decoder
        .next_frame()
        .map_err(|e| format!("Decode failed: {e}"))?
    {
        if cancel.load(Ordering::Relaxed) {
            return Err("Tracking cancelled.".to_owned());
        }
        let tl_t = range_start_tl + (idx as f64) / target_fps;
        if tl_t > range_end_tl + 0.05 {
            break;
        }
        rgba_frames.push((frame.pixels().to_vec(), frame.width(), frame.height()));
        timestamps.push(tl_t.clamp(range_start_tl, range_end_tl));
        idx += 1;
        let p = ((idx as f32 / max_decode as f32) * 0.55).clamp(0.0, 0.55);
        progress.store(p.to_bits(), Ordering::Relaxed);
    }

    if rgba_frames.len() < 2 {
        return Err("Not enough frames to track in this clip range.".to_owned());
    }

    let anchor_idx = timestamps
        .iter()
        .enumerate()
        .min_by(|a, b| (a.1 - anchor_tl).abs().total_cmp(&(b.1 - anchor_tl).abs()))
        .map(|(i, _)| i)
        .unwrap_or(0);

    // Prefer VitTrack AI ONNX model; fall back cleanly to NCC if it cannot load.
    if let Ok(mut tracker) = VitTracker::load() {
        let (acx_n, acy_n) = roi.center();
        let fw = rgba_frames[anchor_idx].1 as f32;
        let fh = rgba_frames[anchor_idx].2 as f32;
        let mut raw: Vec<(usize, f32, f32, f32)> = Vec::new();
        if matches!(direction, TrackDirection::Backward | TrackDirection::Both) {
            let back: Vec<usize> = (0..=anchor_idx).rev().collect();
            let mut pts = track_sequence_vit(&mut tracker, &rgba_frames, &back, roi)?;
            pts.reverse();
            if matches!(direction, TrackDirection::Both) {
                pts.pop();
            }
            raw.extend(pts);
        }
        if matches!(direction, TrackDirection::Forward | TrackDirection::Both) {
            let fwd: Vec<usize> = (anchor_idx..rgba_frames.len()).collect();
            let pts = track_sequence_vit(&mut tracker, &rgba_frames, &fwd, roi)?;
            raw.extend(pts);
        }
        progress.store(1.0f32.to_bits(), Ordering::Relaxed);
        return Ok(raw
            .into_iter()
            .map(|(i, cx, cy, score)| {
                let obj_x = cx / fw;
                let obj_y = cy / fh;
                TrackSample {
                    timeline_secs: timestamps[i],
                    obj_x,
                    obj_y,
                    dx: (obj_x - acx_n) as f64,
                    dy: (obj_y - acy_n) as f64,
                    confidence: score,
                }
            })
            .collect());
    }

    let gray_frames: Vec<GrayFrame> = rgba_frames
        .iter()
        .map(|(px, w, h)| GrayFrame::from_rgba(px, *w, *h))
        .collect();
    let samples = track_frames(&gray_frames, &timestamps, anchor_idx, roi, direction);
    progress.store(1.0f32.to_bits(), Ordering::Relaxed);
    Ok(samples)
}

impl TrackerPane {
    pub fn data(&self) -> TrackerData {
        if !self.open {
            return TrackerData::default();
        }
        let options: Vec<SharedString> = self
            .target_options
            .iter()
            .map(|o| SharedString::from(o.label.as_str()))
            .collect();
        let progress = f32::from_bits(self.progress.load(Ordering::Relaxed)).clamp(0.0, 1.0);
        TrackerData {
            open: true,
            has_preview: self.preview.is_some(),
            preview: self.preview.clone().unwrap_or_default(),
            aspect: self.frame_aspect.clamp(0.4, 2.6),
            box_x: self.roi.x,
            box_y: self.roi.y,
            box_w: self.roi.w,
            box_h: self.roi.h,
            direction: self.direction.to_index(),
            maintain_offset: self.maintain_offset,
            target_options: ModelRc::from(Rc::new(VecModel::from(options))),
            target_index: self
                .target_index
                .min(self.target_options.len().saturating_sub(1)) as i32,
            running: self.running,
            progress,
            status: self.status.as_str().into(),
        }
    }
}

impl Studio {
    /// Open Track Object for the given (or selected) video clip.
    pub fn open_tracker(&mut self, id: Option<&str>) {
        self.flush_commit();
        let doc = self.doc();
        let chosen = id.and_then(|s| doc_view::parse::<ItemId>(s)).or_else(|| {
            self.selection
                .iter()
                .find_map(|s| doc_view::parse::<ItemId>(s))
        });
        let Some(source_id) = chosen else {
            self.warn("Select a video clip to track an object.");
            return;
        };
        let Some(item) = doc_view::item(doc, source_id) else {
            return;
        };
        if self.kind(item) != doc_view::Kind::Video {
            self.warn("Object tracking works on video clips.");
            return;
        }
        let Some(media) = doc_view::media_of(doc, item) else {
            self.warn("Clip has no media file.");
            return;
        };
        if media.path.is_empty() {
            self.warn("Clip media path is empty.");
            return;
        }

        let clip_start = doc_view::start_s(item);
        let clip_end = doc_view::end_s(item);
        let playhead = (self.playhead as f64).clamp(clip_start, clip_end);
        let source_in = doc_view::in_point_s(item);
        let speed = doc_view::speed(item);
        let anchor_source = source_in + (playhead - clip_start) * speed;
        let aspect = media
            .size
            .map(|s| (s.width.get() as f32) / (s.height.get() as f32))
            .unwrap_or_else(|| {
                let (w, h) = self.output_size();
                (w.max(1) as f32) / (h.max(1) as f32)
            });

        // Build target list: Self (lock on object) + all other unlocked visual clips overlapping the source.
        let mut target_options = vec![TrackTargetOption {
            item: None,
            label: "Self (Lock on Object / Stabilize)".to_owned(),
        }];
        for (other_id, other) in doc_view::items(doc) {
            if other_id == source_id
                || !self.kind(other).is_visual()
                || self.lane_locked(other.lane)
            {
                continue;
            }
            let os = doc_view::start_s(other);
            let oe = doc_view::end_s(other);
            if oe <= clip_start || os >= clip_end {
                continue;
            }
            let label = if other.name.is_empty() {
                "Overlay Clip".to_owned()
            } else {
                other.name.clone()
            };
            target_options.push(TrackTargetOption {
                item: Some(other_id),
                label,
            });
        }
        // Default to the first overlapping overlay clip if there is one!
        let default_target = if target_options.len() > 1 { 1 } else { 0 };

        let media_path = PathBuf::from(&media.path);
        self.tracker = TrackerPane {
            open: true,
            source_item: Some(source_id),
            anchor_timeline_secs: playhead,
            clip_start_secs: clip_start,
            clip_end_secs: clip_end,
            source_speed: speed,
            media_path: Some(media_path.clone()),
            frame_aspect: aspect,
            preview: None,
            preview_loading: true,
            roi: TrackBox::default(),
            direction: TrackDirection::Forward,
            maintain_offset: true,
            target_options,
            target_index: default_target,
            running: false,
            progress: Arc::new(AtomicU32::new(0.0f32.to_bits())),
            cancel: Arc::new(AtomicBool::new(false)),
            status: "Drag a box around the object to track with VitTrack AI (ONNX).".to_owned(),
        };

        // Decode anchor frame preview on a background thread.
        spawn_long_in_project(
            move || decode_preview_frame(media_path, anchor_source),
            move |studio, _, _, result| {
                studio.tracker.preview_loading = false;
                if let Some((frame, asp)) = result {
                    studio.tracker.preview = Some(image_of(&frame));
                    studio.tracker.frame_aspect = asp;
                } else {
                    studio.tracker.status =
                        "Could not load frame preview, but tracking can still run.".to_owned();
                }
            },
        );
    }

    pub fn close_tracker(&mut self) {
        self.tracker.cancel.store(true, Ordering::Relaxed);
        self.tracker.open = false;
        self.tracker.running = false;
        self.tracker.preview = None;
    }

    pub fn start_tracking(&mut self) {
        if !self.tracker.open || self.tracker.running {
            return;
        }
        let Some(source_id) = self.tracker.source_item else {
            return;
        };
        let Some(path) = self.tracker.media_path.clone() else {
            return;
        };
        let Some(source_item) = doc_view::item(self.doc(), source_id) else {
            return;
        };
        let source_in = doc_view::in_point_s(source_item);
        let speed = self.tracker.source_speed;
        let clip_start = self.tracker.clip_start_secs;
        let clip_end = self.tracker.clip_end_secs;
        let anchor_tl = self.tracker.anchor_timeline_secs;
        let direction = self.tracker.direction;
        let roi = self.tracker.roi.normalized();
        let aspect = self.tracker.frame_aspect;
        let maintain_offset = self.tracker.maintain_offset;

        let chosen = self
            .tracker
            .target_options
            .get(self.tracker.target_index)
            .and_then(|o| o.item);
        let attach_self = chosen.is_none();
        let target_item = chosen.unwrap_or(source_id);

        let (range_start, range_end) = match direction {
            TrackDirection::Forward => (anchor_tl, clip_end),
            TrackDirection::Backward => (clip_start, anchor_tl),
            TrackDirection::Both => (clip_start, clip_end),
        };
        if range_end - range_start < 0.08 {
            self.tracker.status =
                "Move the playhead inside the clip to track in that direction.".to_owned();
            return;
        }

        let progress = Arc::new(AtomicU32::new(0.0f32.to_bits()));
        let cancel = Arc::new(AtomicBool::new(false));
        self.tracker.running = true;
        self.tracker.progress = Arc::clone(&progress);
        self.tracker.cancel = Arc::clone(&cancel);
        self.tracker.status = "Tracking object with VitTrack AI…".to_owned();

        spawn_long_in_project(
            move || TrackResult {
                target_item,
                attach_self,
                maintain_offset,
                samples: decode_and_track(
                    path,
                    range_start,
                    range_end,
                    anchor_tl,
                    clip_start,
                    source_in,
                    speed,
                    roi,
                    direction,
                    aspect,
                    progress,
                    cancel,
                ),
            },
            move |studio, _, _, result| {
                studio.tracker.running = false;
                match result.samples {
                    Ok(samples) => {
                        studio.apply_track_result(
                            result.target_item,
                            result.attach_self,
                            result.maintain_offset,
                            samples,
                        );
                    }
                    Err(err) => {
                        studio.tracker.status = err;
                    }
                }
            },
        );
    }

    fn apply_track_result(
        &mut self,
        target_id: ItemId,
        attach_self: bool,
        maintain_offset: bool,
        samples: Vec<TrackSample>,
    ) {
        let Some(target) = doc_view::item(self.doc(), target_id).cloned() else {
            self.tracker.status = "Target clip no longer exists.".to_owned();
            return;
        };
        let target_start = doc_view::start_s(&target);
        let target_end = doc_view::end_s(&target);
        let anchor_content =
            doc_view::content_at(&target, doc_view::tick(self.tracker.anchor_timeline_secs));
        let base_x = doc_view::value_at(&target.picture.offset_x, anchor_content);
        let base_y = doc_view::value_at(&target.picture.offset_y, anchor_content);

        let mut commands = Vec::with_capacity(samples.len() * 2);
        let mut applied_frames = 0usize;
        for s in &samples {
            if s.timeline_secs < target_start - 0.01 || s.timeline_secs > target_end + 0.01 {
                continue;
            }
            let at = doc_view::content_at(&target, doc_view::tick(s.timeline_secs));
            let (ox, oy) = if attach_self {
                // Lock tracked object in place by counter-translating the clip.
                (base_x - s.dx, base_y - s.dy)
            } else if maintain_offset {
                (base_x + s.dx, base_y + s.dy)
            } else {
                (s.obj_x as f64 - 0.5, s.obj_y as f64 - 0.5)
            };
            commands.push(Command::SetClipKey {
                item: target_id,
                property: KeyProperty::OffsetX,
                at,
                value: ox,
                ease: Ease::LINEAR,
            });
            commands.push(Command::SetClipKey {
                item: target_id,
                property: KeyProperty::OffsetY,
                at,
                value: oy,
                ease: Ease::LINEAR,
            });
            applied_frames += 1;
        }

        if commands.is_empty() {
            self.tracker.status = "No tracked frames overlapped the target clip.".to_owned();
            return;
        }
        let target_name = if target.name.is_empty() {
            "clip".to_owned()
        } else {
            target.name.clone()
        };
        self.close_tracker();
        if self.apply(Command::Batch { commands }).is_some() {
            self.notify(
                &format!("Tracked object across {applied_frames} frames on \"{target_name}\""),
                false,
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn synth_square_frame(w: usize, h: usize, cx: f32, cy: f32, r: f32) -> GrayFrame {
        let mut data = vec![0.1f32; w * h];
        for y in 0..h {
            for x in 0..w {
                let dx = x as f32 - cx;
                let dy = y as f32 - cy;
                // Give the target internal texture (gradient + cross) so NCC locks sharply.
                if dx.abs() <= r && dy.abs() <= r {
                    let stripe = ((dx + dy) * 0.5).sin() * 0.25;
                    let ring = (-(dx * dx + dy * dy) / (r * r * 0.6)).exp() * 0.6;
                    data[y * w + x] = (0.25 + ring + stripe).clamp(0.0, 1.0);
                }
            }
        }
        GrayFrame {
            width: w,
            height: h,
            data,
        }
    }

    #[test]
    fn tracks_moving_object_forward_accurately() {
        let w = 160;
        let h = 100;
        let mut frames = Vec::new();
        let mut ts = Vec::new();
        for i in 0..6 {
            let cx = 50.0 + i as f32 * 8.0;
            let cy = 40.0 + i as f32 * 3.0;
            frames.push(synth_square_frame(w, h, cx, cy, 10.0));
            ts.push(i as f64 / 15.0);
        }
        let roi = TrackBox {
            x: (50.0 - 12.0) / w as f32,
            y: (40.0 - 12.0) / h as f32,
            w: 24.0 / w as f32,
            h: 24.0 / h as f32,
        };
        let samples = track_frames(&frames, &ts, 0, roi, TrackDirection::Forward);
        assert_eq!(samples.len(), 6);
        let last = samples.last().unwrap();
        let expected_dx = (40.0) / w as f64;
        let expected_dy = (15.0) / h as f64;
        assert!(
            (last.dx - expected_dx).abs() < 0.015,
            "dx={}, expected={}",
            last.dx,
            expected_dx
        );
        assert!(
            (last.dy - expected_dy).abs() < 0.015,
            "dy={}, expected={}",
            last.dy,
            expected_dy
        );
        assert!(last.confidence > 0.85);
    }

    #[test]
    fn tracks_moving_object_both_directions_from_middle() {
        let w = 160;
        let h = 100;
        let mut frames = Vec::new();
        let mut ts = Vec::new();
        for i in 0..5 {
            let cx = 60.0 + i as f32 * 6.0;
            frames.push(synth_square_frame(w, h, cx, 50.0, 10.0));
            ts.push(i as f64 / 15.0);
        }
        // Anchor at middle frame (i = 2, cx = 72)
        let roi = TrackBox {
            x: (72.0 - 12.0) / w as f32,
            y: (50.0 - 12.0) / h as f32,
            w: 24.0 / w as f32,
            h: 24.0 / h as f32,
        };
        let samples = track_frames(&frames, &ts, 2, roi, TrackDirection::Both);
        assert_eq!(samples.len(), 5);
        assert!((samples[0].dx - (-12.0 / w as f64)).abs() < 0.015);
        assert!((samples[2].dx - 0.0).abs() < 0.005);
        assert!((samples[4].dx - (12.0 / w as f64)).abs() < 0.015);
    }
}

// SPDX-License-Identifier: AGPL-3.0-or-later
// SPDX-FileCopyrightText: 2026 Concat contributors

//! Single-object visual tracking via OpenCV Zoo's **VitTrack**
//! (`object_tracking_vittrack_2023sep.onnx`, Apache-2.0, ~698 KB).
//!
//! A Vision Transformer Siamese tracker compiled into the binary (just like
//! [`crate::faces`]), tracking both position and scale through rotation,
//! lighting shifts, and partial occlusion with a true confidence score.
//!
//! Runs directly on CPU via ONNX Runtime (`from_bytes_on_cpu`), matching
//! OpenCV's `cv::TrackerVit` preprocessing and postprocessing math.

use std::f32::consts::PI;

use crate::runtime::{Input, Model};

/// The compiled-in VitTrack ONNX model (Apache-2.0, OpenCV Zoo).
const MODEL: &[u8] = include_bytes!("../models/object_tracking_vittrack_2023sep.onnx");

const TEMPLATE_SIDE: usize = 128;
const SEARCH_SIDE: usize = 256;
const MAP_SIDE: usize = 16;

/// ImageNet RGB normalization expected by VitTrack.
const MEAN: [f32; 3] = [0.485, 0.456, 0.406];
const STD: [f32; 3] = [0.229, 0.224, 0.225];

/// Score floor matching OpenCV's `TrackerVit::Params::tracking_score_threshold`.
pub const DEFAULT_SCORE_THRESHOLD: f32 = 0.20;

/// Axis-aligned bounding box in pixel coordinates.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TrackRect {
    /// Left edge in pixels.
    pub x: f32,
    /// Top edge in pixels.
    pub y: f32,
    /// Width in pixels.
    pub w: f32,
    /// Height in pixels.
    pub h: f32,
}

impl TrackRect {
    /// Center point `(cx, cy)` of the bounding box in pixels.
    pub fn center(self) -> (f32, f32) {
        (self.x + self.w * 0.5, self.y + self.h * 0.5)
    }
}

/// Stateful VitTrack single-object tracker.
pub struct VitTracker {
    model: Model,
    hann: [f32; MAP_SIDE * MAP_SIDE],
    template: Vec<f32>,
    last: TrackRect,
    score: f32,
    threshold: f32,
}

impl VitTracker {
    /// Load the embedded VitTrack ONNX model on CPU.
    pub fn load() -> Result<Self, String> {
        let threads = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(2)
            .clamp(1, 4);
        let model = Model::from_bytes_on_cpu(MODEL, threads)?;
        Ok(Self {
            model,
            hann: hann2d(),
            template: Vec::new(),
            last: TrackRect {
                x: 0.0,
                y: 0.0,
                w: 1.0,
                h: 1.0,
            },
            score: -1.0,
            threshold: DEFAULT_SCORE_THRESHOLD,
        })
    }

    /// Initialize tracking from an 8-bit RGBA frame and a pixel bounding box.
    pub fn init(&mut self, rgba: &[u8], width: u32, height: u32, bbox: TrackRect) {
        let clamped = clip_rect(bbox, width as f32, height as f32, 4.0);
        let (blob, _) = crop_and_blob(rgba, width, height, clamped, 2.0, TEMPLATE_SIDE);
        self.template = blob;
        self.last = clamped;
        self.score = 1.0;
    }

    /// Track the target into the next 8-bit RGBA frame.
    ///
    /// Returns `(located, bbox, score)`. When `located` is `false`, `bbox`
    /// keeps the last confident location.
    pub fn update(
        &mut self,
        rgba: &[u8],
        width: u32,
        height: u32,
    ) -> Result<(bool, TrackRect, f32), String> {
        if self.template.is_empty() {
            return Err("VitTracker::update called before init".to_owned());
        }
        let (search, crop_size) = crop_and_blob(rgba, width, height, self.last, 4.0, SEARCH_SIDE);

        let outputs = self.model.run(
            vec![
                Input {
                    name: "template",
                    dims: vec![1, 3, TEMPLATE_SIDE, TEMPLATE_SIDE],
                    data: self.template.clone().into(),
                },
                Input {
                    name: "search",
                    dims: vec![1, 3, SEARCH_SIDE, SEARCH_SIDE],
                    data: search.into(),
                },
            ],
            &["output1", "output2", "output3"],
        )?;

        let conf = &outputs[0].data;
        let size_map = &outputs[1].data;
        let offset_map = &outputs[2].data;
        let plane = MAP_SIDE * MAP_SIDE;
        if conf.len() < plane || size_map.len() < 2 * plane || offset_map.len() < 2 * plane {
            return Err("VitTrack returned unexpected output shapes".to_owned());
        }

        let mut best_val = -f32::INFINITY;
        let mut best_x = MAP_SIDE / 2;
        let mut best_y = MAP_SIDE / 2;
        for y in 0..MAP_SIDE {
            for x in 0..MAP_SIDE {
                let idx = y * MAP_SIDE + x;
                let v = conf[idx] * self.hann[idx];
                if v > best_val {
                    best_val = v;
                    best_x = x;
                    best_y = y;
                }
            }
        }
        self.score = best_val;

        if best_val >= self.threshold {
            let cell = best_y * MAP_SIDE + best_x;
            let cx = (best_x as f32 + offset_map[cell]) / MAP_SIDE as f32;
            let cy = (best_y as f32 + offset_map[plane + cell]) / MAP_SIDE as f32;
            let w = size_map[cell].max(0.01);
            let h = size_map[plane + cell].max(0.01);

            let x0 = self.last.x + (self.last.w - crop_size) * 0.5;
            let y0 = self.last.y + (self.last.h - crop_size) * 0.5;
            let next = TrackRect {
                x: (cx - w * 0.5) * crop_size + x0,
                y: (cy - h * 0.5) * crop_size + y0,
                w: w * crop_size,
                h: h * crop_size,
            };
            self.last = clip_rect(next, width as f32, height as f32, 10.0);
            Ok((true, self.last, best_val))
        } else {
            Ok((false, self.last, best_val))
        }
    }

    /// Confidence score returned by the most recent [`VitTracker::update`] call.
    pub fn last_score(&self) -> f32 {
        self.score
    }
}

/// Centered 2D Hanning window matching OpenCV's `hann2d(Size(16, 16), true)`.
fn hann2d() -> [f32; MAP_SIDE * MAP_SIDE] {
    let mut h1 = [0.0f32; MAP_SIDE];
    for (i, slot) in h1.iter_mut().enumerate() {
        *slot = 0.5 * (1.0 - (2.0 * PI * (i + 1) as f32 / (MAP_SIDE + 1) as f32).cos());
    }
    let mut out = [0.0f32; MAP_SIDE * MAP_SIDE];
    for y in 0..MAP_SIDE {
        for x in 0..MAP_SIDE {
            out[y * MAP_SIDE + x] = h1[y] * h1[x];
        }
    }
    out
}

fn clip_rect(rect: TrackRect, img_w: f32, img_h: f32, margin: f32) -> TrackRect {
    let mx = margin.min(img_w).max(1.0);
    let my = margin.min(img_h).max(1.0);
    let x1 = rect.x.clamp(0.0, (img_w - mx).max(0.0));
    let y1 = rect.y.clamp(0.0, (img_h - my).max(0.0));
    let x2 = (rect.x + rect.w).clamp(mx, img_w);
    let y2 = (rect.y + rect.h).clamp(my, img_h);
    TrackRect {
        x: x1,
        y: y1,
        w: (x2 - x1).max(mx),
        h: (y2 - y1).max(my),
    }
}

/// Crop a square context patch around `rect` (sized `ceil(sqrt(w*h) * factor)`),
/// zero-padding outside frame bounds, bilinearly resize to `dst_side x dst_side`,
/// and emit a normalized NCHW float32 RGB tensor.
fn crop_and_blob(
    rgba: &[u8],
    width: u32,
    height: u32,
    rect: TrackRect,
    factor: f32,
    dst_side: usize,
) -> (Vec<f32>, f32) {
    let fw = width as f32;
    let fh = height as f32;
    let crop_sz = ((rect.w * rect.h).max(1.0).sqrt() * factor).ceil().max(4.0);
    let x0 = rect.x + (rect.w - crop_sz) * 0.5;
    let y0 = rect.y + (rect.h - crop_sz) * 0.5;

    let plane = dst_side * dst_side;
    let mut out = vec![0.0f32; 3 * plane];
    let scale = crop_sz / dst_side as f32;

    for dy in 0..dst_side {
        let sy = y0 + (dy as f32 + 0.5) * scale - 0.5;
        for dx in 0..dst_side {
            let sx = x0 + (dx as f32 + 0.5) * scale - 0.5;
            let rgb = sample_rgb_zero_pad(rgba, width as usize, height as usize, fw, fh, sx, sy);
            let idx = dy * dst_side + dx;
            out[idx] = (rgb[0] - MEAN[0]) / STD[0];
            out[plane + idx] = (rgb[1] - MEAN[1]) / STD[1];
            out[2 * plane + idx] = (rgb[2] - MEAN[2]) / STD[2];
        }
    }
    (out, crop_sz)
}

#[inline]
fn sample_rgb_zero_pad(
    rgba: &[u8],
    w: usize,
    h: usize,
    fw: f32,
    fh: f32,
    sx: f32,
    sy: f32,
) -> [f32; 3] {
    if sx < -0.5 || sy < -0.5 || sx > fw - 0.5 || sy > fh - 0.5 || w == 0 || h == 0 {
        return [0.0, 0.0, 0.0];
    }
    let sx = sx.clamp(0.0, fw - 1.0);
    let sy = sy.clamp(0.0, fh - 1.0);
    let x0 = sx.floor() as usize;
    let y0 = sy.floor() as usize;
    let x1 = (x0 + 1).min(w - 1);
    let y1 = (y0 + 1).min(h - 1);
    let fx = sx - x0 as f32;
    let fy = sy - y0 as f32;

    let p = |x: usize, y: usize| -> [f32; 3] {
        let i = (y * w + x) * 4;
        if i + 2 >= rgba.len() {
            return [0.0, 0.0, 0.0];
        }
        [
            rgba[i] as f32 / 255.0,
            rgba[i + 1] as f32 / 255.0,
            rgba[i + 2] as f32 / 255.0,
        ]
    };

    let p00 = p(x0, y0);
    let p10 = p(x1, y0);
    let p01 = p(x0, y1);
    let p11 = p(x1, y1);

    let mut rgb = [0.0f32; 3];
    for c in 0..3 {
        let top = p00[c] * (1.0 - fx) + p10[c] * fx;
        let bot = p01[c] * (1.0 - fx) + p11[c] * fx;
        rgb[c] = top * (1.0 - fy) + bot * fy;
    }
    rgb
}

#[cfg(test)]
mod tests {
    use super::*;

    fn synthetic_rgba(w: u32, h: u32, cx: f32, cy: f32, r: f32) -> Vec<u8> {
        let mut out = vec![30u8; (w * h * 4) as usize];
        for y in 0..h {
            for x in 0..w {
                let dx = x as f32 - cx;
                let dy = y as f32 - cy;
                let i = ((y * w + x) * 4) as usize;
                if dx.abs() <= r && dy.abs() <= r {
                    out[i] = 230;
                    out[i + 1] = 80;
                    out[i + 2] = 60;
                }
                out[i + 3] = 255;
            }
        }
        out
    }

    #[test]
    fn vittrack_model_loads_and_tracks_moving_target() {
        let (w, h) = (320u32, 240u32);
        let mut tracker = VitTracker::load().expect("VitTrack ONNX model must load");
        let f0 = synthetic_rgba(w, h, 120.0, 120.0, 20.0);
        tracker.init(
            &f0,
            w,
            h,
            TrackRect {
                x: 100.0,
                y: 100.0,
                w: 40.0,
                h: 40.0,
            },
        );
        let f1 = synthetic_rgba(w, h, 145.0, 128.0, 20.0);
        let (located, bbox, score) = tracker.update(&f1, w, h).expect("inference must succeed");
        let (cx, cy) = bbox.center();
        assert!(located, "expected target located, got score={score}");
        assert!(
            (cx - 145.0).abs() < 15.0 && (cy - 128.0).abs() < 15.0,
            "tracked center ({cx}, {cy}) far from (145, 128), score={score}"
        );
    }
}

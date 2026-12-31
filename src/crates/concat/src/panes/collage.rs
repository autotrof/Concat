// SPDX-License-Identifier: AGPL-3.0-or-later
// SPDX-FileCopyrightText: 2026 Concat contributors

//! Video Collage: arrange multiple video or image clips into a DaVinci
//! Resolve-style split/grid collage with configurable layout, spacing, outer
//! margin, rounded corners, and Fill (crop-to-fit) or Fit scaling.

use std::collections::HashSet;

use concat_doc::commands::{ClipMove, Command, ItemPatch};
use concat_doc::model::{
    Animated, Crop, Entry, ItemId, LaneId, Mask, MaskMode, MaskShape, MaskSource, Residual,
};

use crate::doc_view;
use crate::studio::Studio;
use crate::ui::{CollageData, CollageSlotData};

/// The mask name used for collage rounding so re-applying or resetting
/// cleanly replaces/removes it without touching any user-created masks.
const COLLAGE_MASK_NAME: &str = "Collage";

/// Normalized rectangle inside the output canvas `[0, 1] x [0, 1]`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TileRect {
    pub x: f64,
    pub y: f64,
    pub w: f64,
    pub h: f64,
}

/// Built-in layout presets inspired by DaVinci Resolve's Video Collage.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CollagePreset {
    SideBySide,
    Stacked,
    ThreeCols,
    FeaturedLeft,
    FeaturedTop,
    Grid2x2,
    Grid3x2,
    Grid3x3,
    Custom,
}

impl CollagePreset {
    pub const ALL: [CollagePreset; 9] = [
        Self::SideBySide,
        Self::Stacked,
        Self::ThreeCols,
        Self::FeaturedLeft,
        Self::FeaturedTop,
        Self::Grid2x2,
        Self::Grid3x2,
        Self::Grid3x3,
        Self::Custom,
    ];

    pub fn from_index(idx: i32) -> Self {
        Self::ALL
            .get(idx.max(0) as usize)
            .copied()
            .unwrap_or(Self::Grid2x2)
    }

    pub fn to_index(self) -> i32 {
        Self::ALL.iter().position(|&p| p == self).unwrap_or(5) as i32
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::SideBySide => "2 Side by Side",
            Self::Stacked => "2 Stacked",
            Self::ThreeCols => "3 Columns",
            Self::FeaturedLeft => "3 Featured Left",
            Self::FeaturedTop => "3 Featured Top",
            Self::Grid2x2 => "2 × 2 Grid",
            Self::Grid3x2 => "3 × 2 Grid",
            Self::Grid3x3 => "3 × 3 Grid",
            Self::Custom => "Custom Grid",
        }
    }

    /// Pick the best matching default preset for `count` selected clips.
    pub fn best_for_count(count: usize) -> Self {
        match count {
            0..=2 => Self::SideBySide,
            3 => Self::FeaturedLeft,
            4 => Self::Grid2x2,
            5..=6 => Self::Grid3x2,
            _ => Self::Grid3x3,
        }
    }
}

/// Fit mode inside each collage tile.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CollageFit {
    /// Center-crop each clip to fill its tile edge-to-edge with no distortion.
    Fill,
    /// Scale each clip to fit whole inside its tile without cropping.
    Fit,
}

/// State of the Video Collage dialog.
#[derive(Clone, Debug)]
pub struct CollagePane {
    pub open: bool,
    pub targets: Vec<ItemId>,
    pub preset: CollagePreset,
    pub rows: i32,
    pub cols: i32,
    /// Gap between tiles as percentage of canvas (0..=10).
    pub gap_pct: f32,
    /// Outer margin around the collage as percentage of canvas (0..=10).
    pub margin_pct: f32,
    /// Corner roundness as percentage (0..=100, maps to mask roundness 0..=1).
    pub roundness_pct: f32,
    pub fit_mode: CollageFit,
    /// When true, move selected clips onto separate video tracks aligned to
    /// the earliest clip's start so all tiles play simultaneously.
    pub stack_clips: bool,
}

impl Default for CollagePane {
    fn default() -> Self {
        Self {
            open: false,
            targets: Vec::new(),
            preset: CollagePreset::Grid2x2,
            rows: 2,
            cols: 2,
            gap_pct: 2.0,
            margin_pct: 2.0,
            roundness_pct: 12.0,
            fit_mode: CollageFit::Fill,
            stack_clips: false,
        }
    }
}

/// Compute normalized `[0, 1]` tile rectangles for a preset, grid dimensions,
/// outer margin (fraction of canvas), and inner gap (fraction of canvas).
pub fn layout_tiles(
    preset: CollagePreset,
    custom_rows: i32,
    custom_cols: i32,
    margin_pct: f32,
    gap_pct: f32,
    aspect: f64,
) -> Vec<TileRect> {
    let aspect = if aspect.is_finite() && aspect > 0.05 {
        aspect
    } else {
        16.0 / 9.0
    };
    let m = (margin_pct.clamp(0.0, 20.0) as f64) / 100.0;
    let g = (gap_pct.clamp(0.0, 20.0) as f64) / 100.0;

    // Equalize visual gap/margin thickness horizontally and vertically by
    // compensating with the frame's aspect ratio (base reference: height).
    let my = m;
    let mx = m / aspect;
    let gy = g;
    let gx = g / aspect;

    let inner_x = mx.min(0.45);
    let inner_y = my.min(0.45);
    let inner_w = (1.0 - 2.0 * inner_x).max(0.1);
    let inner_h = (1.0 - 2.0 * inner_y).max(0.1);

    let grid = |rows: usize, cols: usize| -> Vec<TileRect> {
        let rows = rows.clamp(1, 4);
        let cols = cols.clamp(1, 4);
        let total_gx = gx * (cols.saturating_sub(1) as f64);
        let total_gy = gy * (rows.saturating_sub(1) as f64);
        let cell_w = ((inner_w - total_gx) / cols as f64).max(0.02);
        let cell_h = ((inner_h - total_gy) / rows as f64).max(0.02);
        let mut out = Vec::with_capacity(rows * cols);
        for r in 0..rows {
            for c in 0..cols {
                out.push(TileRect {
                    x: inner_x + c as f64 * (cell_w + gx),
                    y: inner_y + r as f64 * (cell_h + gy),
                    w: cell_w,
                    h: cell_h,
                });
            }
        }
        out
    };

    match preset {
        CollagePreset::SideBySide => grid(1, 2),
        CollagePreset::Stacked => grid(2, 1),
        CollagePreset::ThreeCols => grid(1, 3),
        CollagePreset::FeaturedLeft => {
            let left_w = ((inner_w - gx) * 0.5).max(0.04);
            let right_w = ((inner_w - gx) - left_w).max(0.04);
            let half_h = ((inner_h - gy) * 0.5).max(0.04);
            vec![
                TileRect {
                    x: inner_x,
                    y: inner_y,
                    w: left_w,
                    h: inner_h,
                },
                TileRect {
                    x: inner_x + left_w + gx,
                    y: inner_y,
                    w: right_w,
                    h: half_h,
                },
                TileRect {
                    x: inner_x + left_w + gx,
                    y: inner_y + half_h + gy,
                    w: right_w,
                    h: half_h,
                },
            ]
        }
        CollagePreset::FeaturedTop => {
            let top_h = ((inner_h - gy) * 0.5).max(0.04);
            let bot_h = ((inner_h - gy) - top_h).max(0.04);
            let half_w = ((inner_w - gx) * 0.5).max(0.04);
            vec![
                TileRect {
                    x: inner_x,
                    y: inner_y,
                    w: inner_w,
                    h: top_h,
                },
                TileRect {
                    x: inner_x,
                    y: inner_y + top_h + gy,
                    w: half_w,
                    h: bot_h,
                },
                TileRect {
                    x: inner_x + half_w + gx,
                    y: inner_y + top_h + gy,
                    w: half_w,
                    h: bot_h,
                },
            ]
        }
        CollagePreset::Grid2x2 => grid(2, 2),
        CollagePreset::Grid3x2 => grid(2, 3),
        CollagePreset::Grid3x3 => grid(3, 3),
        CollagePreset::Custom => grid(custom_rows.max(1) as usize, custom_cols.max(1) as usize),
    }
}

/// Exact transform, optional crop, and optional rounded-rectangle mask needed
/// to place a source clip of size `source` into `tile` on a canvas of `frame`.
#[derive(Clone, Debug, PartialEq)]
pub struct TilePlacement {
    pub offset_x: f64,
    pub offset_y: f64,
    pub scale: f64,
    pub crop: Option<Crop>,
    pub mask_box: Option<(f64, f64, f64)>, // (width_short, height_short, roundness)
}

/// Compute exact placement matching `concat-render` and `concat-core::mask`.
pub fn compute_tile_placement(
    tile: TileRect,
    source: (f64, f64),
    frame: (f64, f64),
    fit_mode: CollageFit,
    roundness_pct: f32,
) -> TilePlacement {
    let fw = frame.0.max(1.0);
    let fh = frame.1.max(1.0);
    let sw = if source.0.is_finite() && source.0 > 1.0 {
        source.0
    } else {
        fw
    };
    let sh = if source.1.is_finite() && source.1 > 1.0 {
        source.1
    } else {
        fh
    };

    let tw = (tile.w * fw).max(1.0);
    let th = (tile.h * fh).max(1.0);

    let offset_x = (tile.x + tile.w * 0.5) - 0.5;
    let offset_y = (tile.y + tile.h * 0.5) - 0.5;

    let (crop, kept_w, kept_h) = match fit_mode {
        CollageFit::Fill => {
            let src_aspect = sw / sh;
            let tile_aspect = tw / th;
            if src_aspect > tile_aspect {
                // Source is wider than tile: trim left and right evenly.
                let keep_ratio = (tile_aspect / src_aspect).clamp(0.1, 1.0);
                let edge = ((1.0 - keep_ratio) * 0.5).max(0.0);
                (
                    Some(Crop {
                        left: edge,
                        right: edge,
                        top: 0.0,
                        bottom: 0.0,
                    }),
                    sw * keep_ratio,
                    sh,
                )
            } else {
                // Source is taller than tile: trim top and bottom evenly.
                let keep_ratio = (src_aspect / tile_aspect).clamp(0.1, 1.0);
                let edge = ((1.0 - keep_ratio) * 0.5).max(0.0);
                (
                    Some(Crop {
                        left: 0.0,
                        right: 0.0,
                        top: edge,
                        bottom: edge,
                    }),
                    sw,
                    sh * keep_ratio,
                )
            }
        }
        CollageFit::Fit => (None, sw, sh),
    };

    let fit_factor = (fw / kept_w).min(fh / kept_h);
    let fitted_w = kept_w * fit_factor;
    let fitted_h = kept_h * fit_factor;
    let scale = ((tw / fitted_w).min(th / fitted_h)).clamp(0.05, 8.0);

    let roundness = (roundness_pct.clamp(0.0, 100.0) / 100.0) as f64;
    let mask_box = if roundness > 0.005 {
        let short = fitted_w.min(fitted_h).max(1.0);
        Some((fitted_w / short, fitted_h / short, roundness))
    } else {
        None
    };

    TilePlacement {
        offset_x,
        offset_y,
        scale,
        crop,
        mask_box,
    }
}

fn with_collage_mask(existing: &[Entry<Mask>], mask_box: Option<(f64, f64, f64)>) -> Vec<Mask> {
    let mut masks: Vec<Mask> = doc_view::masks_owned(existing)
        .into_iter()
        .filter(|m| m.name != COLLAGE_MASK_NAME)
        .collect();
    if let Some((width, height, roundness)) = mask_box {
        masks.push(Mask {
            id: doc_view::new_mask_id(),
            name: COLLAGE_MASK_NAME.to_owned(),
            mode: MaskMode::Add,
            invert: false,
            source: MaskSource::Shape {
                shape: MaskShape::Rectangle,
                width: Animated::fixed(width),
                height: Animated::fixed(height),
                roundness: Animated::fixed(roundness),
            },
            x: Animated::fixed(0.0),
            y: Animated::fixed(0.0),
            scale: Animated::fixed(1.0),
            rotation: Animated::fixed(0.0),
            feather: Animated::fixed(0.0),
            expand: Animated::fixed(0.0),
            opacity: Animated::fixed(1.0),
            residual: Residual::default(),
        });
    }
    masks
}

impl CollagePane {
    pub fn data(&self, studio: &Studio) -> CollageData {
        if !self.open {
            return CollageData::default();
        }
        let (fw, fh) = studio.output_size();
        let aspect = (fw.max(1) as f64) / (fh.max(1) as f64);
        let tiles = layout_tiles(
            self.preset,
            self.rows,
            self.cols,
            self.margin_pct,
            self.gap_pct,
            aspect,
        );
        let clip_count = self.targets.len();
        let slots: Vec<CollageSlotData> = tiles
            .iter()
            .enumerate()
            .map(|(i, t)| CollageSlotData {
                x: t.x as f32,
                y: t.y as f32,
                w: t.w as f32,
                h: t.h as f32,
                index: (i + 1) as i32,
                filled: i < clip_count,
            })
            .collect();
        let slot_count = tiles.len();
        let target_label = if clip_count > slot_count {
            format!("{clip_count} clips selected · first {slot_count} placed in layout")
        } else if clip_count == 1 {
            format!("1 clip selected · {slot_count} slots")
        } else {
            format!("{clip_count} clips selected · {slot_count} slots")
        };

        CollageData {
            open: true,
            preset: self.preset.to_index(),
            rows: self.rows,
            cols: self.cols,
            gap_pct: self.gap_pct,
            margin_pct: self.margin_pct,
            roundness_pct: self.roundness_pct,
            fit_mode: match self.fit_mode {
                CollageFit::Fill => 0,
                CollageFit::Fit => 1,
            },
            stack_clips: self.stack_clips,
            aspect: aspect as f32,
            clip_count: clip_count as i32,
            target_label: target_label.into(),
            slots: std::rc::Rc::new(slint::VecModel::from(slots)).into(),
        }
    }
}

impl Studio {
    /// Open Video Collage for the current visual selection (or the right-clicked clip).
    pub fn open_collage(&mut self, id: Option<&str>) {
        self.flush_commit();
        let doc = self.doc();
        let candidates: Vec<String> = match id {
            Some(clicked) => {
                if self.selection.len() > 1 && self.selection.iter().any(|s| s == clicked) {
                    self.selection.clone()
                } else {
                    vec![clicked.to_owned()]
                }
            }
            None => self.selection.clone(),
        };

        let mut seen = HashSet::new();
        let mut targets: Vec<(ItemId, LaneId, concat_doc::time::Tick)> = candidates
            .iter()
            .filter_map(|s| doc_view::parse::<ItemId>(s))
            .filter(|item_id| seen.insert(*item_id))
            .filter_map(|item_id| {
                let item = doc_view::item(doc, item_id)?;
                if !self.kind(item).is_visual() || self.lane_locked(item.lane) {
                    return None;
                }
                Some((item_id, item.lane, item.start))
            })
            .collect();

        if targets.is_empty() {
            self.warn("Select at least one unlocked video or image clip for Video Collage.");
            return;
        }

        // Order clips deterministically: top-to-bottom lane order or left-to-right time.
        targets.sort_by_key(|(_, lane, start)| (*start, doc_view::row_of(doc, *lane).unwrap_or(0)));
        let unique_lanes: HashSet<LaneId> = targets.iter().map(|(_, lane, _)| *lane).collect();
        let should_stack = targets.len() > 1 && unique_lanes.len() < targets.len();

        let item_ids: Vec<ItemId> = targets.into_iter().map(|(id, _, _)| id).collect();
        self.collage.preset = CollagePreset::best_for_count(item_ids.len());
        self.collage.targets = item_ids;
        self.collage.stack_clips = should_stack;
        self.collage.open = true;
    }

    pub fn close_collage(&mut self) {
        self.collage.open = false;
        self.collage.targets.clear();
    }

    /// Apply the configured collage layout to the targeted clips.
    pub fn apply_collage(&mut self) {
        if !self.collage.open {
            return;
        }
        let targets = self.collage.targets.clone();
        if targets.is_empty() {
            self.close_collage();
            return;
        }
        let (fw_u, fh_u) = self.output_size();
        let frame = (fw_u.max(1) as f64, fh_u.max(1) as f64);
        let aspect = frame.0 / frame.1;
        let tiles = layout_tiles(
            self.collage.preset,
            self.collage.rows,
            self.collage.cols,
            self.collage.margin_pct,
            self.collage.gap_pct,
            aspect,
        );
        let placed_count = targets.len().min(tiles.len());
        if placed_count == 0 {
            self.close_collage();
            return;
        }
        let placed_ids = &targets[..placed_count];

        // If stacking is enabled, ensure we have enough unlocked lanes so
        // every placed clip sits on its own track aligned at the earliest start.
        let mut moves: Vec<ClipMove> = Vec::new();
        if self.collage.stack_clips && placed_count > 1 {
            let earliest = placed_ids
                .iter()
                .filter_map(|id| doc_view::item(self.doc(), *id).map(|item| item.start))
                .min()
                .unwrap_or(doc_view::tick(0.0));

            let mut existing_lanes = doc_view::lanes(self.doc());
            while existing_lanes.len() < placed_count {
                if self.apply(Command::AddTrack { bottom: false }).is_none() {
                    break;
                }
                existing_lanes = doc_view::lanes(self.doc());
            }
            for (idx, item_id) in placed_ids.iter().enumerate() {
                if let Some(&lane) = existing_lanes.get(idx) {
                    moves.push(ClipMove {
                        item: *item_id,
                        start: earliest,
                        lane: Some(lane),
                    });
                }
            }
        }

        let mut commands: Vec<Command> = Vec::new();
        if !moves.is_empty() {
            commands.push(Command::MoveClips { moves });
        }

        let doc = self.doc();
        for (idx, &item_id) in placed_ids.iter().enumerate() {
            let Some(item) = doc_view::item(doc, item_id) else {
                continue;
            };
            let source = doc_view::media_of(doc, item)
                .and_then(|m| m.size)
                .map(|s| (s.width.get() as f64, s.height.get() as f64))
                .unwrap_or(frame);
            let placement = compute_tile_placement(
                tiles[idx],
                source,
                frame,
                self.collage.fit_mode,
                self.collage.roundness_pct,
            );
            let masks = with_collage_mask(&item.masks, placement.mask_box);
            commands.push(Command::SetClipTransform {
                item: item_id,
                offset_x: Some(placement.offset_x),
                offset_y: Some(placement.offset_y),
                rotation: Some(0.0),
                scale: Some(placement.scale),
                stretch_x: Some(1.0),
                stretch_y: Some(1.0),
            });
            commands.push(Command::UpdateClip {
                item: item_id,
                patch: ItemPatch {
                    crop: Some(placement.crop),
                    masks: Some(masks),
                    ..Default::default()
                },
            });
        }

        let preset_name = self.collage.preset.label();
        self.close_collage();
        if !commands.is_empty() && self.apply(Command::Batch { commands }).is_some() {
            self.notify(
                &format!("Applied {preset_name} collage to {placed_count} clip(s)"),
                false,
            );
        }
    }

    /// Reset transform, crop, and collage mask on targeted clips.
    pub fn reset_collage(&mut self) {
        let targets = self.collage.targets.clone();
        if targets.is_empty() {
            self.close_collage();
            return;
        }
        let doc = self.doc();
        let mut commands = Vec::new();
        for item_id in &targets {
            let Some(item) = doc_view::item(doc, *item_id) else {
                continue;
            };
            let masks = with_collage_mask(&item.masks, None);
            commands.push(Command::SetClipTransform {
                item: *item_id,
                offset_x: Some(0.0),
                offset_y: Some(0.0),
                rotation: Some(0.0),
                scale: Some(1.0),
                stretch_x: Some(1.0),
                stretch_y: Some(1.0),
            });
            commands.push(Command::UpdateClip {
                item: *item_id,
                patch: ItemPatch {
                    crop: Some(None),
                    masks: Some(masks),
                    ..Default::default()
                },
            });
        }
        self.close_collage();
        if !commands.is_empty() && self.apply(Command::Batch { commands }).is_some() {
            self.notify("Reset collage layout", false);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn grid_2x2_fills_frame_without_overlap() {
        let tiles = layout_tiles(CollagePreset::Grid2x2, 2, 2, 0.0, 0.0, 16.0 / 9.0);
        assert_eq!(tiles.len(), 4);
        assert!((tiles[0].x - 0.0).abs() < 1e-6);
        assert!((tiles[0].y - 0.0).abs() < 1e-6);
        assert!((tiles[0].w - 0.5).abs() < 1e-6);
        assert!((tiles[0].h - 0.5).abs() < 1e-6);
        assert!((tiles[3].x - 0.5).abs() < 1e-6);
        assert!((tiles[3].y - 0.5).abs() < 1e-6);
    }

    #[test]
    fn featured_left_has_three_non_overlapping_slots() {
        let tiles = layout_tiles(CollagePreset::FeaturedLeft, 2, 2, 2.0, 2.0, 16.0 / 9.0);
        assert_eq!(tiles.len(), 3);
        assert!(tiles[0].h > tiles[1].h);
        assert!(tiles[1].x > tiles[0].x + tiles[0].w);
        assert!(tiles[2].y > tiles[1].y + tiles[1].h);
    }

    #[test]
    fn fill_mode_crops_wider_source_to_match_vertical_tile() {
        // 16:9 clip placed into left half of a 16:9 canvas (tile aspect 8:9).
        let tiles = layout_tiles(CollagePreset::SideBySide, 1, 2, 0.0, 0.0, 16.0 / 9.0);
        let p = compute_tile_placement(
            tiles[0],
            (1920.0, 1080.0),
            (1920.0, 1080.0),
            CollageFit::Fill,
            20.0,
        );
        let crop = p.crop.expect("wide source must be cropped in fill mode");
        assert!((crop.left - 0.25).abs() < 1e-4, "left={}", crop.left);
        assert!((crop.right - 0.25).abs() < 1e-4, "right={}", crop.right);
        assert_eq!(crop.top, 0.0);
        assert_eq!(crop.bottom, 0.0);
        assert!((p.offset_x - (-0.25)).abs() < 1e-4);
        assert!((p.offset_y - 0.0).abs() < 1e-4);
        assert!((p.scale - 1.0).abs() < 1e-4, "scale={}", p.scale);
        assert!(p.mask_box.is_some());
    }

    #[test]
    fn fit_mode_keeps_whole_source_with_no_crop() {
        let tiles = layout_tiles(CollagePreset::SideBySide, 1, 2, 0.0, 0.0, 16.0 / 9.0);
        let p = compute_tile_placement(
            tiles[0],
            (1920.0, 1080.0),
            (1920.0, 1080.0),
            CollageFit::Fit,
            0.0,
        );
        assert!(p.crop.is_none());
        assert!((p.scale - 0.5).abs() < 1e-4);
        assert!(p.mask_box.is_none());
    }
}

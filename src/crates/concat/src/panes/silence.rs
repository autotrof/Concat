// SPDX-License-Identifier: AGPL-3.0-or-later
// SPDX-FileCopyrightText: 2026 Concat contributors

//! Remove Silence: detect quiet stretches from a clip's audio waveform peaks
//! and ripple-cut them out in a single undoable [`Command::CutOut`] edit.

use std::collections::HashSet;

use concat_doc::commands::{Command, MIN_LEN};
use concat_doc::model::{Content, Item, ItemId};
use concat_doc::time::Tick;
use concat_media::Peaks;

use crate::doc_view;
use crate::studio::{Studio, art_key};
use crate::ui::SilenceData;

/// Defaults tuned for typical dialogue / talking-head recordings.
pub const DEFAULT_THRESHOLD_DB: f32 = -40.0;
pub const DEFAULT_MIN_SILENCE_MS: f32 = 400.0;
pub const DEFAULT_PADDING_MS: f32 = 80.0;

/// Analysis window size in seconds. Grouping peak buckets into 20 ms windows
/// avoids splitting speech on brief zero-crossings or tiny consonants.
const WINDOW_SECS: f32 = 0.02;

/// One silent timeline span found in a clip, in seconds.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SilenceSpan {
    pub start: f64,
    pub end: f64,
}

/// State of the Remove Silence dialog.
#[derive(Clone, Debug)]
pub struct SilencePane {
    pub open: bool,
    pub targets: Vec<ItemId>,
    pub threshold_db: f32,
    pub min_silence_ms: f32,
    pub padding_ms: f32,
}

impl Default for SilencePane {
    fn default() -> Self {
        Self {
            open: false,
            targets: Vec::new(),
            threshold_db: DEFAULT_THRESHOLD_DB,
            min_silence_ms: DEFAULT_MIN_SILENCE_MS,
            padding_ms: DEFAULT_PADDING_MS,
        }
    }
}

/// Summary of the current detection settings across the target clips.
#[derive(Clone, Debug, Default)]
pub struct SilenceSummary {
    pub spans: Vec<(Tick, Tick)>,
    pub removed_secs: f64,
    pub total_secs: f64,
    pub missing_peaks: bool,
    /// Visual timeline bar preview encoded as SVG-like segments:
    /// kept segments in `[0, 1]` are drawn in the dialog.
    pub preview_bars: Vec<(f32, f32, bool)>,
}

/// Convert a normalized peak amplitude in `[0, 1]` to dBFS.
pub fn peak_to_db(peak: f32) -> f32 {
    if peak <= 1e-6 {
        -120.0
    } else {
        20.0 * peak.log10()
    }
}

/// Detect silent spans inside a single clip's timeline range `[clip_start, clip_start + clip_len)`.
///
/// Works directly on the cached waveform [`Peaks`], supporting constant speed
/// scaling. Returned spans are in timeline seconds, strictly ordered, and
/// shrunk by `padding_ms` around speech edges (while trimming cleanly to the
/// clip's head/tail when silence touches an outer edge).
pub fn detect_silence(
    peaks: &Peaks,
    clip_start: f64,
    clip_len: f64,
    source_start: f64,
    speed: f64,
    threshold_db: f32,
    min_silence_ms: f32,
    padding_ms: f32,
) -> Vec<SilenceSpan> {
    if peaks.is_empty()
        || peaks.buckets_per_second <= 0.0
        || clip_len <= 0.0
        || !speed.is_finite()
        || speed <= 0.0
    {
        return Vec::new();
    }

    let min_secs = (min_silence_ms.max(0.0) / 1000.0) as f64;
    let pad_secs = (padding_ms.max(0.0) / 1000.0) as f64;
    let min_keep = doc_view::len_secs(MIN_LEN).max(0.04);
    let clip_end = clip_start + clip_len;
    let step = WINDOW_SECS as f64;
    let count = (clip_len / step).ceil().max(1.0) as usize;

    let mut raw: Vec<SilenceSpan> = Vec::new();
    let mut run_start: Option<f64> = None;

    for i in 0..count {
        let t0 = clip_start + (i as f64) * step;
        let t1 = (t0 + step).min(clip_end);
        let s0 = (source_start + (t0 - clip_start) * speed) as f32;
        let s1 = (source_start + (t1 - clip_start) * speed) as f32;
        let (low, high) = peaks.extremes(s0, s1);
        let amp = low.abs().max(high.abs());
        let silent = peak_to_db(amp) < threshold_db;

        match (silent, run_start) {
            (true, None) => run_start = Some(t0),
            (false, Some(start)) => {
                raw.push(SilenceSpan { start, end: t0 });
                run_start = None;
            }
            _ => {}
        }
    }
    if let Some(start) = run_start {
        raw.push(SilenceSpan {
            start,
            end: clip_end,
        });
    }

    let mut out = Vec::new();
    for span in raw {
        if span.end - span.start < min_secs {
            continue;
        }
        let at_head = span.start <= clip_start + 0.002;
        let at_tail = span.end >= clip_end - 0.002;
        let start = if at_head {
            span.start
        } else {
            span.start + pad_secs
        };
        let end = if at_tail {
            span.end
        } else {
            span.end - pad_secs
        };
        if end - start >= min_keep {
            out.push(SilenceSpan { start, end });
        }
    }
    out
}

/// Merge overlapping or touching spans in seconds.
fn merge_spans(mut spans: Vec<SilenceSpan>) -> Vec<SilenceSpan> {
    spans.retain(|s| s.end > s.start);
    spans.sort_by(|a, b| a.start.total_cmp(&b.start));
    let mut out: Vec<SilenceSpan> = Vec::with_capacity(spans.len());
    for span in spans {
        match out.last_mut() {
            Some(last) if span.start <= last.end + 0.001 => {
                last.end = last.end.max(span.end);
            }
            _ => out.push(span),
        }
    }
    out
}

fn clip_peak_key(clip: &Item) -> Option<String> {
    match &clip.content {
        Content::Media(cut) => Some(art_key(&cut.media.to_string(), cut.stream)),
        _ => None,
    }
}

impl SilencePane {
    /// Analyze all currently targeted clips against the cached waveform peaks.
    pub fn analyze(&self, studio: &Studio) -> SilenceSummary {
        let doc = studio.doc();
        let mut all_spans: Vec<SilenceSpan> = Vec::new();
        let mut min_start = f64::INFINITY;
        let mut max_end = f64::NEG_INFINITY;
        let mut missing_peaks = false;

        for id in &self.targets {
            let Some(item) = doc_view::item(doc, *id) else {
                continue;
            };
            let start = doc_view::start_s(item);
            let len = doc_view::len_s(item);
            let end = start + len;
            min_start = min_start.min(start);
            max_end = max_end.max(end);

            let Some(key) = clip_peak_key(item) else {
                continue;
            };
            let Some(peaks) = studio.peaks.get(&key) else {
                missing_peaks = true;
                continue;
            };
            let source_start = doc_view::in_point_s(item);
            let speed = doc_view::speed(item);
            let detected = detect_silence(
                peaks.finest(),
                start,
                len,
                source_start,
                speed,
                self.threshold_db,
                self.min_silence_ms,
                self.padding_ms,
            );
            all_spans.extend(detected);
        }

        if !min_start.is_finite() || !max_end.is_finite() || max_end <= min_start {
            return SilenceSummary {
                missing_peaks,
                ..Default::default()
            };
        }

        let merged = merge_spans(all_spans);
        let removed_secs: f64 = merged.iter().map(|s| s.end - s.start).sum();
        let total_secs = (max_end - min_start).max(0.0);
        let spans: Vec<(Tick, Tick)> = merged
            .iter()
            .filter_map(|s| {
                let from = doc_view::tick(s.start);
                let to = doc_view::tick(s.end);
                (to > from).then_some((from, to))
            })
            .collect();

        // Build compact normalized bar segments for the visual preview strip.
        let mut preview_bars = Vec::new();
        let span_total = total_secs.max(1e-6);
        let mut cursor = min_start;
        for s in &merged {
            if s.start > cursor {
                preview_bars.push((
                    ((cursor - min_start) / span_total) as f32,
                    ((s.start - cursor) / span_total) as f32,
                    false,
                ));
            }
            preview_bars.push((
                ((s.start - min_start) / span_total) as f32,
                ((s.end - s.start) / span_total) as f32,
                true,
            ));
            cursor = s.end;
        }
        if cursor < max_end {
            preview_bars.push((
                ((cursor - min_start) / span_total) as f32,
                ((max_end - cursor) / span_total) as f32,
                false,
            ));
        }

        SilenceSummary {
            spans,
            removed_secs,
            total_secs,
            missing_peaks,
            preview_bars,
        }
    }

    /// Build the Slint view model for the Remove Silence dialog.
    pub fn data(&self, studio: &Studio) -> SilenceData {
        if !self.open {
            return SilenceData::default();
        }
        let summary = self.analyze(studio);
        let count = summary.spans.len() as i32;
        let status = if summary.missing_peaks && count == 0 {
            "Waiting for audio waveform to finish loading…".to_owned()
        } else if count == 0 {
            "No silent segments found with these settings.".to_owned()
        } else {
            let word = if count == 1 { "segment" } else { "segments" };
            format!(
                "Found {count} silent {word} · removing {:.2}s of {:.2}s",
                summary.removed_secs, summary.total_secs
            )
        };
        let target_label = if self.targets.len() == 1 {
            "1 clip selected".to_owned()
        } else {
            format!("{} clips selected", self.targets.len())
        };
        SilenceData {
            open: true,
            threshold_db: self.threshold_db,
            min_silence_ms: self.min_silence_ms,
            padding_ms: self.padding_ms,
            found_count: count,
            removed_secs: summary.removed_secs as f32,
            total_secs: summary.total_secs as f32,
            missing_peaks: summary.missing_peaks,
            status: status.into(),
            target_label: target_label.into(),
            preview_path: silence_preview_path(&summary.preview_bars).into(),
        }
    }
}

/// Build an SVG path (normalized 0..1000 x 0..100) highlighting removed silence
/// intervals inside the preview strip.
fn silence_preview_path(bars: &[(f32, f32, bool)]) -> String {
    let mut path = String::new();
    for &(x, w, silent) in bars {
        if !silent || w <= 0.0 {
            continue;
        }
        let x0 = (x.clamp(0.0, 1.0) * 1000.0).round();
        let x1 = ((x + w).clamp(0.0, 1.0) * 1000.0).max(x0 + 1.0).round();
        path.push_str(&format!("M {x0} 0 L {x1} 0 L {x1} 100 L {x0} 100 Z "));
    }
    path
}

impl Studio {
    /// Open Remove Silence for `id` (or the whole selection if `id` is part of it).
    pub fn open_silence(&mut self, id: Option<&str>) {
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
        let targets: Vec<ItemId> = candidates
            .iter()
            .filter_map(|s| doc_view::parse::<ItemId>(s))
            .filter(|item_id| seen.insert(*item_id))
            .filter(|item_id| {
                doc_view::item(doc, *item_id).is_some_and(|item| {
                    self.kind(item).is_audible()
                        && self.clip_has_sound(item)
                        && !self.lane_locked(item.lane)
                })
            })
            .collect();

        if targets.is_empty() {
            self.warn("Select at least one unlocked clip with audio to remove silence.");
            return;
        }
        self.silence.targets = targets;
        self.silence.open = true;
    }

    /// Close Remove Silence without changing the timeline.
    pub fn close_silence(&mut self) {
        self.silence.open = false;
        self.silence.targets.clear();
    }

    /// Apply Remove Silence using a single undoable [`Command::CutOut`].
    pub fn apply_silence(&mut self) {
        if !self.silence.open {
            return;
        }
        let summary = self.silence.analyze(self);
        if summary.spans.is_empty() {
            self.close_silence();
            return;
        }
        let items = self.silence.targets.clone();
        let count = summary.spans.len();
        let removed = summary.removed_secs;
        self.close_silence();
        if self
            .apply(Command::CutOut {
                items,
                spans: summary.spans,
            })
            .is_some()
        {
            let word = if count == 1 { "segment" } else { "segments" };
            self.notify(
                &format!("Removed {count} silent {word} ({removed:.2}s)"),
                false,
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn synth_peaks(levels: &[(f32, f32)], bps: u32) -> Peaks {
        let mut min = Vec::new();
        let mut max = Vec::new();
        for &(secs, amp) in levels {
            let n = (secs * bps as f32).round() as usize;
            for _ in 0..n {
                min.push(-amp);
                max.push(amp);
            }
        }
        Peaks {
            min,
            max,
            buckets_per_second: bps as f32,
        }
    }

    #[test]
    fn detects_middle_silence_with_padding() {
        // 1s loud, 1s silent, 1s loud
        let peaks = synth_peaks(&[(1.0, 0.5), (1.0, 0.001), (1.0, 0.5)], 100);
        let spans = detect_silence(&peaks, 0.0, 3.0, 0.0, 1.0, -40.0, 400.0, 100.0);
        assert_eq!(spans.len(), 1);
        assert!((spans[0].start - 1.1).abs() < 0.05, "got {:?}", spans[0]);
        assert!((spans[0].end - 1.9).abs() < 0.05, "got {:?}", spans[0]);
    }

    #[test]
    fn ignores_silence_shorter_than_minimum() {
        let peaks = synth_peaks(&[(1.0, 0.5), (0.2, 0.0), (1.0, 0.5)], 100);
        let spans = detect_silence(&peaks, 0.0, 2.2, 0.0, 1.0, -40.0, 400.0, 50.0);
        assert!(spans.is_empty(), "expected no spans, got {spans:?}");
    }

    #[test]
    fn trims_outer_edges_without_padding_outside() {
        let peaks = synth_peaks(&[(1.0, 0.0), (1.0, 0.6), (1.0, 0.0)], 100);
        let spans = detect_silence(&peaks, 10.0, 3.0, 0.0, 1.0, -40.0, 300.0, 100.0);
        assert_eq!(spans.len(), 2);
        assert!((spans[0].start - 10.0).abs() < 0.03);
        assert!((spans[0].end - 10.9).abs() < 0.05);
        assert!((spans[1].start - 12.1).abs() < 0.05);
        assert!((spans[1].end - 13.0).abs() < 0.03);
    }

    #[test]
    fn handles_speed_scaling_and_source_offset() {
        // Source: 2s loud, 2s silent, 2s loud; clip uses offset=1s at 2x speed (len=2s)
        let peaks = synth_peaks(&[(2.0, 0.5), (2.0, 0.0), (2.0, 0.5)], 100);
        let spans = detect_silence(&peaks, 0.0, 2.0, 1.0, 2.0, -40.0, 300.0, 50.0);
        assert_eq!(spans.len(), 1);
        assert!((spans[0].start - 0.55).abs() < 0.05, "got {:?}", spans[0]);
        assert!((spans[0].end - 1.45).abs() < 0.05, "got {:?}", spans[0]);
    }
}

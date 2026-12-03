//! Short-lived position updates between detector frames.

use crate::types::{Point, Rect};

const PATCH_SIDE: i32 = 9;
const PATCH_SAMPLES: usize = (PATCH_SIDE * PATCH_SIDE) as usize;

#[derive(Clone, Copy)]
pub struct PatchTemplate {
    pub center: Point,
    spacing: i32,
    patch: [i32; PATCH_SAMPLES],
    energy: i32,
}

impl PatchTemplate {
    pub fn new(rgb: &[u8], side: usize, rect: Rect) -> Option<Self> {
        let center = rect.center();
        let spacing = (rect.w.min(rect.h) / PATCH_SIDE as f32).round().clamp(1.0, 4.0) as i32;
        let x = center.x.round() as i32;
        let y = center.y.round() as i32;
        let edge = spacing * (PATCH_SIDE / 2);
        if x < edge || y < edge || x + edge >= side as i32 || y + edge >= side as i32 {
            return None;
        }
        let mut patch = [0; PATCH_SAMPLES];
        let mut sum = 0;
        let mut squares = 0;
        for (index, value) in patch.iter_mut().enumerate() {
            let dx = (index as i32 % PATCH_SIDE - PATCH_SIDE / 2) * spacing;
            let dy = (index as i32 / PATCH_SIDE - PATCH_SIDE / 2) * spacing;
            *value = luma(rgb, side, x + dx, y + dy);
            sum += *value;
            squares += *value * *value;
        }
        let energy = squares - sum * sum / PATCH_SAMPLES as i32;
        (energy >= 4_000).then_some(Self { center, spacing, patch, energy })
    }

    /// Search near the motion prediction. Ambiguous and low-contrast matches
    /// cannot extend the life of a detector observation.
    pub fn match_near(&self, rgb: &[u8], side: usize, near: Point, radius: i32) -> Option<Point> {
        let edge = self.spacing * (PATCH_SIDE / 2);
        let x = near.x.round() as i32;
        let y = near.y.round() as i32;
        let x_range = (x - radius).max(edge)..=(x + radius).min(side as i32 - edge - 1);
        let y_range = (y - radius).max(edge)..=(y + radius).min(side as i32 - edge - 1);
        let mut coarse = Vec::with_capacity((radius + 1).pow(2) as usize);
        let mut best = (i32::MAX, 0, 0);
        for cy in y_range.clone().step_by(2) {
            for cx in x_range.clone().step_by(2) {
                let candidate = (self.cost(rgb, side, cx, cy), cx, cy);
                best = best.min(candidate);
                coarse.push(candidate);
            }
        }
        if best.0 == i32::MAX {
            return None;
        }
        let (_, bx, by) = best;
        for cy in (by - 1)..=(by + 1) {
            for cx in (bx - 1)..=(bx + 1) {
                if x_range.contains(&cx) && y_range.contains(&cy) {
                    best = best.min((self.cost(rgb, side, cx, cy), cx, cy));
                }
            }
        }
        let (score, bx, by) = best;
        let second = coarse.into_iter().filter_map(|(cost, x, y)| {
            ((x - bx).abs().max((y - by).abs()) > 4).then_some(cost)
        }).min().unwrap_or(i32::MAX);
        if score >= self.energy / 4 || second.saturating_sub(score) <= self.energy / 16 {
            return None;
        }
        let mut center = Point::new(bx as f32, by as f32);
        // An exact match already gives the displacement. For a textured match
        // between pixels, fit the cost minimum using its two neighbors per axis.
        if score != 0 {
            if x_range.contains(&(bx - 1)) && x_range.contains(&(bx + 1)) {
                center.x += subpixel_offset(
                    self.cost(rgb, side, bx - 1, by), score, self.cost(rgb, side, bx + 1, by),
                );
            }
            if y_range.contains(&(by - 1)) && y_range.contains(&(by + 1)) {
                center.y += subpixel_offset(
                    self.cost(rgb, side, bx, by - 1), score, self.cost(rgb, side, bx, by + 1),
                );
            }
        }
        Some(center)
    }

    fn cost(&self, rgb: &[u8], side: usize, x: i32, y: i32) -> i32 {
        let mut sum = 0;
        let mut squares = 0;
        for (index, &reference) in self.patch.iter().enumerate() {
            let dx = (index as i32 % PATCH_SIDE - PATCH_SIDE / 2) * self.spacing;
            let dy = (index as i32 / PATCH_SIDE - PATCH_SIDE / 2) * self.spacing;
            let difference = luma(rgb, side, x + dx, y + dy) - reference;
            sum += difference;
            squares += difference * difference;
        }
        squares - sum * sum / PATCH_SAMPLES as i32
    }
}

fn subpixel_offset(before: i32, center: i32, after: i32) -> f32 {
    if before < center || after < center {
        return 0.0;
    }
    let curvature = before + after - 2 * center;
    if curvature == 0 {
        return 0.0;
    }
    (before - after) as f32 / (2 * curvature) as f32
}

#[derive(Clone, Copy, Default)]
pub struct CameraReference {
    patches: [Option<PatchTemplate>; 3],
}

impl CameraReference {
    pub fn new(rgb: &[u8], side: usize, target: Point) -> Self {
        let side_f = side as f32;
        let target_excl = (side_f * 0.11).clamp(32.0, 80.0);
        let patch_sep = (side_f * 0.125).clamp(36.0, 90.0);
        let rect_side = (side_f * 0.05).clamp(18.0, 36.0);
        let half_rect = rect_side * 0.5;
        let mut candidates = [
            (0.15, 0.18), (0.33, 0.18), (0.58, 0.18), (0.82, 0.18),
            (0.15, 0.32), (0.33, 0.32), (0.58, 0.32), (0.82, 0.32),
            (0.15, 0.47), (0.33, 0.47), (0.58, 0.47), (0.82, 0.47),
        ].map(|(x, y)| {
            let center = Point::new(side_f * x, side_f * y);
            if center.dist(target) < target_excl {
                return None;
            }
            PatchTemplate::new(
                rgb,
                side,
                Rect { x: center.x - half_rect, y: center.y - half_rect, w: rect_side, h: rect_side },
            )
        });
        candidates.sort_unstable_by_key(|patch| std::cmp::Reverse(patch.map_or(0, |p| p.energy)));
        let mut patches: [Option<PatchTemplate>; 3] = [None; 3];
        let mut len = 0;
        for patch in candidates.into_iter().flatten() {
            if patches.iter().flatten().all(|p| p.center.dist(patch.center) >= patch_sep) {
                patches[len] = Some(patch);
                len += 1;
                if len == patches.len() {
                    break;
                }
            }
        }
        Self { patches }
    }

    pub fn displacement(&self, rgb: &[u8], side: usize, predicted: Point, radius: i32) -> Option<Point> {
        let deltas = self.patches.map(|patch| {
            let patch = patch?;
            let origin = patch.center;
            let near = Point::new(origin.x + predicted.x, origin.y + predicted.y);
            let actual = patch.match_near(rgb, side, near, radius)?;
            Some(Point::new(actual.x - origin.x.round(), actual.y - origin.y.round()))
        });
        let mut closest = None;
        let mut disagreement = 3.0;
        for (i, &a) in deltas.iter().enumerate() {
            let Some(a) = a else { continue; };
            for &b in deltas[i + 1..].iter().flatten() {
                let distance = a.dist(b);
                if distance < disagreement {
                    disagreement = distance;
                    closest = Some(Point::new((a.x + b.x) * 0.5, (a.y + b.y) * 0.5));
                }
            }
        }
        closest
    }
}

fn luma(rgb: &[u8], side: usize, x: i32, y: i32) -> i32 {
    let index = (y as usize * side + x as usize) * 3;
    (77 * i32::from(rgb[index]) + 150 * i32::from(rgb[index + 1]) + 29 * i32::from(rgb[index + 2])) >> 8
}

//! Short-lived position updates between detector frames.

use crate::types::{Point, Rect};

const PATCH_SIDE: i32 = 9;
const PATCH_SAMPLES: usize = (PATCH_SIDE * PATCH_SIDE) as usize;

#[derive(Clone, Copy)]
pub struct HeadTemplate {
    pub center: Point,
    spacing: i32,
    patch: [i32; PATCH_SAMPLES],
    energy: i32,
}

impl HeadTemplate {
    pub fn new(rgb: &[u8], side: usize, head: Rect) -> Option<Self> {
        let center = head.center();
        let spacing = (head.w.min(head.h) / PATCH_SIDE as f32).round().clamp(1.0, 4.0) as i32;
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
        (score < self.energy / 4 && second.saturating_sub(score) > self.energy / 16)
            .then_some(Point::new(bx as f32, by as f32))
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

fn luma(rgb: &[u8], side: usize, x: i32, y: i32) -> i32 {
    let index = (y as usize * side + x as usize) * 3;
    (77 * i32::from(rgb[index]) + 150 * i32::from(rgb[index + 1]) + 29 * i32::from(rgb[index + 2])) >> 8
}

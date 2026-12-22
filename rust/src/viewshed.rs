//! 2.5D viewsheds on a regular grid: footprint rasterization and per-observer visible cells.
//!
//! Cell `(i, j)` of a [`CellGrid`] has its centre at `(x0 + (i + 0.5) * cell, y0 + (j + 0.5) * cell)`.
//! Targets are given as one absolute height per cell (NaN = not a target); an observer sees a cell
//! within its radius when the line of sight from its eye to the target is clear in the 2.5D [`Scene`].

use std::collections::HashMap;

use rayon::prelude::*;

use crate::insolation::Scene;
use crate::visibility::Seg;

#[derive(Clone, Copy, Debug)]
pub struct CellGrid {
    pub x0: f64,
    pub y0: f64,
    pub cell: f64,
    pub nx: usize,
    pub ny: usize,
}

impl CellGrid {
    #[inline]
    fn centre(&self, i: usize, j: usize) -> [f64; 2] {
        [
            self.x0 + (i as f64 + 0.5) * self.cell,
            self.y0 + (j as f64 + 0.5) * self.cell,
        ]
    }

    /// Range of cell indices whose centres lie in `[lo, hi]` along one axis (`origin`, `n` cells).
    fn span(&self, origin: f64, n: usize, lo: f64, hi: f64) -> Option<(usize, usize)> {
        let first = ((lo - origin) / self.cell - 0.5).ceil().max(0.0);
        let last = ((hi - origin) / self.cell - 0.5)
            .floor()
            .min(n as f64 - 1.0);
        (first <= last).then_some((first as usize, last as usize))
    }
}

/// Index of the polygon covering every cell centre (-1 for none); where polygons overlap the one with the
/// highest `priority` wins. `segments` are the ring edges of all polygons, `owner[k]` the polygon of edge
/// `k`; each polygon is filled with the even-odd rule, so holes stay empty.
pub fn rasterize(segs: &[Seg], owner: &[usize], priority: &[f64], grid: &CellGrid) -> Vec<i64> {
    let mut out = vec![-1i64; grid.nx * grid.ny];
    let mut by_owner: Vec<Vec<usize>> = vec![Vec::new(); priority.len()];
    for (k, &o) in owner.iter().enumerate() {
        if o < by_owner.len() {
            by_owner[o].push(k);
        }
    }
    let mut xs: Vec<f64> = Vec::new();
    for (poly, edges) in by_owner.iter().enumerate() {
        if edges.is_empty() {
            continue;
        }
        let (mut ymin, mut ymax) = (f64::INFINITY, f64::NEG_INFINITY);
        for &k in edges {
            ymin = ymin.min(segs[k].a[1].min(segs[k].b[1]));
            ymax = ymax.max(segs[k].a[1].max(segs[k].b[1]));
        }
        let Some((j0, j1)) = grid.span(grid.y0, grid.ny, ymin, ymax) else {
            continue;
        };
        for j in j0..=j1 {
            let yc = grid.y0 + (j as f64 + 0.5) * grid.cell;
            xs.clear();
            for &k in edges {
                let (a, b) = (segs[k].a, segs[k].b);
                if (a[1] <= yc) != (b[1] <= yc) {
                    xs.push(a[0] + (yc - a[1]) * (b[0] - a[0]) / (b[1] - a[1]));
                }
            }
            xs.sort_by(|p, q| p.partial_cmp(q).unwrap_or(std::cmp::Ordering::Equal));
            for pair in xs.chunks_exact(2) {
                if let Some((i0, i1)) = grid.span(grid.x0, grid.nx, pair[0], pair[1]) {
                    for i in i0..=i1 {
                        let c = j * grid.nx + i;
                        let cur = out[c];
                        if cur < 0 || priority[poly] > priority[cur as usize] {
                            out[c] = poly as i64;
                        }
                    }
                }
            }
        }
    }
    out
}

/// Flat indices of the cells visible from `eye` within horizontal radius `r`.
pub fn visible_cells(
    scene: &Scene,
    eye: [f64; 3],
    r: f64,
    grid: &CellGrid,
    target_z: &[f64],
) -> Vec<u32> {
    cells_within(scene, eye, &[r], grid, target_z).0
}

/// Flat indices of the cells visible from `eye` within the widest of the descending `radii` and, for more
/// than one radius, how many of the radii reach each cell. Every cell takes one line of sight.
fn cells_within(
    scene: &Scene,
    eye: [f64; 3],
    radii: &[f64],
    grid: &CellGrid,
    target_z: &[f64],
) -> (Vec<u32>, Vec<u32>) {
    let (mut cells, mut reached) = (Vec::new(), Vec::new());
    // The discs are nested: once one misses the grid or a row, so do all the smaller ones.
    let rows: Vec<(usize, usize)> = radii
        .iter()
        .map_while(|&r| grid.span(grid.y0, grid.ny, eye[1] - r, eye[1] + r))
        .collect();
    let Some(&(j0, j1)) = rows.first() else {
        return (cells, reached);
    };
    let mut spans: Vec<(usize, usize)> = Vec::with_capacity(radii.len());
    for j in j0..=j1 {
        let dy = grid.y0 + (j as f64 + 0.5) * grid.cell - eye[1];
        spans.clear();
        for (&r, &(first, last)) in radii.iter().zip(&rows) {
            if j < first || j > last {
                break;
            }
            let half = (r * r - dy * dy).max(0.0).sqrt();
            match grid.span(grid.x0, grid.nx, eye[0] - half, eye[0] + half) {
                Some(span) => spans.push(span),
                None => break,
            }
        }
        let Some(&(i0, i1)) = spans.first() else {
            continue;
        };
        for i in i0..=i1 {
            let c = j * grid.nx + i;
            let z = target_z[c];
            if !z.is_finite() {
                continue;
            }
            let p = grid.centre(i, j);
            if scene.line_clear(eye, [p[0], p[1], z]) {
                cells.push(c as u32);
                if radii.len() > 1 {
                    reached.push(spans.partition_point(|&(a, b)| a <= i && i <= b) as u32);
                }
            }
        }
    }
    (cells, reached)
}

/// Visible cells of every observer, in parallel.
pub fn visible_cells_many(
    scene: &Scene,
    eyes: &[[f64; 3]],
    radii: &[f64],
    grid: &CellGrid,
    target_z: &[f64],
) -> Vec<Vec<u32>> {
    eyes.par_iter()
        .zip(radii.par_iter())
        .map(|(e, &r)| visible_cells(scene, *e, r, grid, target_z))
        .collect()
}

/// Observers that share an eye, widest view first: they cast the same rays, so each cell is tested once.
struct Bundle {
    eye: [f64; 3],
    radii: Vec<f64>,
    /// Sum of the weights of the first `k + 1` observers.
    weights: Vec<f64>,
}

fn bundles(eyes: &[[f64; 3]], radii: &[f64], weights: Option<&[f64]>) -> Vec<Bundle> {
    let mut slot: HashMap<[u64; 3], usize> = HashMap::with_capacity(eyes.len());
    let mut members: Vec<Vec<usize>> = Vec::new();
    for (k, eye) in eyes.iter().enumerate() {
        let next = members.len();
        let at = *slot.entry(eye.map(f64::to_bits)).or_insert(next);
        if at == next {
            members.push(Vec::new());
        }
        members[at].push(k);
    }
    members
        .into_iter()
        .map(|mut ids| {
            ids.sort_by(|&a, &b| radii[b].total_cmp(&radii[a]));
            let mut total = 0.0;
            Bundle {
                eye: eyes[ids[0]],
                radii: ids.iter().map(|&k| radii[k]).collect(),
                weights: ids
                    .iter()
                    .map(|&k| {
                        total += weights.map_or(0.0, |w| w[k]);
                        total
                    })
                    .collect(),
            }
        })
        .collect()
}

/// Per cell: the number of observers that see it and the sum of their weights.
pub fn count_grid(
    scene: &Scene,
    eyes: &[[f64; 3]],
    radii: &[f64],
    weights: Option<&[f64]>,
    grid: &CellGrid,
    target_z: &[f64],
) -> (Vec<u32>, Option<Vec<f64>>) {
    let mut counts = vec![0u32; grid.nx * grid.ny];
    let mut sums = weights.map(|_| vec![0.0f64; grid.nx * grid.ny]);
    const CHUNK: usize = 512; // bounds the memory of the collected index lists
    for chunk in bundles(eyes, radii, weights).chunks(CHUNK) {
        let seen: Vec<(Vec<u32>, Vec<u32>)> = chunk
            .par_iter()
            .map(|b| cells_within(scene, b.eye, &b.radii, grid, target_z))
            .collect();
        for (bundle, (cells, reached)) in chunk.iter().zip(&seen) {
            if reached.is_empty() {
                for &c in cells {
                    counts[c as usize] += 1;
                    if let Some(s) = sums.as_mut() {
                        s[c as usize] += bundle.weights[0];
                    }
                }
                continue;
            }
            for (&c, &n) in cells.iter().zip(reached) {
                counts[c as usize] += n;
                if let Some(s) = sums.as_mut() {
                    s[c as usize] += bundle.weights[n as usize - 1];
                }
            }
        }
    }
    (counts, sums)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ring(c: &[[f64; 2]]) -> Vec<Seg> {
        (0..c.len())
            .map(|k| Seg {
                a: c[k],
                b: c[(k + 1) % c.len()],
            })
            .collect()
    }

    #[test]
    fn rasterize_fills_polygons_and_keeps_holes() {
        let grid = CellGrid {
            x0: 0.0,
            y0: 0.0,
            cell: 1.0,
            nx: 10,
            ny: 10,
        };
        // a 2..8 square with a 4..6 courtyard, and a taller 7..9 square overlapping it
        let mut segs = ring(&[[2.0, 2.0], [8.0, 2.0], [8.0, 8.0], [2.0, 8.0]]);
        segs.extend(ring(&[[4.0, 4.0], [4.0, 6.0], [6.0, 6.0], [6.0, 4.0]]));
        segs.extend(ring(&[[7.0, 7.0], [9.0, 7.0], [9.0, 9.0], [7.0, 9.0]]));
        let owner = [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1];
        let out = rasterize(&segs, &owner, &[10.0, 20.0], &grid);
        let at = |i: usize, j: usize| out[j * 10 + i];
        assert_eq!(at(2, 2), 0);
        assert_eq!(at(4, 4), -1); // courtyard
        assert_eq!(at(7, 7), 1); // overlap goes to the taller one
        assert_eq!(at(8, 8), 1);
        assert_eq!(at(0, 0), -1);
        assert_eq!(out.iter().filter(|&&v| v == 0).count(), 36 - 4 - 1);
    }

    #[test]
    fn visible_cells_stop_behind_a_wall() {
        let grid = CellGrid {
            x0: -10.0,
            y0: -10.0,
            cell: 1.0,
            nx: 20,
            ny: 20,
        };
        let wall = vec![Seg {
            a: [3.0, -10.0],
            b: [3.0, 10.0],
        }];
        let scene = Scene::new(wall, vec![5.0], None);
        let target_z = vec![0.0; 400];
        let seen = visible_cells(&scene, [0.0, 0.0, 1.6], 8.0, &grid, &target_z);
        let has = |x: f64, y: f64| {
            let (i, j) = ((x + 10.0) as usize, (y + 10.0) as usize);
            seen.contains(&((j * 20 + i) as u32))
        };
        assert!(has(-5.5, 0.5) && has(2.5, 0.5));
        assert!(!has(5.5, 0.5)); // behind the 5 m wall
        assert!(!has(-9.5, 0.5)); // outside the radius
        let (counts, sums) = count_grid(
            &scene,
            &[[0.0, 0.0, 1.6]; 2],
            &[8.0; 2],
            Some(&[1.0, 2.5]),
            &grid,
            &target_z,
        );
        assert_eq!(counts[10 * 20 + 7], 2);
        assert_eq!(sums.unwrap()[10 * 20 + 7], 3.5);
    }

    #[test]
    fn shared_eyes_with_different_radii_count_like_single_observers() {
        let grid = CellGrid {
            x0: -10.0,
            y0: -10.0,
            cell: 1.0,
            nx: 20,
            ny: 20,
        };
        let wall = vec![Seg {
            a: [3.0, -4.0],
            b: [3.0, 4.0],
        }];
        let scene = Scene::new(wall, vec![5.0], None);
        let mut target_z = vec![0.0; 400];
        target_z[3] = f64::NAN; // not a target
        let (a, b, edge, off) = (
            [0.2, 0.3, 1.6],
            [-6.0, 5.0, 1.6],
            [9.6, -9.6, 1.6],
            [30.0, 0.0, 1.6],
        );
        // repeated eyes in any order, equal radii, discs past the grid edge, a disc smaller than a cell,
        // and an eye whose small disc misses the grid while its widest one reaches it
        let eyes = [a, b, a, edge, a, b, a, edge, off, off, a];
        let radii = [3.0, 4.0, 12.5, 6.0, 0.3, 4.0, 7.0, 30.0, 25.0, 5.0, 7.0];
        let weights = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0];

        let mut expected_counts = vec![0u32; 400];
        let mut expected_sums = vec![0.0f64; 400];
        for k in 0..eyes.len() {
            for c in visible_cells(&scene, eyes[k], radii[k], &grid, &target_z) {
                expected_counts[c as usize] += 1;
                expected_sums[c as usize] += weights[k];
            }
        }
        let (counts, sums) = count_grid(&scene, &eyes, &radii, Some(&weights), &grid, &target_z);
        assert_eq!(counts, expected_counts);
        for (s, e) in sums.unwrap().iter().zip(&expected_sums) {
            assert!((s - e).abs() < 1e-9, "{s} != {e}");
        }
        assert!(expected_counts.iter().any(|&n| n >= 4)); // the shared eyes overlap
    }
}

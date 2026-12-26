//! Air pollution: vertical spread of a surface or elevated plume, annual kernels and street canyons.

use std::collections::HashMap;

use rayon::prelude::*;
use std::f64::consts::{PI, TAU};

const KARMAN: f64 = 0.4;
/// Turbulent Schmidt number; fitted to the Prairie Grass tracer experiment.
const SCHMIDT: f64 = 0.8;

/// Integrated stability function of the wind profile (Businger-Dyer).
fn psi(z: f64, l: f64) -> f64 {
    let s = z / l;
    if s > 0.0 {
        return -5.0 * s.min(1.0) - 5.0 * s.max(1.0).ln();
    }
    let x = (1.0 - 16.0 * s).powf(0.25);
    2.0 * ((1.0 + x) / 2.0).ln() + ((1.0 + x * x) / 2.0).ln() - 2.0 * x.atan() + PI / 2.0
}

/// Wind speed over friction velocity.
pub fn wind(z: f64, l: f64, z0: f64) -> f64 {
    (((z / z0).ln() - psi(z, l) + psi(z0, l)) / KARMAN).max(1e-3)
}

/// Vertical diffusivity over friction velocity, falling to zero at the top `h` of the mixed layer.
fn diffusivity(z: f64, l: f64, h: f64) -> f64 {
    let s = z / l;
    let (phi, power) = if s > 0.0 {
        (1.0 + 5.0 * s.min(1.0), 1.5)
    } else {
        ((1.0 - 16.0 * s).powf(-0.5), 1.0)
    };
    KARMAN * z / (SCHMIDT * phi) * (1.0 - z / h).max(0.0).powf(power) + 1e-6
}

/// Air column with cells growing upwards, moving with the wind.
struct Column {
    centre: Vec<f64>,
    /// Wind times cell height: a unit of concentration carries this much.
    carry: Vec<f64>,
    height: Vec<f64>,
    /// Exchange between neighbouring cells.
    mix: Vec<f64>,
}

impl Column {
    fn new(edges: &[f64], wind: impl Fn(f64) -> f64, k: impl Fn(f64) -> f64) -> Self {
        let n = edges.len() - 1;
        let centre: Vec<f64> = (0..n)
            .map(|i| (edges[i].max(edges[i + 1] * 0.3) * edges[i + 1]).sqrt())
            .collect();
        let height: Vec<f64> = edges.windows(2).map(|e| e[1] - e[0]).collect();
        let carry = centre
            .iter()
            .zip(&height)
            .map(|(&z, d)| wind(z) * d)
            .collect();
        let mix = (1..n)
            .map(|i| k(edges[i]) / (centre[i] - centre[i - 1]))
            .collect();
        Self {
            centre,
            carry,
            height,
            mix,
        }
    }

    /// Solves `carry c - a d/dz(K dc/dz) = right` (Thomas algorithm).
    fn implicit(&self, a: f64, right: &mut [f64], upper: &mut [f64]) {
        let n = right.len();
        let low = |i: usize| if i > 0 { a * self.mix[i - 1] } else { 0.0 };
        let up = |i: usize| if i + 1 < n { a * self.mix[i] } else { 0.0 };
        for i in 0..n {
            let (before, value) = if i > 0 {
                (upper[i - 1], right[i - 1])
            } else {
                (0.0, 0.0)
            };
            let pivot = self.carry[i] + low(i) + up(i) - low(i) * before;
            upper[i] = up(i) / pivot;
            right[i] = (right[i] + low(i) * value) / pivot;
        }
        for i in (0..n - 1).rev() {
            right[i] += upper[i] * right[i + 1];
        }
    }

    /// One TR-BDF2 step downwind: second order, no oscillations.
    fn step(&self, c: &mut [f64], dx: f64, half: &mut Vec<f64>, upper: &mut [f64]) {
        let g = 2.0 - 2f64.sqrt();
        let n = c.len();
        half.clear();
        for i in 0..n {
            let above = if i + 1 < n {
                self.mix[i] * (c[i + 1] - c[i])
            } else {
                0.0
            };
            let below = if i > 0 {
                self.mix[i - 1] * (c[i] - c[i - 1])
            } else {
                0.0
            };
            half.push(self.carry[i] * c[i] + g * dx / 2.0 * (above - below));
        }
        self.implicit(g * dx / 2.0, half, upper);
        let (p, q) = (1.0 / (g * (2.0 - g)), (1.0 - g).powi(2) / (g * (2.0 - g)));
        for i in 0..n {
            c[i] = self.carry[i] * (p * half[i] - q * c[i]);
        }
        self.implicit((1.0 - g) / (2.0 - g) * dx, c, upper);
    }

    /// Concentration at height `z` and mean speed of the plume at each of the growing distances `x`,
    /// for a unit flux released evenly between the heights `source`.
    fn run(&self, edges: &[f64], source: (f64, f64), z: f64, x: &[f64]) -> Vec<[f64; 2]> {
        let n = self.centre.len();
        let mut release: Vec<f64> = edges
            .windows(2)
            .map(|e| (e[1].min(source.1) - e[0].max(source.0)).max(0.0))
            .collect();
        if release.iter().sum::<f64>() <= 0.0 {
            let i = edges.partition_point(|&e| e <= source.0).clamp(1, n) - 1;
            release[i] = 1.0;
        }
        let total: f64 = release.iter().sum();
        let mut c: Vec<f64> = release
            .iter()
            .zip(&self.carry)
            .map(|(r, w)| r / total / w)
            .collect();
        let at = self.centre.partition_point(|&v| v < z);
        let (mut half, mut upper) = (Vec::with_capacity(n), vec![0.0; n]);
        let (mut done, mut dx) = (0.0, x.first().map_or(1.0, |v| v / 50.0));
        x.iter()
            .map(|&goal| {
                while goal - done > 1e-9 * goal {
                    let d = dx.min(goal - done);
                    self.step(&mut c, d, &mut half, &mut upper);
                    done += d;
                    dx *= 1.06;
                }
                let value = if at == 0 {
                    c[0]
                } else if at == n {
                    c[n - 1]
                } else {
                    let f = (z - self.centre[at - 1]) / (self.centre[at] - self.centre[at - 1]);
                    c[at - 1] * (1.0 - f) + c[at] * f
                };
                let mass: f64 = c.iter().zip(&self.height).map(|(v, d)| v * d).sum();
                let flux: f64 = c.iter().zip(&self.carry).map(|(v, w)| v * w).sum();
                [value.max(0.0), flux / mass]
            })
            .collect()
    }
}

/// Crosswind-integrated concentration times friction velocity (1/m) and plume speed over friction velocity
/// at distances `x`, for each pair (Obukhov length, mixing height).
pub fn plumes(
    classes: &[(f64, f64)],
    z0: f64,
    source: (f64, f64),
    receiver: f64,
    x: &[f64],
) -> Vec<Vec<[f64; 2]>> {
    const CELLS: usize = 80;
    classes
        .par_iter()
        .map(|&(l, h)| {
            let top = h.max(1.5 * source.1).max(20.0 * z0);
            let edges: Vec<f64> = (0..=CELLS)
                .map(|i| z0 * (top / z0).powf(i as f64 / CELLS as f64))
                .collect();
            Column::new(&edges, |z| wind(z, l, z0), |z| diffusivity(z, l, top))
                .run(&edges, source, receiver, x)
        })
        .collect()
}

/// Polar table: rows are directions towards the source (clockwise from north), columns are distances.
pub struct Polar<'a> {
    pub values: &'a [f64],
    pub distance: &'a [f64],
}

impl Polar<'_> {
    /// Value for a source `east`, `north` metres away from the receiver, divided by the distance.
    fn at(&self, east: f64, north: f64) -> f64 {
        let nr = self.distance.len();
        let nth = self.values.len() / nr;
        let r = east.hypot(north).max(self.distance[0]);
        if r > self.distance[nr - 1] {
            return 0.0;
        }
        let a = east.atan2(north).rem_euclid(TAU) / TAU * nth as f64 - 0.5;
        let (i, f) = (a.floor(), a - a.floor());
        let i = i.rem_euclid(nth as f64) as usize % nth;
        let j = self.distance.partition_point(|&d| d < r).clamp(1, nr - 1);
        let (d0, d1) = (self.distance[j - 1], self.distance[j]);
        let g = (r / d0).ln() / (d1 / d0).ln();
        let row = |i: usize| self.values[i * nr + j - 1] * (1.0 - g) + self.values[i * nr + j] * g;
        (row(i) * (1.0 - f) + row((i + 1) % nth) * f) / r
    }
}

/// Square kernel of `2 n + 1` cells: concentration in the receiver cell from a unit source at an offset.
/// Row 0 and column 0 are for a receiver north-west of the source. Cells near the source are averaged over
/// both cells. The kernel fades between the distances `inner` and `outer` (`rise`: grows instead).
pub fn kernel(table: &Polar, n: usize, cell: f64, fade: Option<(f64, f64, bool)>) -> Vec<f64> {
    const NEAR: i64 = 4;
    const PARTS: i64 = 12;
    let side = 2 * n + 1;
    let share = |r: f64| match fade {
        None => 1.0,
        Some((inner, outer, rise)) => {
            let t = ((r - inner) / (outer - inner)).clamp(0.0, 1.0);
            let s = t * t * (3.0 - 2.0 * t);
            if rise {
                s
            } else {
                1.0 - s
            }
        }
    };
    // two random points of cells: triangular weights of their offset
    let offsets: Vec<(f64, f64)> = (-PARTS..PARTS)
        .map(|k| {
            let s = (k as f64 + 0.5) / PARTS as f64;
            (s * cell, (1.0 - s.abs()) / PARTS as f64)
        })
        .collect();
    let value = |x: f64, y: f64| {
        let part = share(x.hypot(y));
        if part > 0.0 {
            part * table.at(x, y)
        } else {
            0.0
        }
    };
    let mut out = vec![0.0; side * side];
    out.par_chunks_mut(side)
        .enumerate()
        .for_each(|(row, line)| {
            let down = row as i64 - n as i64;
            for (col, v) in line.iter_mut().enumerate() {
                let right = col as i64 - n as i64;
                // the source seen from the receiver
                let (x, y) = (-(right as f64) * cell, down as f64 * cell);
                *v = if down.abs() <= NEAR && right.abs() <= NEAR {
                    offsets
                        .iter()
                        .map(|&(a, p)| {
                            p * offsets
                                .iter()
                                .map(|&(b, q)| q * value(x + a, y + b))
                                .sum::<f64>()
                        })
                        .sum()
                } else {
                    value(x, y)
                };
            }
        });
    out
}

/// Street around a point of a road.
#[derive(Clone, Copy, Default)]
pub struct Street {
    /// Distance to the buildings on the left and on the right.
    pub width: [f64; 2],
    pub height: [f64; 2],
    /// Part of each side that has buildings.
    pub built: [f64; 2],
    /// Emission of all roads between the buildings, per metre.
    pub emission: f64,
}

/// Items by the square cells their boxes touch.
struct Index {
    cell: f64,
    cells: HashMap<(i64, i64), Vec<u32>>,
}

impl Index {
    fn new(boxes: impl Iterator<Item = [f64; 4]>, cell: f64) -> Self {
        let mut index = Self {
            cell,
            cells: HashMap::new(),
        };
        for (k, b) in boxes.enumerate() {
            for key in Self::keys(cell, b) {
                index.cells.entry(key).or_default().push(k as u32);
            }
        }
        index
    }

    fn keys(cell: f64, b: [f64; 4]) -> impl Iterator<Item = (i64, i64)> {
        let [x0, y0, x1, y1] = b.map(|v| (v / cell).floor() as i64);
        (x0..=x1).flat_map(move |i| (y0..=y1).map(move |j| (i, j)))
    }

    /// Items whose cells touch the box, each once.
    fn around(&self, b: [f64; 4]) -> Vec<u32> {
        let mut found: Vec<u32> = Self::keys(self.cell, b)
            .filter_map(|key| self.cells.get(&key))
            .flatten()
            .copied()
            .collect();
        found.sort_unstable();
        found.dedup();
        found
    }
}

fn median(values: &mut [f64]) -> f64 {
    values.sort_unstable_by(f64::total_cmp);
    let n = values.len();
    (values[(n - 1) / 2] + values[n / 2]) / 2.0
}

/// Buildings on both sides of road points: `along` are unit directions of the road, `rate` the emission of
/// each point, `walls` the outlines of buildings as segments with `heights`.
pub fn streets(
    points: &[[f64; 2]],
    along: &[[f64; 2]],
    rate: &[f64],
    walls: &[[f64; 4]],
    heights: &[f64],
    reach: f64,
) -> Vec<Street> {
    /// Places along the street where the buildings are looked for.
    const PLACES: [f64; 7] = [-30.0, -20.0, -10.0, 0.0, 10.0, 20.0, 30.0];
    /// Half of the length over which the emission is averaged, and how far a road may be beyond the walls.
    const HALF: f64 = 25.0;
    const MARGIN: f64 = 2.0;
    let boxed = |w: &[f64; 4]| {
        [
            w[0].min(w[2]),
            w[1].min(w[3]),
            w[0].max(w[2]),
            w[1].max(w[3]),
        ]
    };
    let wall_index = Index::new(walls.iter().map(boxed), 50.0);
    let road_index = Index::new(points.iter().map(|p| [p[0], p[1], p[0], p[1]]), 25.0);
    let around = |p: &[f64; 2], r: f64| [p[0] - r, p[1] - r, p[0] + r, p[1] + r];
    points
        .par_iter()
        .zip(along)
        .map(|(p, t)| {
            // walls in the axes of the street: along it and to the left
            let turned: Vec<([f64; 4], f64)> = wall_index
                .around(around(p, reach.hypot(PLACES[6])))
                .into_iter()
                .map(|k| {
                    let w = &walls[k as usize];
                    let turn = |x: f64, y: f64| {
                        let (x, y) = (x - p[0], y - p[1]);
                        (x * t[0] + y * t[1], y * t[0] - x * t[1])
                    };
                    let ((a, b), (c, d)) = (turn(w[0], w[1]), turn(w[2], w[3]));
                    ([a, b, c, d], heights[k as usize])
                })
                .collect();
            let mut street = Street::default();
            for (side, sign) in [1.0, -1.0].into_iter().enumerate() {
                let (mut far, mut tall) = (Vec::new(), Vec::new());
                for at in PLACES {
                    let mut hit = (reach, 0.0);
                    for &([a, b, c, d], h) in &turned {
                        if (a <= at) != (c <= at) {
                            let off = sign * (b + (d - b) * (at - a) / (c - a));
                            if off >= 0.0 && off < hit.0 {
                                hit = (off, h);
                            }
                        }
                    }
                    if hit.0 < reach {
                        far.push(hit.0);
                        tall.push(hit.1);
                    }
                }
                street.width[side] = reach;
                if !far.is_empty() {
                    street.width[side] = median(&mut far);
                    street.height[side] = median(&mut tall);
                    street.built[side] = tall.len() as f64 / PLACES.len() as f64;
                }
            }
            if street.height[0] > 0.0 && street.height[1] > 0.0 {
                let sum: f64 = road_index
                    .around(around(p, HALF.hypot(reach + MARGIN)))
                    .into_iter()
                    .filter(|&k| {
                        let q = &points[k as usize];
                        let (x, y) = (q[0] - p[0], q[1] - p[1]);
                        let left = y * t[0] - x * t[1];
                        (x * t[0] + y * t[1]).abs() < HALF
                            && left < street.width[0] + MARGIN
                            && -left < street.width[1] + MARGIN
                    })
                    .map(|k| rate[k as usize])
                    .sum();
                street.emission = sum / (2.0 * HALF);
            }
            street
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Roberts' solution for power laws of the wind and the diffusivity and a source on the ground.
    #[test]
    fn column_follows_the_exact_solution() {
        let (a, p, b, q) = (4.0, 0.2, 0.12, 0.9);
        let (r, s) = (2.0 + p - q, (1.0 + p) / (2.0 + p - q));
        let edges: Vec<f64> = std::iter::once(0.0)
            .chain((0..80).map(|i| 0.005 * (400.0f64 / 0.005).powf(i as f64 / 79.0)))
            .collect();
        let column = Column::new(&edges, |z| a * z.powf(p), |z| b * z.powf(q));
        let x = [50.0, 200.0, 800.0];
        let found = column.run(&edges, (0.0, 0.001), 1.5, &x);
        // gamma(1.2 / 1.3)
        let gamma = 1.050704_f64;
        for (x, f) in x.iter().zip(found) {
            let t = r * r * b * x / a;
            let exact = r / (a * gamma) * t.powf(-s) * (-(1.5f64.powf(r)) / t).exp();
            assert!((f[0] / exact - 1.0).abs() < 0.01, "{} {}", f[0], exact);
        }
    }

    #[test]
    fn plume_mixes_through_the_layer() {
        let x = [100.0, 1e3, 1e4, 1e5];
        let found = &plumes(&[(-50.0, 500.0)], 1.0, (0.0, 5.0), 2.0, &x)[0];
        assert!(found.windows(2).all(|w| w[1][0] < w[0][0]));
        let mixed = 1.0 / (500.0 * found[3][1]);
        assert!((found[3][0] / mixed - 1.0).abs() < 0.05);
    }

    #[test]
    fn kernel_has_the_source_upwind_and_splits_without_loss() {
        let distance = [1.0, 10.0, 100.0, 1000.0];
        let mut values = vec![0.0; 8 * 4];
        values[..4].fill(1.0); // the source is north to north-east of the receiver
        let table = Polar {
            values: &values,
            distance: &distance,
        };
        let k = kernel(&table, 5, 20.0, None);
        // receiver five rows south of the source, slightly west
        assert!(k[10 * 11 + 4] > 0.0 && k[4] == 0.0);
        let near = kernel(&table, 5, 20.0, Some((20.0, 80.0, false)));
        let far = kernel(&table, 5, 20.0, Some((20.0, 80.0, true)));
        for i in 0..k.len() {
            assert!((near[i] + far[i] - k[i]).abs() < 1e-12);
        }
    }

    #[test]
    fn street_between_two_buildings() {
        let points: Vec<[f64; 2]> = (0..21).map(|i| [i as f64 * 10.0, 0.0]).collect();
        let along = vec![[1.0, 0.0]; 21];
        let walls = [[-50.0, 10.0, 250.0, 10.0], [250.0, -8.0, -50.0, -8.0]];
        let found = streets(&points, &along, &[2.0; 21], &walls, &[15.0, 12.0], 40.0);
        let s = found[10];
        assert_eq!(s.width, [10.0, 8.0]);
        assert_eq!(s.height, [15.0, 12.0]);
        assert_eq!(s.built, [1.0, 1.0]);
        assert!((s.emission - 0.2).abs() < 1e-12);
        let open = streets(&points, &along, &[2.0; 21], &walls[..1], &[15.0], 40.0);
        assert_eq!(open[10].emission, 0.0);
    }
}

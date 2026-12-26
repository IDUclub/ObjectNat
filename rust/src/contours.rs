//! Marching squares and triangles. The high side of every directed edge is on its left.

use std::collections::{HashMap, HashSet};

use rayon::prelude::*;

type XY = [f64; 2];
pub(crate) type Paths = Vec<Vec<XY>>;

#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
struct Point([u64; 2]);

impl From<XY> for Point {
    fn from(xy: XY) -> Self {
        Self(xy.map(|v| if v == 0.0 { 0 } else { v.to_bits() }))
    }
}

impl Point {
    fn xy(self) -> XY {
        self.0.map(f64::from_bits)
    }
}

struct Edges {
    segments: HashSet<(Point, Point)>,
    rings: bool,
}

impl Edges {
    fn new(rings: bool) -> Self {
        Self {
            segments: HashSet::new(),
            rings,
        }
    }

    fn push(&mut self, a: XY, b: XY) {
        let (a, b) = (Point::from(a), Point::from(b));
        if a == b {
            return;
        }
        if self.rings {
            if !self.segments.remove(&(b, a)) {
                self.segments.insert((a, b));
            }
        } else {
            self.segments.insert((a.min(b), a.max(b)));
        }
    }

    fn push_side(&mut self, a: XY, b: XY, split: bool) {
        if split {
            let mid = midpoint(a, b);
            self.push(a, mid);
            self.push(mid, b);
        } else {
            self.push(a, b);
        }
    }

    fn paths(self) -> Paths {
        let mut adjacent: HashMap<Point, Vec<Point>> = HashMap::new();
        for (a, b) in self.segments {
            adjacent.entry(a).or_default().push(b);
            if !self.rings {
                adjacent.entry(b).or_default().push(a);
            }
        }
        let mut starts: Vec<_> = adjacent.keys().copied().collect();
        starts.sort_unstable();
        if !self.rings {
            // Start open chains at endpoints or junctions before tracing cycles.
            starts.sort_by_key(|p| adjacent[p].len() == 2);
        }
        for ends in adjacent.values_mut() {
            ends.sort_unstable();
        }

        let mut paths = Vec::new();
        // Retain the original degrees, since previously used edges are removed.
        let junctions: HashSet<_> = if self.rings {
            HashSet::new()
        } else {
            starts
                .iter()
                .copied()
                .filter(|p| adjacent[p].len() != 2)
                .collect()
        };
        for start in starts {
            while let Some(next) = adjacent.get_mut(&start).and_then(Vec::pop) {
                let mut path = vec![start.xy(), next.xy()];
                let (mut prev, mut end) = (start, next);
                let mut branched = false;
                while let Some(ends) = adjacent.get_mut(&end) {
                    if !self.rings {
                        if let Some(i) = ends.iter().position(|&p| p == prev) {
                            ends.swap_remove(i);
                        }
                    }
                    if end == start || ends.is_empty() || junctions.contains(&end) {
                        break;
                    }
                    let choice = if self.rings && ends.len() > 1 {
                        branched = true;
                        // At a vertex shared by two rings, continue around the face on the left.
                        ends.iter()
                            .enumerate()
                            .max_by(|(_, &a), (_, &b)| {
                                turn(prev.xy(), end.xy(), a.xy()).total_cmp(&turn(
                                    prev.xy(),
                                    end.xy(),
                                    b.xy(),
                                ))
                            })
                            .map_or(0, |(i, _)| i)
                    } else {
                        0
                    };
                    (prev, end) = (end, ends.swap_remove(choice));
                    path.push(end.xy());
                }
                if self.rings && end == start && branched {
                    split_ring(path, &mut paths);
                } else if !self.rings || (end == start && path.len() >= 4) {
                    paths.push(path);
                }
            }
        }
        paths
    }
}

/// A traced face can revisit a vertex where its boundary touches itself.
/// Split there before classifying the cycles as shells or holes.
fn split_ring(ring: Vec<XY>, paths: &mut Paths) {
    let mut seen = HashMap::new();
    let mut path = Vec::new();
    for xy in ring {
        let point = Point::from(xy);
        if let Some(&index) = seen.get(&point) {
            if path.len() - index >= 3 {
                let mut cycle = path[index..].to_vec();
                cycle.push(xy);
                paths.push(cycle);
            }
            for removed in path.drain(index + 1..) {
                seen.remove(&Point::from(removed));
            }
        } else {
            seen.insert(point, path.len());
            path.push(xy);
        }
    }
}

fn turn(a: XY, b: XY, c: XY) -> f64 {
    let (x, y) = (b[0] - a[0], b[1] - a[1]);
    let (u, v) = (c[0] - b[0], c[1] - b[1]);
    (x * v - y * u).atan2(x * u + y * v)
}

fn crossing(mut a: XY, mut b: XY, mut va: f64, mut vb: f64, level: f64) -> XY {
    // Always interpolate in the same direction across a shared edge.
    if Point::from(a) > Point::from(b) {
        std::mem::swap(&mut a, &mut b);
        std::mem::swap(&mut va, &mut vb);
    }
    if level == va {
        return a;
    }
    if level == vb {
        return b;
    }
    let span = vb - va;
    let t = if span.is_finite() {
        (level - va) / span
    } else {
        (level * 0.5 - va * 0.5) / (vb * 0.5 - va * 0.5)
    };
    [a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])]
}

#[derive(Clone, Copy)]
struct Trace {
    lower: f64,
    upper: Option<f64>,
}

impl Trace {
    fn skip(self, values: &[f64], border: u8) -> bool {
        let (mut low, mut high, mut missing) = (f64::INFINITY, f64::NEG_INFINITY, false);
        for &value in values {
            if value.is_finite() {
                low = low.min(value);
                high = high.max(value);
            } else {
                missing = true;
            }
        }
        high < self.lower
            || match self.upper {
                None => low >= self.lower,
                Some(upper) => {
                    low >= upper || (low >= self.lower && high < upper && !missing && border == 0)
                }
            }
    }
}

fn traces(levels: &[f64], rings: bool) -> Vec<Trace> {
    if rings {
        levels
            .windows(2)
            .map(|w| Trace {
                lower: w[0],
                upper: Some(w[1]),
            })
            .collect()
    } else {
        levels
            .iter()
            .map(|&level| Trace {
                lower: level,
                upper: None,
            })
            .collect()
    }
}

#[derive(Clone, Copy)]
struct Side {
    a: XY,
    b: XY,
    va: f64,
    vb: f64,
}

/// A counterclockwise triangle or square. Overrides keep the original interpolation
/// on a side shared with a square that was split around missing data.
struct Patch<const N: usize> {
    points: [XY; N],
    values: [f64; N],
    border: u8,
    original: [Option<Side>; N],
    split_flat_sides: bool,
}

impl<const N: usize> Patch<N> {
    fn hit(&self, i: usize, level: f64) -> XY {
        let j = (i + 1) % N;
        let Side { a, b, va, vb } = self.original[i].unwrap_or(Side {
            a: self.points[i],
            b: self.points[j],
            va: self.values[i],
            vb: self.values[j],
        });
        crossing(a, b, va, vb, level)
    }

    fn contour(&self, level: f64, reverse: bool, edges: &mut Edges) {
        let high = self.values.map(|v| v >= level);
        let mut entries = [(0, [0.0; 2]); 2];
        let mut exits = [(0, [0.0; 2]); 2];
        let (mut n_in, mut n_out) = (0, 0);
        for i in 0..N {
            let j = (i + 1) % N;
            if high[i] != high[j] {
                let hit = self.hit(i, level);
                // A high-to-low crossing starts a contour with high on the left.
                if high[i] {
                    entries[n_in] = (i, hit);
                    n_in += 1;
                } else {
                    exits[n_out] = (i, hit);
                    n_out += 1;
                }
            }
        }
        if n_in == 2 {
            let mean = self.values.iter().map(|v| v / N as f64).sum::<f64>();
            let next_exit = (entries[0].0 + if mean >= level { 1 } else { 3 }) % N;
            if exits[0].0 != next_exit {
                exits.swap(0, 1);
            }
        }
        for ((_, a), (_, b)) in entries.into_iter().zip(exits).take(n_in) {
            let side = (0..N).find(|&i| {
                let (p, q) = (self.points[i], self.points[(i + 1) % N]);
                (a == p && b == q) || (a == q && b == p)
            });
            let on_border = side.is_some_and(|i| self.border & (1 << i) != 0);
            if edges.rings || !on_border {
                // A missing-data quarter can contribute half of a flat side.
                let (a, b) = if reverse { (b, a) } else { (a, b) };
                edges.push_side(a, b, self.split_flat_sides && side.is_some());
            }
        }
    }

    /// Add the perimeter of the set difference along the data boundary. The
    /// two interior contours are already the boundaries of the superlevel
    /// sets, and reversing the upper contour subtracts its interior.
    fn band_border(&self, lower: f64, upper: f64, edges: &mut Edges) {
        for i in 0..N {
            if self.border & (1 << i) == 0 {
                continue;
            }
            let j = (i + 1) % N;
            let (va, vb) = (self.values[i], self.values[j]);
            if va.max(vb) < lower || va.min(vb) >= upper {
                continue;
            }
            let endpoint = |k| {
                let value = self.values[k];
                if value < lower {
                    self.hit(i, lower)
                } else if value >= upper {
                    self.hit(i, upper)
                } else {
                    self.points[k]
                }
            };
            let (a, b) = (endpoint(i), endpoint(j));
            edges.push_side(a, b, self.split_flat_sides && va == lower && vb == lower);
        }
    }

    fn trace(&self, trace: Trace, edges: &mut Edges) {
        self.contour(trace.lower, false, edges);
        if let Some(upper) = trace.upper {
            self.contour(upper, true, edges);
            if self.border != 0 {
                self.band_border(trace.lower, upper, edges);
            }
        }
    }
}

fn midpoint(a: XY, b: XY) -> XY {
    [(a[0] + b[0]) * 0.5, (a[1] + b[1]) * 0.5]
}

/// A square touching missing data is split into four quarters, one per sample.
/// Keep only the quarters of valid samples, preserving their full cell footprint.
/// On shared sides, the original two valid samples still define the crossing.
fn march_partial(points: [XY; 4], values: [f64; 4], border: u8, trace: Trace, edges: &mut Edges) {
    let valid = values.map(f64::is_finite);
    let count = valid.iter().filter(|&&v| v).count() as f64;
    let centre_value = values
        .iter()
        .filter(|v| v.is_finite())
        .map(|v| v / count)
        .sum();
    let centre = midpoint(points[0], points[2]);
    let midpoints = std::array::from_fn::<_, 4, _>(|i| midpoint(points[i], points[(i + 1) % 4]));
    let sides = std::array::from_fn::<_, 4, _>(|i| {
        let j = (i + 1) % 4;
        (valid[i] && valid[j]).then_some(Side {
            a: points[i],
            b: points[j],
            va: values[i],
            vb: values[j],
        })
    });
    for i in 0..4 {
        if !valid[i] {
            continue;
        }
        let next = (i + 1) % 4;
        let prev = (i + 3) % 4;
        let average = |j| {
            if valid[j] {
                values[i] * 0.5 + values[j] * 0.5
            } else {
                values[i]
            }
        };
        let quarter_border = u8::from(border & (1 << i) != 0)
            | (u8::from(!valid[next]) << 1)
            | (u8::from(!valid[prev]) << 2)
            | (u8::from(border & (1 << prev) != 0) << 3);
        Patch {
            points: [points[i], midpoints[i], centre, midpoints[prev]],
            values: [values[i], average(next), centre_value, average(prev)],
            border: quarter_border,
            original: [sides[i], None, None, sides[prev]],
            split_flat_sides: false,
        }
        .trace(trace, edges);
    }
}

struct Grid {
    padded: Vec<f64>,
    x: Vec<f64>,
    y: Vec<f64>,
}

impl Grid {
    fn new(values: &[f64], rows: usize, cols: usize) -> Self {
        let width = cols + 2;
        let mut padded = Vec::with_capacity((rows + 2) * width);
        for r in 0..rows + 2 {
            let start = r.saturating_sub(1).min(rows - 1) * cols;
            let row = &values[start..start + cols];
            padded.push(row[0]);
            padded.extend_from_slice(row);
            padded.push(row[cols - 1]);
        }
        let axis = |n| {
            (0..n + 2)
                .map(|i| (i as f64 - 0.5).clamp(0.0, n as f64))
                .collect()
        };
        Self {
            padded,
            x: axis(cols),
            y: axis(rows),
        }
    }

    fn trace(&self, trace: Trace) -> Paths {
        let mut edges = Edges::new(trace.upper.is_some());
        let width = self.x.len();
        let height = self.y.len();
        for (r, ys) in self.y.windows(2).enumerate() {
            let top = &self.padded[r * width..][..width];
            let bottom = &self.padded[(r + 1) * width..][..width];
            for c in 0..width - 1 {
                let values = [top[c], top[c + 1], bottom[c + 1], bottom[c]];
                let border = u8::from(r == 0)
                    | (u8::from(c + 2 == width) << 1)
                    | (u8::from(r + 2 == height) << 2)
                    | (u8::from(c == 0) << 3);
                if trace.skip(&values, border) {
                    continue;
                }
                let points = [
                    [self.x[c], ys[0]],
                    [self.x[c + 1], ys[0]],
                    [self.x[c + 1], ys[1]],
                    [self.x[c], ys[1]],
                ];
                if values.iter().all(|v| v.is_finite()) {
                    Patch {
                        points,
                        values,
                        border,
                        original: [None; 4],
                        split_flat_sides: true,
                    }
                    .trace(trace, &mut edges);
                } else {
                    march_partial(points, values, border, trace, &mut edges);
                }
            }
        }
        edges.paths()
    }
}

pub(crate) fn grid(
    values: &[f64],
    rows: usize,
    cols: usize,
    levels: &[f64],
    rings: bool,
) -> Vec<Paths> {
    let grid = Grid::new(values, rows, cols);
    traces(levels, rings)
        .into_par_iter()
        .map(|trace| grid.trace(trace))
        .collect()
}

pub(crate) fn triangles(
    xy: &[XY],
    values: &[f64],
    faces: &[([usize; 3], u8)],
    levels: &[f64],
    rings: bool,
) -> Vec<Paths> {
    traces(levels, rings)
        .into_par_iter()
        .map(|trace| {
            let mut edges = Edges::new(rings);
            for &(indices, border) in faces {
                let values = indices.map(|i| values[i]);
                if !trace.skip(&values, border) {
                    Patch {
                        points: indices.map(|i| xy[i]),
                        values,
                        border,
                        original: [None; 3],
                        split_flat_sides: false,
                    }
                    .trace(trace, &mut edges);
                }
            }
            edges.paths()
        })
        .collect()
}

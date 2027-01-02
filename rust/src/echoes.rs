//! Reflections of the receiver-grid noise model (image sources).
//!
//! A source is mirrored in a wall, the image in the next wall and so on. The image sends sound through the
//! wall it stands behind; a receiver there gets it when the way back meets every wall of the chain and
//! nothing blocks the legs between them. With heights of the walls, a blocked way may still pass over the
//! roofs: the legs are laid out into one vertical section and attenuated like the direct way
//! (`section_factor`). So the sound that came over a roof into a yard is reflected by the walls of the yard,
//! which the source does not see.
//!
//! Only walls near the source or near the receiver (`reflection_max_dist`) reflect. This keeps the way the
//! same in both directions and bounds the walls a receiver has to do with.

use std::sync::{Arc, OnceLock};

use rayon::prelude::*;

use crate::noise::{
    dist, point_segment_dist, section_factor, vegetation_db, NoiseInput, Source, DB_TO_NEPER,
};
use crate::visibility::{segment_params, Pt, Scratch};

/// Share of the energy at a receiver without reflections below which a single reflection is skipped. With the
/// thousands of samples of a street network the levels change by 0.004 dB on average.
const FAINT: f64 = 1e-4;
/// Rows of the grid in one piece of work: few sources alone would not keep all threads busy otherwise.
const ROWS: usize = 32;
/// Pieces computed at once before their energies are added in order, which keeps sums reproducible.
const BATCH: usize = 4096;

#[inline]
fn sub(p: Pt, q: Pt) -> Pt {
    [p[0] - q[0], p[1] - q[1]]
}

#[inline]
fn cross(p: Pt, q: Pt) -> f64 {
    p[0] * q[1] - p[1] * q[0]
}

type Box4 = [f64; 4];

fn meet(a: Box4, b: Box4) -> Box4 {
    [
        a[0].max(b[0]),
        a[1].max(b[1]),
        a[2].min(b[2]),
        a[3].min(b[3]),
    ]
}

fn widen(b: Box4, by: f64) -> Box4 {
    [b[0] - by, b[1] - by, b[2] + by, b[3] + by]
}

fn empty(b: Box4) -> bool {
    b[0] > b[2] || b[1] > b[3]
}

/// One reflection of a chain.
#[derive(Clone, Copy)]
struct Bounce {
    wall: u32,
    /// The source mirrored in the walls of the chain up to this one.
    image: Pt,
    /// Whether the wall is near the source; otherwise it reflects only to receivers near it.
    near_source: bool,
}

/// What an image sends through a part `(a, b)` of its wall: the wedge from the image beyond the wall, seen
/// from the image counter-clockwise from `a` to `b`.
#[derive(Clone, Copy)]
struct Wedge {
    image: Pt,
    a: Pt,
    b: Pt,
    reach: f64,
}

impl Wedge {
    fn new(image: Pt, a: Pt, b: Pt, reach: f64) -> Option<Wedge> {
        let turn = cross(sub(a, image), sub(b, image));
        if turn == 0.0 {
            return None;
        }
        let (a, b) = if turn > 0.0 { (a, b) } else { (b, a) };
        Some(Wedge { image, a, b, reach })
    }

    /// Bounding box of the wedge from the wall to the reach.
    fn bbox(&self) -> Box4 {
        let m = self.image;
        let (da, db) = (sub(self.a, m), sub(self.b, m));
        let mut out = [
            f64::INFINITY,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::NEG_INFINITY,
        ];
        let mut add = |p: Pt| {
            out = [
                out[0].min(p[0]),
                out[1].min(p[1]),
                out[2].max(p[0]),
                out[3].max(p[1]),
            ];
        };
        add(self.a);
        add(self.b);
        for d in [da, db] {
            let k = self.reach / d[0].hypot(d[1]).max(1e-12);
            add([m[0] + d[0] * k, m[1] + d[1] * k]);
        }
        for d in [[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0], [0.0, -1.0]] {
            if cross(da, d) > 0.0 && cross(d, db) > 0.0 {
                add([m[0] + d[0] * self.reach, m[1] + d[1] * self.reach]);
            }
        }
        out
    }

    /// The columns `x0 + i * step` of the row at `y` inside the wedge and the box, as a half-open range.
    fn columns(&self, y: f64, limit: Box4, x0: f64, step: f64, nx: usize) -> (usize, usize) {
        let m = self.image;
        let dy = y - m[1];
        let half = self.reach * self.reach - dy * dy;
        if half < 0.0 {
            return (0, 0);
        }
        let half = half.sqrt();
        let (mut low, mut high) = (limit[0].max(m[0] - half), limit[2].min(m[0] + half));
        // cross(d, p - o) >= 0 along the row: d0 * (y - o1) - d1 * (x - o0) >= 0
        let mut side = |d: Pt, o: Pt| {
            let level = d[0] * (y - o[1]);
            if d[1] == 0.0 {
                if level < 0.0 {
                    low = f64::INFINITY;
                }
            } else {
                let x = o[0] + level / d[1];
                if d[1] > 0.0 {
                    high = high.min(x);
                } else {
                    low = low.max(x);
                }
            }
        };
        side(sub(self.a, m), m);
        side(sub(m, self.b), m);
        side(sub(self.a, self.b), self.a);
        if low > high {
            return (0, 0);
        }
        let from = ((low - x0) / step).ceil().max(0.0) as usize;
        let to = (((high - x0) / step).floor() + 1.0).max(0.0) as usize;
        (from.min(nx), to.min(nx))
    }

    /// The part of `p -> q` inside the wedge beyond the wall, if any.
    fn clip(&self, p: Pt, q: Pt) -> Option<(Pt, Pt)> {
        let d = sub(q, p);
        let (mut t0, mut t1) = (0.0f64, 1.0f64);
        let m = self.image;
        for (e, o) in [
            (sub(self.a, m), m),
            (sub(m, self.b), m),
            (sub(self.a, self.b), self.a),
        ] {
            let (num, den) = (cross(e, sub(p, o)), cross(e, d));
            if den == 0.0 {
                if num < 0.0 {
                    return None;
                }
            } else if den > 0.0 {
                t0 = t0.max(-num / den);
            } else {
                t1 = t1.min(-num / den);
            }
        }
        if (t1 - t0) * d[0].hypot(d[1]) < 1e-9 {
            return None;
        }
        Some((
            [p[0] + t0 * d[0], p[1] + t0 * d[1]],
            [p[0] + t1 * d[0], p[1] + t1 * d[1]],
        ))
    }
}

/// A first wall of a source and the part of it that counts.
#[derive(Clone)]
struct Start {
    source: u32,
    wall: u32,
    part: Option<(Pt, Pt)>,
    /// Rows of the grid to look at.
    rows: (usize, usize),
    /// Walls that matter to this source.
    walls: Arc<Vec<u32>>,
}

/// Adds the energy of reflections up to `input.reflection_n` to `energy`, which holds what comes without
/// them (before the gain of the ground). Only receivers of `wanted` are looked at.
pub fn add_echoes(input: &NoiseInput, wanted: &[bool], energy: &mut [f64]) {
    if input.reflection_n == 0 || input.walls.segs.is_empty() {
        return;
    }
    let scene = Scene::new(input, wanted, energy);
    let starts: Vec<Start> = input
        .sources
        .par_iter()
        .enumerate()
        .map_init(Scratch::default, |sc, (s, src)| {
            first_walls(input, &scene, s, src, sc)
        })
        .flatten_iter()
        .collect();
    let starts = pieces(input, starts);
    let mut found: Vec<Vec<(u32, f64)>> = Vec::new();

    for batch in starts.chunks(BATCH) {
        batch
            .par_iter()
            .map_init(Tracer::default, |tracer, start| {
                tracer.out = Vec::new();
                tracer.start(input, &scene, start);
                std::mem::take(&mut tracer.out)
            })
            .collect_into_vec(&mut found);
        for (idx, e) in found.iter().flatten() {
            energy[*idx as usize] += e;
        }
    }
}

/// What the threads share.
struct Scene<'a> {
    wanted: &'a [bool],
    /// Energy that comes without reflections.
    known: Vec<f64>,
    /// Number of wanted receivers in all rows and columns before `(i, j)`, `(nx + 1) * (ny + 1)`.
    counts: Vec<u32>,
    /// Walls that the reflections of a wall may meet next, found when first asked for.
    next: Vec<OnceLock<Vec<u32>>>,
    /// The least energy that counts for a receiver near a wall, found when first asked for.
    least: Vec<OnceLock<f64>>,
}

impl<'a> Scene<'a> {
    fn new(input: &NoiseInput, wanted: &'a [bool], energy: &[f64]) -> Scene<'a> {
        let (nx, ny) = (input.grid.nx, input.grid.ny);
        let mut counts = vec![0u32; (nx + 1) * (ny + 1)];
        for j in 0..ny {
            let mut row = 0;
            for i in 0..nx {
                row += u32::from(wanted[j * nx + i]);
                counts[(j + 1) * (nx + 1) + i + 1] = counts[j * (nx + 1) + i + 1] + row;
            }
        }
        Scene {
            wanted,
            known: energy.to_vec(),
            counts,
            next: (0..input.walls.segs.len())
                .map(|_| OnceLock::new())
                .collect(),
            least: (0..input.walls.segs.len())
                .map(|_| OnceLock::new())
                .collect(),
        }
    }

    /// Whether any wanted receiver lies in the box.
    fn any_in(&self, input: &NoiseInput, b: Box4) -> bool {
        let g = input.grid;
        let (i0, j0, i1, j1) = self.cells(input, b);
        if i0 >= i1 || j0 >= j1 {
            return false;
        }
        let at = |i: usize, j: usize| u64::from(self.counts[j * (g.nx + 1) + i]);
        at(i1, j1) + at(i0, j0) > at(i0, j1) + at(i1, j0)
    }

    /// Columns and rows of the grid inside the box, as half-open ranges.
    fn cells(&self, input: &NoiseInput, b: Box4) -> (usize, usize, usize, usize) {
        let g = input.grid;
        let from =
            |v: f64, start: f64, n: usize| (((v - start) / g.step).ceil().max(0.0) as usize).min(n);
        let to = |v: f64, start: f64, n: usize| {
            (((v - start) / g.step).floor() + 1.0).clamp(0.0, n as f64) as usize
        };
        (
            from(b[0], g.x0, g.nx),
            from(b[1], g.y0, g.ny),
            to(b[2], g.x0, g.nx),
            to(b[3], g.y0, g.ny),
        )
    }

    /// The least energy that counts for some receiver near the wall; infinite when there is none.
    fn least_near(&self, input: &NoiseInput, wall: u32) -> f64 {
        *self.least[wall as usize].get_or_init(|| {
            let near = widen(wall_box(input, wall), input.reflection_max_dist);
            let (i0, j0, i1, j1) = self.cells(input, near);
            let mut quietest = f64::INFINITY;
            for j in j0..j1 {
                for i in i0..i1 {
                    let idx = j * input.grid.nx + i;
                    if self.wanted[idx] {
                        quietest = quietest.min(self.known[idx]);
                    }
                }
            }
            if quietest.is_infinite() {
                return f64::INFINITY;
            }
            (FAINT * quietest).max(input.floor_energy)
        })
    }

    /// Walls facing `wall`, near enough for a receiver to be near both.
    fn next_to(&self, input: &NoiseInput, wall: u32) -> &[u32] {
        self.next[wall as usize].get_or_init(|| {
            let w = &input.walls.segs[wall as usize];
            let mut ids = Vec::new();
            let around = widen(wall_box(input, wall), 2.0 * input.reflection_max_dist);
            input.walls.grid.query_box(around, |id| ids.push(id));
            ids.sort_unstable();
            ids.dedup();
            ids.retain(|&id| {
                let v = &input.walls.segs[id as usize];
                id != wall
                    && (in_front(input, wall, v.a) || in_front(input, wall, v.b))
                    && (in_front(input, id, w.a) || in_front(input, id, w.b))
            });
            ids
        })
    }
}

fn wall_box(input: &NoiseInput, wall: u32) -> Box4 {
    let w = &input.walls.segs[wall as usize];
    [
        w.a[0].min(w.b[0]),
        w.a[1].min(w.b[1]),
        w.a[0].max(w.b[0]),
        w.a[1].max(w.b[1]),
    ]
}

/// Splits the first walls near a source, whose sound goes all over the grid, into bands of rows.
fn pieces(input: &NoiseInput, starts: Vec<Start>) -> Vec<Start> {
    if input.sources.len() > 8 * rayon::current_num_threads() {
        return starts;
    }
    let mut out = Vec::new();
    for start in starts {
        let w = &input.walls.segs[start.wall as usize];
        let at = input.sources[start.source as usize].at;
        if point_segment_dist(at, w.a, w.b) > input.reflection_max_dist {
            out.push(start);
            continue;
        }
        out.extend((0..input.grid.ny).step_by(ROWS).map(|j| Start {
            rows: (j, (j + ROWS).min(input.grid.ny)),
            ..start.clone()
        }));
    }
    out
}

/// Whether `p` is in front of the wall: outside an obstacle, on any side of a line.
#[inline]
fn in_front(input: &NoiseInput, wall: u32, p: Pt) -> bool {
    let s = &input.walls.segs[wall as usize];
    let side = cross(sub(s.b, s.a), sub(p, s.a));
    let scale = dist(s.a, s.b) * 1e-9;
    if input.walls.one_sided[wall as usize] {
        side < -scale
    } else {
        side.abs() > scale
    }
}

fn mirror(p: Pt, a: Pt, b: Pt) -> Pt {
    let e = sub(b, a);
    let ap = sub(p, a);
    let t = (ap[0] * e[0] + ap[1] * e[1]) / (e[0] * e[0] + e[1] * e[1]);
    [
        2.0 * (a[0] + t * e[0]) - p[0],
        2.0 * (a[1] + t * e[1]) - p[1],
    ]
}

/// Walls that may reflect the sound of a source first: those it sees, and with roofs all that face it.
fn first_walls(
    input: &NoiseInput,
    scene: &Scene,
    s: usize,
    src: &Source,
    sc: &mut Scratch,
) -> Vec<Start> {
    // the walls that matter are near the source or near a receiver
    let reach = src
        .reflection_reach
        .min(src.ring.far + input.reflection_max_dist);
    let source = s as u32;
    let rows = (0, input.grid.ny);
    if reach <= 0.0 {
        return Vec::new();
    }
    // no way to a wall is shorter than the straight one, whatever reflects it before
    let around = widen([src.at[0], src.at[1], src.at[0], src.at[1]], reach);
    let mut walls = Vec::new();
    input.walls.grid.query_box(around, |id| walls.push(id));
    walls.sort_unstable();
    walls.dedup();
    let power = 10f64.powf(src.level_db / 10.0);
    walls.retain(|&wall| {
        let w = &input.walls.segs[wall as usize];
        let d = point_segment_dist(src.at, w.a, w.b);
        d <= input.reflection_max_dist
            || (d < reach
                && spread(src, power, d) >= src.ring.count * scene.least_near(input, wall))
    });
    let walls = Arc::new(walls);
    let start = |wall: u32, part: Option<(Pt, Pt)>| Start {
        source,
        wall,
        part,
        rows,
        walls: Arc::clone(&walls),
    };
    if input.roofs.is_none() {
        let Some(runs) = input.walls.visible_runs(src.at, reach, 64, sc) else {
            return Vec::new();
        };
        return runs
            .runs
            .iter()
            .filter_map(|&(wall, a, b)| {
                let wall = wall?;
                (dist(a, b) >= 1e-6
                    && in_front(input, wall, src.at)
                    && walls.binary_search(&wall).is_ok())
                .then(|| start(wall, Some((a, b))))
            })
            .collect();
    }
    walls
        .iter()
        .filter(|&&wall| in_front(input, wall, src.at))
        .map(|&wall| start(wall, None))
        .collect()
}

/// What is left of `power` after `d` metres in the open.
#[inline]
fn spread(src: &Source, power: f64, d: f64) -> f64 {
    let l = d.max(1.0);
    power / (l * l) * (-DB_TO_NEPER * src.air_db_per_m * d).exp()
}

/// Follows chains of reflections depth first.
#[derive(Default)]
struct Tracer {
    out: Vec<(u32, f64)>,
    chain: Vec<Bounce>,
    way: Vec<Pt>,
    hits: Vec<(f64, u32)>,
    section: Vec<Pt>,
    ground: Vec<Pt>,
    passes: Vec<Pt>,
    crossings: Vec<f64>,
}

impl Tracer {
    fn start(&mut self, input: &NoiseInput, scene: &Scene, start: &Start) {
        let src = &input.sources[start.source as usize];
        let w = &input.walls.segs[start.wall as usize];
        let (a, b) = start.part.unwrap_or((w.a, w.b));
        // only the receivers of these rows
        let g = input.grid;
        let (from, to) = (start.rows.0 as f64, start.rows.1 as f64);
        let limit = [
            f64::NEG_INFINITY,
            g.y0 + (from - 0.5) * g.step,
            f64::INFINITY,
            g.y0 + (to - 0.5) * g.step,
        ];
        let limit = meet(
            limit,
            widen([src.at[0], src.at[1], src.at[0], src.at[1]], src.ring.far),
        );
        self.chain.clear();
        self.follow(
            input,
            scene,
            src,
            &start.walls,
            start.wall,
            (a, b),
            10f64.powf(src.level_db / 10.0),
            limit,
        );
    }

    /// Mirrors the last image in the part `(a, b)` of `wall`, collects what the receivers get and goes on to
    /// the next walls. `limit` bounds the receivers the walls so far may reflect to.
    #[allow(clippy::too_many_arguments)]
    fn follow(
        &mut self,
        input: &NoiseInput,
        scene: &Scene,
        src: &Source,
        walls: &[u32],
        wall: u32,
        (a, b): (Pt, Pt),
        power: f64,
        limit: Box4,
    ) {
        let w = &input.walls.segs[wall as usize];
        let near_source = point_segment_dist(src.at, w.a, w.b) <= input.reflection_max_dist;
        let limit = if near_source {
            limit
        } else {
            meet(
                limit,
                widen(wall_box(input, wall), input.reflection_max_dist),
            )
        };
        let from = self.chain.last().map_or(src.at, |c| c.image);
        let reach = src.reflection_reach;
        let nearest = point_segment_dist(from, a, b);
        let loss = input
            .wall_loss_db
            .get(wall as usize)
            .copied()
            .unwrap_or(0.0);
        let power = power * 10f64.powf(-loss / 10.0);
        let least = if near_source {
            input.floor_energy
        } else {
            scene.least_near(input, wall)
        };
        if nearest >= reach
            || spread(src, power, nearest) < src.ring.count * least
            || !scene.any_in(input, limit)
        {
            return;
        }
        let image = mirror(from, w.a, w.b);
        let Some(wedge) = Wedge::new(image, a, b, reach) else {
            return;
        };
        let area = meet(limit, wedge.bbox());
        self.chain.push(Bounce {
            wall,
            image,
            near_source,
        });
        if !empty(area) {
            self.receivers(input, scene, src, &wedge, power, area);
        }
        let depth = self.chain.len();
        if depth < input.reflection_n {
            if self.chain.iter().all(|c| c.near_source) {
                self.go_on(input, scene, src, &wedge, walls, walls, power, limit);
            } else {
                // the receivers are near this wall, so the next one is, too
                self.go_on(
                    input,
                    scene,
                    src,
                    &wedge,
                    walls,
                    scene.next_to(input, wall),
                    power,
                    limit,
                );
            }
        }
        self.chain.pop();
    }

    #[allow(clippy::too_many_arguments)]
    fn go_on(
        &mut self,
        input: &NoiseInput,
        scene: &Scene,
        src: &Source,
        wedge: &Wedge,
        walls: &[u32],
        ids: &[u32],
        power: f64,
        limit: Box4,
    ) {
        let last = self.chain.last().map(|c| c.wall);
        for &id in ids {
            if Some(id) == last || !in_front(input, id, wedge.image) {
                continue;
            }
            let v = &input.walls.segs[id as usize];
            if let Some(part) = wedge.clip(v.a, v.b) {
                self.follow(input, scene, src, walls, id, part, power, limit);
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn receivers(
        &mut self,
        input: &NoiseInput,
        scene: &Scene,
        src: &Source,
        wedge: &Wedge,
        power: f64,
        area: Box4,
    ) {
        let g = input.grid;
        let j0 = ((area[1] - g.y0) / g.step).ceil().max(0.0) as usize;
        let j1 = (((area[3] - g.y0) / g.step).floor() + 1.0).max(0.0) as usize;
        for j in j0..j1.min(g.ny) {
            let y = g.y0 + j as f64 * g.step;
            let (i0, i1) = wedge.columns(y, area, g.x0, g.step, g.nx);
            for i in i0..i1 {
                let idx = j * g.nx + i;
                if !scene.wanted[idx] {
                    continue;
                }
                let r = [g.x0 + i as f64 * g.step, y];
                let length = dist(wedge.image, r);
                let open = spread(src, power, length);
                let least = src.ring.count * input.floor_energy.max(FAINT * scene.known[idx]);
                if open < least || !src.is_for(r, dist(src.at, r)) {
                    continue;
                }
                let e = open * self.passes(input, src, r, length, least / open);
                if e >= least {
                    self.out.push((idx as u32, e));
                }
            }
        }
    }

    /// Share of the sound of the last image that gets to `r`.
    fn passes(&mut self, input: &NoiseInput, src: &Source, r: Pt, length: f64, least: f64) -> f64 {
        self.way.clear();
        self.way.push(r);
        let mut target = r;
        for c in self.chain.iter().rev() {
            let w = &input.walls.segs[c.wall as usize];
            if !c.near_source && point_segment_dist(r, w.a, w.b) > input.reflection_max_dist {
                return 0.0;
            }
            let Some((t, u)) = segment_params(c.image, target, w) else {
                return 0.0;
            };
            if t <= 0.0 || t >= 1.0 || !(-1e-9..=1.0 + 1e-9).contains(&u) {
                return 0.0;
            }
            target = [
                w.a[0] + u * (w.b[0] - w.a[0]),
                w.a[1] + u * (w.b[1] - w.a[1]),
            ];
            self.way.push(target);
        }
        self.way.push(src.at);
        let mut factor = 1.0;
        if input.roofs.is_none() {
            for (k, leg) in self.way.windows(2).enumerate() {
                let wall = self.wall_at(k);
                if input.walls.segment_blocked(leg[0], leg[1], wall) {
                    return 0.0;
                }
            }
        } else {
            factor = self.over_roofs(input, src, length, least);
            if factor <= 0.0 {
                return 0.0;
            }
        }
        if input.trees.is_some() {
            let veg: f64 = (1..self.way.len())
                .map(|k| {
                    let (p, q) = (self.way[k - 1], self.way[k]);
                    vegetation_db(input, src, p, q, &mut self.crossings)
                })
                .sum();
            factor *= (-DB_TO_NEPER * veg).exp();
        }
        factor
    }

    /// The wall leg `k` of the way back ends at; the last leg ends at the source.
    fn wall_at(&self, k: usize) -> Option<u32> {
        let n = self.chain.len();
        (k < n).then(|| self.chain[n - 1 - k].wall)
    }

    /// The legs laid out into one vertical section, from the receiver to the source; 0 for less than `least`.
    fn over_roofs(&mut self, input: &NoiseInput, src: &Source, length: f64, least: f64) -> f64 {
        let Some(roofs) = &input.roofs else {
            return 0.0;
        };
        let top = |wall: u32| {
            roofs
                .tops
                .get(wall as usize)
                .copied()
                .unwrap_or(f64::INFINITY)
        };
        let ends = roofs.ends_back(self.way[0], src.at);
        // the ground only makes the way longer; fewer edges can still lower C3 (at most 3) or the limit (5 dB)
        let least_walls = if roofs.terrain.is_some() {
            least / 3.2
        } else {
            least
        };
        self.section.clear();
        self.ground.clear();
        self.passes.clear();
        let mut gone = 0.0;
        for k in 0..self.way.len() - 1 {
            let (p, q) = (self.way[k], self.way[k + 1]);
            let leg = dist(p, q);
            let eps = 1e-6 / leg.max(1e-6);
            let (first, last) = (
                k.checked_sub(1).and_then(|k| self.wall_at(k)),
                self.wall_at(k),
            );
            let before = self.section.len();
            input.walls.segment_hits(p, q, &mut self.hits);
            for &(t, id) in &self.hits {
                if t > eps && t < 1.0 - eps && Some(id) != first && Some(id) != last {
                    let z = top(id);
                    if !z.is_finite() {
                        return 0.0;
                    }
                    self.section.push([gone + t * leg, z]);
                }
            }
            gone += leg;
            if let Some(id) = last {
                self.passes.push([gone, top(id)]);
                // what stands on the way so far already takes too much: the long last leg need not be looked at
                if self.section.len() > before {
                    let so_far = section_factor(
                        input,
                        src.wavelength,
                        ends,
                        &self.section,
                        &[],
                        &self.passes,
                        length,
                    );
                    if so_far < least_walls {
                        return 0.0;
                    }
                }
            }
        }
        let factor = |ground: &[Pt]| {
            section_factor(
                input,
                src.wavelength,
                ends,
                &self.section,
                ground,
                &self.passes,
                length,
            )
        };
        let walls = factor(&[]);
        if roofs.terrain.is_none() || walls < least_walls {
            return walls;
        }
        let mut gone = 0.0;
        for leg in self.way.windows(2) {
            roofs.ground_profile(leg[0], leg[1], gone, &mut self.ground);
            gone += dist(leg[0], leg[1]);
        }
        factor(&self.ground)
    }
}

//! Receiver-grid noise model.
//!
//! For every receiver of a regular grid the sound energy from every point source is summed over the
//! propagation paths:
//!
//! * the direct path, when no wall blocks the line between source and receiver;
//! * reflections (image-source method), see `echoes`;
//! * diffraction around vertical edges: a convex corner of an obstacle outline that the source sees at
//!   the edge of the obstacle (a silhouette corner) sends sound into the obstacle's shadow, to the
//!   receivers that are hidden from the source but seen from the corner; along the shadowed side of
//!   the obstacle's convex hull the sound also goes on to the next corner and bends around it, which
//!   reaches the receivers right behind the obstacle.
//!
//! Level along a path of length `r` (metres): `L = L0 - 20 lg r - k r - A_veg - A_refl`, the same
//! distance law as the wave-front model of ObjectNat 3.5 and older (`L0` is the level at 1 m, `k` the air absorption in dB/m);
//! `A_veg` is a dB/m rate times the length of the path inside vegetation, `A_refl` the reflection
//! loss of the wall. A path around corners loses spreading and air absorption over its own length and the
//! barrier attenuation of ISO 9613-2 without ground, `A_dif = 10 lg(3 + 40 C3 δ / λ)` (Maekawa's
//! `10 lg(3 + 20 N)` for one edge, `C3 = 1`), where `δ` is how much longer the way through the corners
//! is than `d` and `λ` the wavelength; around two corners `e` metres apart
//! `C3 = (1 + (5 λ / e)²) / (1/3 + (5 λ / e)²)`. The attenuation is at most 20 dB around one corner and
//! 25 dB around two. Levels of all paths and sources add up as energies.
//!
//! With heights of the walls the sound of a hidden source also goes over the roofs: along the shortest
//! way over the tops of everything between source and receiver (the upper convex hull of the vertical
//! section), with the same barrier attenuation, `e` being the distance between the first and the last
//! edge of that way. The ways over and around obstacles together give no more than the open field: a kerb
//! does not make a place louder.
//!
//! On a terrain everything stands on the ground, and the ground itself is in the way where it rises above the
//! line of sight: it belongs to the same vertical section as the roofs, for every way (`ground_profile`).
//! Flat ground changes nothing. `ground_gain` multiplies the energy of every receiver by what the ground
//! reflects.

use std::sync::Arc;

use rayon::prelude::*;

use crate::echoes::add_echoes;
use crate::insolation::Terrain;
use crate::visibility::{disc_polygon, Grid, Obstacles, Pt, Scratch, Seg};

/// Regular receiver grid: receiver `(i, j)` sits at `(x0 + i * step, y0 + j * step)`.
#[derive(Clone, Copy, Debug)]
pub struct GridSpec {
    pub x0: f64,
    pub y0: f64,
    pub step: f64,
    pub nx: usize,
    pub ny: usize,
}

pub struct Source {
    pub at: Pt,
    pub level_db: f64,
    pub air_db_per_m: f64,
    pub veg_db_per_m: f64,
    pub max_dist: f64,
    /// Longest way with reflections, metres; ways around corners end there or at `max_dist`.
    pub reflection_reach: f64,
    /// Wavelength at the characteristic frequency, metres.
    pub wavelength: f64,
    /// Longest way around corners that can still be heard, metres; see `bend_reach`.
    pub bend_reach: f64,
    /// Which receivers this source is for.
    pub ring: Ring,
}

/// Receivers a source is for when a long street is heard as few large samples from afar and as many small ones
/// from close by: those at least `near` from it and closer than `upper.1` to the larger sample `upper.0` it is a
/// part of. `far` is the distance beyond which there are none.
#[derive(Clone, Copy, Debug)]
pub struct Ring {
    pub near: f64,
    pub far: f64,
    pub upper: Option<(Pt, f64)>,
    /// How many of the smallest samples the source stands for: what is too quiet to follow is so for each of them.
    pub count: f64,
}

impl Ring {
    pub const ALL: Ring = Ring {
        near: 0.0,
        far: f64::INFINITY,
        upper: None,
        count: 1.0,
    };
}

impl Source {
    /// Whether the source is for the receiver `r`, `length` metres away.
    #[inline]
    pub(crate) fn is_for(&self, r: Pt, length: f64) -> bool {
        length >= self.ring.near && self.ring.upper.is_none_or(|(at, near)| dist(at, r) < near)
    }

    /// Distance to the farthest receivers.
    fn range(&self) -> f64 {
        self.max_dist.min(self.ring.far)
    }
}

/// A vertical edge sound bends around: in plan, a convex corner of an obstacle outline or the end of
/// a wall line, with its neighbouring vertices.
#[derive(Clone, Copy, Debug)]
pub struct Corner {
    pub at: Pt,
    pub prev: Pt,
    pub next: Pt,
    /// A point just outside the corner, where what the corner sees is computed from.
    pub outside: Pt,
    /// The neighbouring corners on the convex hull of the obstacle (on the `prev` and the `next` side),
    /// for the way around two corners.
    pub links: [Option<u32>; 2],
}

/// `10^(-x/10)` for an attenuation of `x` dB per metre over `m` metres, as `exp(-K x m)`.
pub(crate) const DB_TO_NEPER: f64 = std::f64::consts::LN_10 / 10.0;
/// Diffraction takes at least `10 lg 3` dB (Maekawa, at the shadow boundary) ...
const SHADOW_BOUNDARY_FACTOR: f64 = 1.0 / 3.0;
/// Share of the energy at a receiver below which the ways over roofs are not looked at (0.004 dB).
pub(crate) const NEGLIGIBLE: f64 = 1e-3;
/// ... and at most 20 dB around one edge and 25 dB around two (ISO 9613-2).
const MIN_DIFFRACTION_FACTOR: f64 = 0.01;
const MIN_DOUBLE_DIFFRACTION_FACTOR: f64 = 0.003_162_277_660_168_379_5;
/// A wall reflects what meets it this far below its top or lower, metres.
const GRAZING: f64 = 0.1;

/// Heights for the way over the roofs, metres.
pub struct Roofs<'a> {
    /// Height of the top of every wall (same order as the walls of `walls`), above the same zero as the terrain;
    /// infinite for walls without a height.
    pub tops: &'a [f64],
    /// Heights of sources and receivers above the ground.
    pub source_z: f64,
    pub receiver_z: f64,
    /// Heights of the ground, without missing data; `None` for flat ground at 0.
    pub terrain: Option<&'a Terrain>,
}

/// The two ends of a vertical section: heights of the sound and of the ground below it.
#[derive(Clone, Copy)]
pub(crate) struct Ends {
    z: (f64, f64),
    ground: (f64, f64),
}

impl Roofs<'_> {
    fn ground(&self, p: Pt) -> f64 {
        self.terrain.map_or(0.0, |t| t.nearest(p[0], p[1]))
    }

    pub(crate) fn ends(&self, source: Pt, r: Pt) -> Ends {
        let ground = (self.ground(source), self.ground(r));
        Ends {
            z: (ground.0 + self.source_z, ground.1 + self.receiver_z),
            ground,
        }
    }

    pub(crate) fn ends_back(&self, r: Pt, source: Pt) -> Ends {
        let e = self.ends(source, r);
        Ends {
            z: (e.z.1, e.z.0),
            ground: (e.ground.1, e.ground.0),
        }
    }

    /// Adds the ground between `p` and `q` to a section that has gone `gone` metres before `p`.
    pub(crate) fn ground_profile(&self, p: Pt, q: Pt, gone: f64, out: &mut Vec<Pt>) {
        let Some(t) = self.terrain else {
            return;
        };
        let length = dist(p, q);
        let n = (length / t.sx.min(t.sy)).ceil() as usize;
        for k in 1..n {
            let u = k as f64 / n as f64;
            let z = t.nearest(p[0] + u * (q[0] - p[0]), p[1] + u * (q[1] - p[1]));
            out.push([gone + u * length, z]);
        }
    }
}

pub struct NoiseInput<'a> {
    pub walls: &'a Obstacles,
    /// Reflection loss per wall, in dB (same order as the walls of `walls`).
    pub wall_loss_db: &'a [f64],
    /// Vegetation boundaries (rings of non-overlapping polygons), if any.
    pub trees: Option<&'a Obstacles>,
    pub sources: &'a [Source],
    pub grid: GridSpec,
    /// `true` for receivers to compute (`nx * ny`, row-major by `j`).
    pub active: &'a [bool],
    /// Largest number of reflections on one way; 0 for none.
    pub reflection_n: usize,
    /// Only walls closer than this to the source or to the receiver reflect (metres).
    pub reflection_max_dist: f64,
    /// Edges sound bends around; empty for no diffraction.
    pub corners: &'a [Corner],
    /// Paths quieter than this energy (`10^(floor_db/10)`) are skipped.
    pub floor_energy: f64,
    /// Receivers whose total cannot reach this energy are left out (0 there); 0 computes all.
    pub needed_energy: f64,
    /// Heights of the walls, for sound over the roofs; `None` for walls of any height.
    pub roofs: Option<Roofs<'a>>,
    /// Factor of the energy at every receiver for the sound the ground reflects (1: no ground, 2: hard).
    pub ground_gain: f64,
}

/// Monotonic stand-in for the angle of `d` in [0, 4): cheaper than `atan2`, same order.
#[inline]
fn pseudo_angle(d: Pt) -> f64 {
    let p = d[0] / (d[0].abs() + d[1].abs());
    if d[1] < 0.0 {
        3.0 + p
    } else {
        1.0 - p
    }
}

/// A visibility polygon, star-shaped around its source: point-in test by angular binary search.
struct Star {
    center: Pt,
    angles: Vec<f64>,
    verts: Vec<Pt>,
}

impl Star {
    fn new(center: Pt, ring: Vec<Pt>) -> Option<Star> {
        if ring.len() < 3 {
            return None;
        }
        let raw: Vec<f64> = ring.iter().map(|v| pseudo_angle(sub(*v, center))).collect();
        let start = (0..raw.len())
            .min_by(|&a, &b| {
                raw[a]
                    .partial_cmp(&raw[b])
                    .unwrap_or(std::cmp::Ordering::Equal)
            })
            .unwrap_or(0);
        let n = ring.len();
        let mut angles = Vec::with_capacity(n);
        let mut verts = Vec::with_capacity(n);
        let mut prev = raw[start];
        for k in 0..n {
            let i = (start + k) % n;
            let mut a = raw[i];
            // unwrap against the previous vertex: a radial edge at the starting angle closes the
            // ring with a vertex whose angle equals the first one and must come after it
            while a < prev - 2.0 {
                a += 4.0;
            }
            angles.push(a);
            verts.push(ring[i]);
            prev = a;
        }
        Some(Star {
            center,
            angles,
            verts,
        })
    }

    fn contains(&self, p: Pt) -> bool {
        let d = sub(p, self.center);
        if d[0] == 0.0 && d[1] == 0.0 {
            return true;
        }
        let mut a = pseudo_angle(d);
        if a < self.angles[0] {
            a += 4.0;
        }
        let n = self.verts.len();
        let k = self.angles.partition_point(|&x| x <= a).max(1) - 1;
        let (v0, v1) = (
            self.verts[k],
            self.verts[if k + 1 == n { 0 } else { k + 1 }],
        );
        let e = sub(v1, v0);
        let offset = sub(p, v0);
        let side = cross(e, offset);
        if side >= 0.0 {
            return true;
        }
        // L1 lengths bound the tolerance; only grazing rays need the exact lengths.
        let upper = (e[0].abs() + e[1].abs()) * (offset[0].abs() + offset[1].abs());
        side >= -1.000_000_001e-9 * upper.max(1e-12)
            && side >= -1e-9 * (e[0].hypot(e[1]) * offset[0].hypot(offset[1])).max(1e-12)
    }
}

#[inline]
fn sub(p: Pt, q: Pt) -> Pt {
    [p[0] - q[0], p[1] - q[1]]
}

#[inline]
fn cross(p: Pt, q: Pt) -> f64 {
    p[0] * q[1] - p[1] * q[0]
}

#[inline]
fn dot(p: Pt, q: Pt) -> f64 {
    p[0] * q[0] + p[1] * q[1]
}

#[inline]
pub(crate) fn dist(p: Pt, q: Pt) -> f64 {
    (p[0] - q[0]).hypot(p[1] - q[1])
}

pub(crate) fn point_segment_dist(p: Pt, a: Pt, b: Pt) -> f64 {
    let ab = sub(b, a);
    let len2 = ab[0] * ab[0] + ab[1] * ab[1];
    let t = if len2 > 0.0 {
        ((p[0] - a[0]) * ab[0] + (p[1] - a[1]) * ab[1]) / len2
    } else {
        0.0
    };
    let t = t.clamp(0.0, 1.0);
    dist(p, [a[0] + t * ab[0], a[1] + t * ab[1]])
}

/// How long a way around corners may be before less than `floor` of its energy is left: it loses spreading and air
/// absorption over its length and at least the attenuation at the shadow boundary.
pub fn bend_reach(level_db: f64, air_db_per_m: f64, floor: f64) -> f64 {
    let left = 10f64.powf(level_db / 10.0) * SHADOW_BOUNDARY_FACTOR / floor;
    if left.is_nan() || left.is_infinite() {
        return f64::INFINITY;
    }
    let (mut low, mut high) = (0.0, left.sqrt().max(1.0));
    for _ in 0..60 {
        let d = 0.5 * (low + high);
        if left / (d * d) * (-DB_TO_NEPER * air_db_per_m * d).exp() > 1.0 {
            low = d;
        } else {
            high = d;
        }
    }
    // the view from a corner is a polygon a little inside its circle
    1.01 * high
}

/// How much longer than the distance to the farthest receivers a way around corners may be: a factor and metres.
const DETOUR: f64 = 1.2;
const DETOUR_M: f64 = 50.0;

/// Reach of the diffraction paths of a source.
#[inline]
fn secondary_reach(src: &Source) -> f64 {
    src.reflection_reach
        .min(src.max_dist)
        .min(src.bend_reach)
        .min(DETOUR * src.ring.far + DETOUR_M)
}

/// How the sound of an emitter gets to a receiver.
enum Path {
    /// Straight from the source, where it is visible (`None`: everywhere within reach).
    Direct(Option<Arc<Star>>),
    /// Bent around a corner into the shadow of its obstacle.
    Diffraction(Box<Edge>),
    /// Over the roofs, to the receivers the source does not see in plan.
    Roofs(Arc<Star>),
}

/// The corner a diffracted path reaches its receivers from, as one source sees it.
struct Edge {
    corner_id: usize,
    corner: Pt,
    /// Where the last leg to the corner comes from: the source, or the first corner of two.
    from: Pt,
    /// The way from the source to the corner: length and vegetation loss (dB).
    to_corner: f64,
    veg_db: f64,
    /// Side of the line `from` -> corner the obstacle lies on (sign of the cross product): the
    /// diffracted path bends towards it.
    side: f64,
    /// `C3` of the attenuation and its least factor (the largest attenuation).
    c3: f64,
    min_factor: f64,
    /// Visibility of the last corner and, around two corners, of the first.
    corner_star: Arc<Star>,
    first_star: Option<(usize, Arc<Star>)>,
    /// The ground on the way from the source to the corner.
    ground: Vec<Pt>,
}

/// Something that sends sound into a region: a source or a diffracting corner.
struct Emitter {
    source: usize,
    /// Source power `10^(L0/10)`.
    power: f64,
    /// The source, where the path length is measured from.
    origin: Pt,
    path: Path,
    bbox: [f64; 4],
}

struct PathScratch {
    crossings: Vec<f64>,
    ground: Vec<Pt>,
    corner_seen: Vec<u32>,
    stamp: u32,
}

impl PathScratch {
    fn next_receiver(&mut self) {
        self.stamp = self.stamp.wrapping_add(2);
        if self.stamp == 0 {
            self.corner_seen.fill(0);
            self.stamp = 2;
        }
    }

    fn sees_corner(&mut self, id: usize, star: &Star, r: Pt) -> bool {
        let cached = &mut self.corner_seen[id];
        if *cached & !1 != self.stamp {
            *cached = self.stamp | u32::from(star.contains(r));
        }
        *cached & 1 == 1
    }
}

struct FreePath {
    length: f64,
    energy: f64,
    visible: Option<bool>,
}

impl FreePath {
    fn visible(&mut self, star: Option<&Star>, r: Pt) -> bool {
        *self
            .visible
            .get_or_insert_with(|| star.is_none_or(|s| s.contains(r)))
    }
}

/// The direct path of one source, its visibility polygon and the corners it sees at
/// the edges of obstacles.
struct SourcePaths {
    emitters: Vec<Emitter>,
    sights: Vec<Sight>,
}

/// A corner that a source sees at the edge of an obstacle, or the next corner of that obstacle along
/// the shadowed side of its convex hull.
struct Sight {
    corner: usize,
    /// For the next corner: the corner the source sees.
    first: Option<usize>,
    /// Where the last leg to the corner comes from: the source, or the first corner.
    from: Pt,
    to_corner: f64,
    side: f64,
}

/// Receivers along the side of a tile ...
const TILE: usize = 32;
/// ... and its largest side, metres: on coarse grids the emitters of a large tile are far from most of its receivers.
const TILE_M: f64 = 200.0;

/// Determines which extent cells can reach the required open-field energy.
/// Returns 2 where the original sum is needed to resolve rounding at the threshold.
pub(crate) fn audible_cells(
    xy: &[Pt],
    levels: &[f64],
    air: &[f64],
    lower: &[Pt],
    upper: &[Pt],
    needed: f64,
) -> Vec<u8> {
    // Keep extreme and non-finite values on the original numerical path.
    if !(1e-100..=1e100).contains(&needed)
        || !levels.iter().all(|l| (-1000.0..=1000.0).contains(l))
        || !air.iter().all(|a| a.is_finite() && *a >= 0.0)
        || !xy
            .iter()
            .chain(lower)
            .chain(upper)
            .flatten()
            .all(|x| x.abs() <= 1e14)
    {
        return vec![2; lower.len()];
    }
    let sources: Vec<_> = xy
        .iter()
        .zip(levels)
        .zip(air)
        .map(|((&p, &level), &air)| (p, 10f64.powf(level / 10.0), -DB_TO_NEPER * air))
        .collect();
    // Allow for the sum of roundoff from the distance, exponent and each addition.
    let roundoff = 1e-9 + 4.0 * sources.len() as f64 * f64::EPSILON;
    let (quiet, loud) = (needed * (1.0 - roundoff), needed * (1.0 + roundoff));
    lower
        .par_iter()
        .zip(upper)
        .map(|(&lo, &hi)| {
            let mut energy = 0.0;
            for &(p, power, air) in &sources {
                let x = p[0].clamp(lo[0], hi[0]) - p[0];
                let y = p[1].clamp(lo[1], hi[1]) - p[1];
                let d2 = (x * x + y * y).max(1.0);
                energy += power * (air * d2.sqrt()).exp() / d2;
                if energy > loud {
                    return 1;
                }
            }
            if energy < quiet {
                0
            } else {
                2
            }
        })
        .collect()
}

/// Energy (sum of `10^(L/10)`) per receiver; 0 where nothing arrives.
pub fn receiver_energy(input: &NoiseInput) -> Vec<f64> {
    let g = input.grid;
    let source_inside = vegetation_starts(input, input.sources.par_iter().map(|src| src.at));
    let corner_inside = vegetation_starts(input, input.corners.par_iter().map(|corner| corner.at));
    let emitters = build_emitters(input, &source_inside);

    // register emitters in receiver tiles
    let tile = ((TILE_M / g.step) as usize).clamp(4, TILE);
    let ntx = g.nx.div_ceil(tile);
    let nty = g.ny.div_ceil(tile);
    let mut tiles: Vec<Vec<u32>> = vec![Vec::new(); ntx * nty];
    for (k, e) in emitters.iter().enumerate() {
        let i0 = (((e.bbox[0] - g.x0) / g.step).floor().max(0.0) as usize) / tile;
        let j0 = (((e.bbox[1] - g.y0) / g.step).floor().max(0.0) as usize) / tile;
        let i1 = ((((e.bbox[2] - g.x0) / g.step).ceil().max(0.0) as usize) / tile)
            .min(ntx.saturating_sub(1));
        let j1 = ((((e.bbox[3] - g.y0) / g.step).ceil().max(0.0) as usize) / tile)
            .min(nty.saturating_sub(1));
        if e.bbox[2] < g.x0 || e.bbox[3] < g.y0 || i0 >= ntx || j0 >= nty {
            continue;
        }
        let ring = input.sources[e.source].ring;
        for tj in j0..=j1 {
            for ti in i0..=i1 {
                if ring.far.is_finite() || ring.near > 0.0 {
                    // the same answer for all the emitters of a source
                    let (near, far) = tile_distances(&g, tile, [ti, tj], e.origin);
                    if near > ring.far || far < ring.near {
                        continue;
                    }
                }
                tiles[tj * ntx + ti].push(k as u32);
            }
        }
    }
    let direct: Vec<Vec<u32>> = tiles
        .iter()
        .map(|ids| {
            ids.iter()
                .copied()
                .filter(|&k| matches!(emitters[k as usize].path, Path::Direct(_)))
                .collect()
        })
        .collect();

    let lowest = input.roofs.as_ref().map_or(0.0, |r| {
        r.tops.iter().copied().fold(f64::INFINITY, f64::min)
    });
    let needed = input.needed_energy / input.ground_gain;
    let tile_results: Vec<Vec<(usize, f64)>> = (0..ntx * nty)
        .into_par_iter()
        .filter(|&t| {
            let (i, j) = (t % ntx * tile, t / ntx * tile);
            let low = [g.x0 + i as f64 * g.step, g.y0 + j as f64 * g.step];
            let size = (tile - 1) as f64 * g.step;
            let near = |p: Pt| {
                [
                    p[0].clamp(low[0], low[0] + size),
                    p[1].clamp(low[1], low[1] + size),
                ]
            };
            !tiles[t].is_empty() && open_total(input, &emitters, &direct[t], near) >= needed
        })
        .map_init(
            || {
                (
                    PathScratch {
                        crossings: Vec::new(),
                        ground: Vec::new(),
                        corner_seen: vec![0; input.corners.len()],
                        stamp: 0,
                    },
                    Vec::<FreePath>::new(),
                    Vec::new(),
                    input.roofs.as_ref().map(|_| Shared::new()),
                )
            },
            |(scratch, free, later, shared), t| {
                let (ti, tj) = (t % ntx, t / ntx);
                let mut out = Vec::new();
                for j in tj * tile..((tj + 1) * tile).min(g.ny) {
                    for i in ti * tile..((ti + 1) * tile).min(g.nx) {
                        let idx = j * g.nx + i;
                        if !input.active[idx] {
                            continue;
                        }
                        let r = [g.x0 + i as f64 * g.step, g.y0 + j as f64 * g.step];
                        free.clear();
                        let mut most = 0.0;
                        for &k in &direct[t] {
                            let emitter = &emitters[k as usize];
                            let mut length = dist(emitter.origin, r);
                            let mut energy = 0.0;
                            if input.sources[emitter.source].is_for(r, length) {
                                energy = open_energy(input, emitter, length);
                            } else {
                                length = f64::INFINITY;
                            }
                            most += energy;
                            free.push(FreePath {
                                length,
                                energy,
                                visible: None,
                            });
                        }
                        let most = most * (1 + input.reflection_n) as f64;
                        if most < needed {
                            continue;
                        }
                        // what the reflections may bring in addition
                        let more =
                            most * input.reflection_n as f64 / (1 + input.reflection_n) as f64;
                        let mut energy = 0.0;
                        later.clear();
                        scratch.next_receiver();
                        // what comes around corners, per source (its emitters are in a row)
                        let mut around = (usize::MAX, 0.0);
                        let mut next = free.iter_mut();
                        let mut path = None;
                        let mut source_star = None;
                        for &k in &tiles[t] {
                            let emitter = &emitters[k as usize];
                            if let Path::Direct(star) = &emitter.path {
                                path = next.next();
                                source_star = star.as_deref();
                            }
                            // The direct emitter covers all the tiles of its secondary paths.
                            let path = path.as_deref_mut().expect("source's direct path");
                            if let Path::Roofs(star) = &emitter.path {
                                if path.length <= input.sources[emitter.source].max_dist
                                    && !path.visible(Some(star), r)
                                {
                                    around = (emitter.source, 0.0);
                                    later.push(Later {
                                        emitter: k,
                                        most: path.energy,
                                        around: 0.0,
                                    });
                                }
                                continue;
                            }
                            let e = path_energy(
                                input,
                                emitter,
                                r,
                                path,
                                source_star,
                                &source_inside,
                                &corner_inside,
                                scratch,
                            );
                            if matches!(emitter.path, Path::Diffraction(_))
                                && around.0 == emitter.source
                            {
                                around.1 += e;
                                if let Some(own) = later.last_mut() {
                                    own.around = around.1;
                                }
                            } else {
                                energy += e;
                            }
                        }
                        if let Some(shared) = shared {
                            shared.next_receiver();
                            energy += over_the_roofs(
                                input,
                                &emitters,
                                later,
                                shared,
                                energy,
                                needed - more,
                                lowest,
                                r,
                                &mut scratch.crossings,
                                &source_inside,
                            );
                        }
                        out.push((idx, energy));
                    }
                }
                out
            },
        )
        .collect();

    // the reflections need the memory
    drop((emitters, tiles, direct));

    let mut energy = vec![0.0; g.nx * g.ny];
    let mut wanted = vec![false; g.nx * g.ny];
    for (idx, e) in tile_results.into_iter().flatten() {
        energy[idx] = e;
        wanted[idx] = true;
    }
    add_echoes(input, &wanted, &mut energy);
    for e in &mut energy {
        *e *= input.ground_gain;
    }
    energy
}

/// Distances from `p` to the nearest and to the farthest receiver a tile may have.
fn tile_distances(g: &GridSpec, tile: usize, at: [usize; 2], p: Pt) -> (f64, f64) {
    let size = (tile - 1) as f64 * g.step;
    let low = [
        g.x0 + (at[0] * tile) as f64 * g.step,
        g.y0 + (at[1] * tile) as f64 * g.step,
    ];
    let gap = |k: usize| (low[k] - p[k]).max(p[k] - low[k] - size).max(0.0);
    let span = |k: usize| (p[k] - low[k]).abs().max((low[k] + size - p[k]).abs());
    (gap(0).hypot(gap(1)), span(0).hypot(span(1)))
}

/// Numbers of active receivers in all rows and columns before `(i, j)`, to see quickly whether a box has any.
struct Counts {
    grid: GridSpec,
    before: Vec<u32>,
}

impl Counts {
    fn new(input: &NoiseInput) -> Counts {
        let g = input.grid;
        let mut before = vec![0u32; (g.nx + 1) * (g.ny + 1)];
        for j in 0..g.ny {
            let mut row = 0;
            for i in 0..g.nx {
                row += u32::from(input.active[j * g.nx + i]);
                before[(j + 1) * (g.nx + 1) + i + 1] = before[j * (g.nx + 1) + i + 1] + row;
            }
        }
        Counts { grid: g, before }
    }

    /// Whether any active receiver lies in the box, or less than a step outside it.
    fn any_in(&self, b: [f64; 4]) -> bool {
        let g = self.grid;
        let from = |v: f64, n: usize| ((v / g.step).floor().max(0.0) as usize).min(n);
        let to = |v: f64, n: usize| ((v / g.step).ceil() + 1.0).clamp(0.0, n as f64) as usize;
        let (i0, j0) = (from(b[0] - g.x0, g.nx), from(b[1] - g.y0, g.ny));
        let (i1, j1) = (to(b[2] - g.x0, g.nx), to(b[3] - g.y0, g.ny));
        let at = |i: usize, j: usize| u64::from(self.before[j * (g.nx + 1) + i]);
        i0 < i1 && j0 < j1 && at(i1, j1) + at(i0, j0) > at(i0, j1) + at(i1, j0)
    }
}

fn build_emitters(input: &NoiseInput, source_inside: &[bool]) -> Vec<Emitter> {
    let counts = Counts::new(input);
    let corner_index = corner_grid(input.corners);
    // 1. per source: the direct path and the corners at the edges of what it sees
    let per_source: Vec<SourcePaths> = input
        .sources
        .par_iter()
        .enumerate()
        .map_init(Scratch::default, |sc, (s, src)| {
            source_paths(input, corner_index.as_ref(), s, src, sc)
        })
        .collect();

    // 2. what every corner in use sees, once for all the sources that see it
    let mut radius = vec![0.0f64; input.corners.len()];
    for (src, paths) in input.sources.iter().zip(&per_source) {
        for sight in &paths.sights {
            radius[sight.corner] = radius[sight.corner].max(secondary_reach(src) - sight.to_corner);
        }
    }
    let corner_stars: Vec<Option<Arc<Star>>> = radius
        .par_iter()
        .enumerate()
        .map_init(Scratch::default, |sc, (c, &r)| {
            if r <= 0.0 {
                return None;
            }
            let o = input.corners[c].outside;
            let ring = input
                .walls
                .visible_runs(o, r, 64, sc)
                .map_or_else(|| disc_polygon(o, r, 64), |runs| runs.ring(r));
            Star::new(o, ring).map(Arc::new)
        })
        .collect();

    // 3. one diffraction emitter per source and corner
    let per_source: Vec<Vec<Emitter>> = per_source
        .into_par_iter()
        .enumerate()
        .map_init(Vec::new, |crossings, (s, paths)| {
            let mut out = paths.emitters;
            for sight in &paths.sights {
                out.extend(diffraction_emitter(
                    input,
                    s,
                    sight,
                    &corner_stars,
                    &counts,
                    crossings,
                    source_inside[s],
                ));
            }
            out.shrink_to_fit();
            out
        })
        .collect();
    let mut emitters = Vec::with_capacity(per_source.iter().map(Vec::len).sum());
    emitters.extend(per_source.into_iter().flatten());
    emitters
}

fn source_paths(
    input: &NoiseInput,
    corner_index: Option<&Grid>,
    s: usize,
    src: &Source,
    sc: &mut Scratch,
) -> SourcePaths {
    let r = src.range();
    let sight = r.max(secondary_reach(src));
    let runs = if sight > 0.0 {
        input.walls.visible_runs(src.at, sight, 64, sc)
    } else {
        None
    };
    let star = runs
        .as_ref()
        .and_then(|runs| Star::new(src.at, runs.ring(sight)))
        .map(Arc::new);
    let power = 10f64.powf(src.level_db / 10.0);
    let mut out = vec![Emitter {
        source: s,
        power,
        origin: src.at,
        path: Path::Direct(star.clone()),
        bbox: [src.at[0] - r, src.at[1] - r, src.at[0] + r, src.at[1] + r],
    }];
    if let (Some(star), Some(_)) = (&star, &input.roofs) {
        out.push(Emitter {
            source: s,
            power,
            origin: src.at,
            path: Path::Roofs(star.clone()),
            bbox: [src.at[0] - r, src.at[1] - r, src.at[0] + r, src.at[1] + r],
        });
    }
    let sights = match (&star, corner_index) {
        (Some(star), Some(index)) => edge_sights(input, index, src, star),
        _ => Vec::new(),
    };
    SourcePaths {
        emitters: out,
        sights,
    }
}

/// Uniform grid over the corners (as zero-length segments), to find the corners near a source.
fn corner_grid(corners: &[Corner]) -> Option<Grid> {
    if corners.is_empty() {
        return None;
    }
    let segs: Vec<Seg> = corners.iter().map(|c| Seg { a: c.at, b: c.at }).collect();
    let mut bbox = [
        f64::INFINITY,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::NEG_INFINITY,
    ];
    for c in corners {
        bbox = [
            bbox[0].min(c.at[0]),
            bbox[1].min(c.at[1]),
            bbox[2].max(c.at[0]),
            bbox[3].max(c.at[1]),
        ];
    }
    let cells = ((corners.len() as f64).sqrt().ceil() as usize).clamp(1, 1024);
    Some(Grid::build(&segs, bbox, cells))
}

/// Corners that a source sees at the edges of obstacles (silhouette corners), within the reach of its
/// diffracted paths.
fn edge_sights(input: &NoiseInput, index: &Grid, src: &Source, star: &Star) -> Vec<Sight> {
    let reach = secondary_reach(src);
    let mut sights = Vec::new();
    let around = [
        src.at[0] - reach,
        src.at[1] - reach,
        src.at[0] + reach,
        src.at[1] + reach,
    ];
    index.query_box(around, |id| {
        let c = &input.corners[id as usize];
        let to_corner = dist(src.at, c.at);
        if to_corner >= reach || to_corner < 1e-6 {
            return;
        }
        let u = sub(c.at, src.at);
        let (side_prev, side_next) = (cross(u, sub(c.prev, c.at)), cross(u, sub(c.next, c.at)));
        // both neighbours on one side of the line of sight: it grazes the obstacle instead of entering it
        if side_prev * side_next <= 0.0 || !star.contains(c.outside) {
            return;
        }
        sights.push(Sight {
            corner: id as usize,
            first: None,
            from: src.at,
            to_corner,
            side: side_prev.signum(),
        });
        // on the convex hull, the side going on into the shadow is the one closer to straight ahead
        let ahead = |link: Option<u32>| {
            link.map(|k| {
                let d = sub(input.corners[k as usize].at, c.at);
                dot(u, d) / d[0].hypot(d[1])
            })
        };
        let link = match (ahead(c.links[0]), ahead(c.links[1])) {
            (Some(a), Some(b)) if a < b => c.links[1],
            (Some(_), _) => c.links[0],
            _ => c.links[1],
        };
        let Some(k) = link else { return };
        let next = &input.corners[k as usize];
        let face = dist(c.at, next.at);
        // around the next corner the path bends towards the hull corner after it
        let Some(&after) = next.links.iter().flatten().find(|&&j| j != id) else {
            return;
        };
        let side = cross(
            sub(next.at, c.at),
            sub(input.corners[after as usize].at, next.at),
        );
        if face > 1e-6 && to_corner + face < reach && side != 0.0 && !star.contains(next.outside) {
            sights.push(Sight {
                corner: k as usize,
                first: Some(id as usize),
                from: c.at,
                to_corner: to_corner + face,
                side: side.signum(),
            });
        }
    });
    sights
}

/// The diffraction emitter of a source at a corner; `None` when the corner sees nothing on the shadow
/// side.
fn diffraction_emitter(
    input: &NoiseInput,
    s: usize,
    sight: &Sight,
    corner_stars: &[Option<Arc<Star>>],
    counts: &Counts,
    crossings: &mut Vec<f64>,
    inside: bool,
) -> Option<Emitter> {
    let src = &input.sources[s];
    let corner = input.corners[sight.corner].at;
    let corner_star = corner_stars[sight.corner].as_ref()?;
    let (c3, min_factor, first_star, veg_to) = match sight.first {
        None => (1.0, MIN_DIFFRACTION_FACTOR, None, corner),
        Some(k) => {
            // ISO 9613-2's C3 for a thick barrier whose two edges are `face` metres apart
            let face = dist(sight.from, corner);
            let q = (5.0 * src.wavelength / face).powi(2);
            let first = corner_stars[k].as_ref()?;
            let c3 = (1.0 + q) / (1.0 / 3.0 + q);
            (
                c3,
                MIN_DOUBLE_DIFFRACTION_FACTOR,
                Some((k, Arc::clone(first))),
                sight.from,
            )
        }
    };
    let u = sub(corner, sight.from);
    let shadow_side = |p: Pt| cross(u, sub(p, corner)) * sight.side > 0.0;
    // bounding box of what the corner sees on the shadow side; the edges that cross the line of
    // sight keep both ends, so the far crossing is inside
    let verts = &corner_star.verts;
    let mut bbox = [corner[0], corner[1], corner[0], corner[1]];
    let mut any = false;
    for k in 0..verts.len() {
        let (p, q) = (verts[k], verts[(k + 1) % verts.len()]);
        if shadow_side(p) || shadow_side(q) {
            for v in [p, q] {
                bbox = [
                    bbox[0].min(v[0]),
                    bbox[1].min(v[1]),
                    bbox[2].max(v[0]),
                    bbox[3].max(v[1]),
                ];
            }
            any = true;
        }
    }
    if !any {
        return None;
    }
    let mut ground = Vec::new();
    if let Some(roofs) = &input.roofs {
        let face = dist(sight.from, corner);
        if sight.first.is_some() {
            roofs.ground_profile(src.at, sight.from, 0.0, &mut ground);
        }
        roofs.ground_profile(sight.from, corner, sight.to_corner - face, &mut ground);
    }
    let reach = secondary_reach(src).min(src.ring.far);
    let bbox = [
        bbox[0].max(src.at[0] - reach),
        bbox[1].max(src.at[1] - reach),
        bbox[2].min(src.at[0] + reach),
        bbox[3].min(src.at[1] + reach),
    ];
    let farthest = |k: usize| {
        (src.at[k] - bbox[k])
            .abs()
            .max((bbox[k + 2] - src.at[k]).abs())
    };
    if farthest(0).hypot(farthest(1)) < src.ring.near || !counts.any_in(bbox) {
        return None;
    }
    Some(Emitter {
        source: s,
        power: 10f64.powf(src.level_db / 10.0),
        origin: src.at,
        path: Path::Diffraction(Box::new(Edge {
            corner_id: sight.corner,
            corner,
            from: sight.from,
            to_corner: sight.to_corner,
            veg_db: vegetation_from(input, src, src.at, veg_to, inside, crossings),
            side: sight.side,
            c3,
            min_factor,
            corner_star: Arc::clone(corner_star),
            first_star,
            ground,
        })),
        bbox,
    })
}

/// A way over the roofs to one receiver, looked at after all the others.
struct Later {
    emitter: u32,
    /// What would come over open ground: the ways over and around obstacles together give no more.
    most: f64,
    /// What comes around the corners from the same source.
    around: f64,
}

/// Attenuations over the roofs found for one receiver, by direction and distance of the source. A street is many
/// samples, and far from it their ways over the roofs hardly differ.
struct Shared {
    /// Receiver the entry belongs to, its source and the attenuation as a factor.
    slots: Vec<(u32, u32, f64)>,
    receiver: u32,
}

struct Slot<'a> {
    entry: &'a mut (u32, u32, f64),
    receiver: u32,
}

impl Shared {
    /// Steps of 1 degree and of 3 % of the distance: with 6000 samples of streets the levels differ from
    /// separate ways by 0.003 dB on average, in single places by up to 0.8 dB.
    const DIRECTIONS: usize = 360;
    const DISTANCES: usize = 320;
    const PER_LOG: f64 = 35.0;

    fn new() -> Self {
        Self {
            slots: vec![(0, 0, 0.0); Self::DIRECTIONS * Self::DISTANCES],
            receiver: 0,
        }
    }

    fn next_receiver(&mut self) {
        self.receiver += 1;
    }

    fn place(&mut self, source: Pt, r: Pt) -> Slot<'_> {
        let d = sub(source, r);
        let turn = d[1].atan2(d[0]) / std::f64::consts::TAU + 0.5;
        let i = ((turn * Self::DIRECTIONS as f64) as usize).min(Self::DIRECTIONS - 1);
        let j = ((dist(source, r).max(1.0).ln() * Self::PER_LOG) as usize).min(Self::DISTANCES - 1);
        Slot {
            entry: &mut self.slots[i * Self::DISTANCES + j],
            receiver: self.receiver,
        }
    }
}

impl Slot<'_> {
    fn found(&self, input: &NoiseInput, source: usize) -> Option<f64> {
        let (receiver, other, factor) = *self.entry;
        let (a, b) = (&input.sources[source], &input.sources[other as usize]);
        (receiver == self.receiver
            && a.wavelength == b.wavelength
            && a.veg_db_per_m == b.veg_db_per_m)
            .then_some(factor)
    }

    fn keep(self, source: usize, factor: f64) {
        *self.entry = (self.receiver, source as u32, factor);
    }
}

/// Energy of the ways over the roofs and around the corners. The ways over the roofs are the costly part, so
/// they are looked at from the loudest on, and no further than they can matter: not when the receiver cannot
/// reach the energy asked for any more, nor when all that are left bring less than `NEGLIGIBLE` of the total.
#[allow(clippy::too_many_arguments)]
fn over_the_roofs(
    input: &NoiseInput,
    emitters: &[Emitter],
    ways: &mut [Later],
    shared: &mut Shared,
    before: f64,
    needed: f64,
    lowest: f64,
    r: Pt,
    crossings: &mut Vec<f64>,
    source_inside: &[bool],
) -> f64 {
    if ways.is_empty() {
        return 0.0;
    }
    let mut energy = 0.0;
    let mut left = 0.0;
    for w in ways.iter_mut() {
        let e = &emitters[w.emitter as usize];
        let around = w.around.min(w.most);
        energy += around;
        // from here on `most` is what can still come over the roofs
        w.most = (w.most - around).min(w.most * roof_bound(input, e, r, lowest));
        left += w.most;
    }
    ways.sort_unstable_by(|a, b| b.most.total_cmp(&a.most));
    for w in ways.iter() {
        let total = before + energy;
        if total + left * (1.0 + 1e-9) < needed || left < NEGLIGIBLE * total {
            break;
        }
        left -= w.most;
        let e = &emitters[w.emitter as usize];
        let src = &input.sources[e.source];
        let floor = input.floor_energy * src.ring.count;
        if w.most < floor {
            continue;
        }
        let open = open_field(input, e, r);
        // samples of a street seen in nearly the same direction from nearly the same distance share a way
        let slot = shared.place(e.origin, r);
        if let Some(k) = slot.found(input, e.source) {
            energy += (open * k).min(w.most);
            continue;
        }
        let mut factor = roof_factor(input, src, r);
        let veg = if open * factor < floor {
            0.0
        } else {
            vegetation_from(input, src, src.at, r, source_inside[e.source], crossings)
        };
        if veg > 0.0 {
            factor *= (-DB_TO_NEPER * veg).exp();
        }
        slot.keep(e.source, factor);
        energy += (open * factor).min(w.most);
    }
    energy
}

/// The most `roof_factor` can be when no wall is lower than `lowest`: the shortest way that rises to this
/// height somewhere.
fn roof_bound(input: &NoiseInput, e: &Emitter, r: Pt, lowest: f64) -> f64 {
    let Some(roofs) = &input.roofs else {
        return 0.0;
    };
    let length = dist(e.origin, r);
    let (zs, zr) = roofs.ends(e.origin, r).z;
    if lowest <= zs.max(zr) {
        return 1.0;
    }
    if lowest.is_infinite() {
        return 0.0;
    }
    let detour = length.hypot(2.0 * lowest - zs - zr) - length.hypot(zr - zs);
    let barrier = 1.0 / (3.0 + 40.0 * detour / input.sources[e.source].wavelength);
    barrier.max(MIN_DIFFRACTION_FACTOR) * input.ground_gain * (1.0 + 1e-9)
}

/// The most the emitters together could bring if nothing stood in their way, every reflection adding no more
/// than the direct sound. `at` gives the place to look at for the origin of an emitter: the receiver, or the
/// nearest point of a tile.
fn open_total(input: &NoiseInput, emitters: &[Emitter], ids: &[u32], at: impl Fn(Pt) -> Pt) -> f64 {
    let mut most = 0.0;
    for &k in ids {
        let e = &emitters[k as usize];
        most += open_field(input, e, at(e.origin));
    }
    most * (1 + input.reflection_n) as f64
}

/// Energy of the emitter at `r` with nothing in between.
fn open_field(input: &NoiseInput, e: &Emitter, r: Pt) -> f64 {
    open_energy(input, e, dist(e.origin, r))
}

fn open_energy(input: &NoiseInput, e: &Emitter, length: f64) -> f64 {
    let l = length.max(1.0);
    e.power / (l * l) * (-DB_TO_NEPER * input.sources[e.source].air_db_per_m * length).exp()
}

/// Energy (`10^(L/10)`) delivered by an emitter to receiver `r`; 0 when the path does not exist.
#[allow(clippy::too_many_arguments)]
fn path_energy(
    input: &NoiseInput,
    e: &Emitter,
    r: Pt,
    open: &mut FreePath,
    source_star: Option<&Star>,
    source_inside: &[bool],
    corner_inside: &[bool],
    scratch: &mut PathScratch,
) -> f64 {
    let src = &input.sources[e.source];
    let length = open.length;
    let reach = match e.path {
        Path::Direct(_) => src.max_dist,
        _ => secondary_reach(src),
    };
    if length > reach {
        return 0.0;
    }
    let mut energy = open.energy;
    let floor = input.floor_energy * src.ring.count;
    if energy < floor {
        return 0.0;
    }
    let arrives = match &e.path {
        Path::Direct(_) => {
            if !open.visible(source_star, r) {
                return 0.0;
            }
            if let Some(roofs) = input.roofs.as_ref().filter(|f| f.terrain.is_some()) {
                scratch.ground.clear();
                roofs.ground_profile(src.at, r, 0.0, &mut scratch.ground);
                let ends = roofs.ends(src.at, r);
                energy *= section_factor(
                    input,
                    src.wavelength,
                    ends,
                    &[],
                    &scratch.ground,
                    &[],
                    length,
                );
                if energy < floor {
                    return 0.0;
                }
            }
            let veg = vegetation_from(
                input,
                src,
                src.at,
                r,
                source_inside[e.source],
                &mut scratch.crossings,
            );
            if veg > 0.0 {
                energy *= (-DB_TO_NEPER * veg).exp();
            }
            energy
        }
        // see `over_the_roofs`
        Path::Roofs(_) => 0.0,
        Path::Diffraction(edge) => {
            if energy * SHADOW_BOUNDARY_FACTOR < floor {
                return 0.0;
            }
            // in the obstacle's shadow, seen from the corner but not from the source (nor from the
            // first corner of two)
            if cross(sub(edge.corner, edge.from), sub(r, edge.corner)) * edge.side <= 0.0
                || open.visible(source_star, r)
                || edge
                    .first_star
                    .as_ref()
                    .is_some_and(|(id, star)| scratch.sees_corner(*id, star, r))
                || !scratch.sees_corner(edge.corner_id, &edge.corner_star, r)
            {
                return 0.0;
            }
            let way = edge.to_corner + dist(edge.corner, r);
            let detour = (way - length).max(0.0);
            // the attenuation has a limit, a long way round does not: spreading and air take their part of
            // the way really gone
            let l = length.max(1.0);
            let w = way.max(l);
            energy *= (l / w).powi(2) * (-DB_TO_NEPER * src.air_db_per_m * detour).exp();
            energy *= (1.0 / (3.0 + 40.0 * edge.c3 * detour / src.wavelength)).max(edge.min_factor);
            if let Some(roofs) = input.roofs.as_ref().filter(|f| f.terrain.is_some()) {
                scratch.ground.clear();
                scratch.ground.extend_from_slice(&edge.ground);
                roofs.ground_profile(edge.corner, r, edge.to_corner, &mut scratch.ground);
                let ends = roofs.ends(src.at, r);
                energy *=
                    section_factor(input, src.wavelength, ends, &[], &scratch.ground, &[], way);
            }
            if energy < floor {
                return 0.0;
            }
            let veg = edge.veg_db
                + vegetation_from(
                    input,
                    src,
                    edge.corner,
                    r,
                    corner_inside[edge.corner_id],
                    &mut scratch.crossings,
                );
            if veg > 0.0 {
                energy *= (-DB_TO_NEPER * veg).exp();
            }
            energy
        }
    };
    arrives
}

/// What is left of the energy after the way over everything between a source and `r`.
fn roof_factor(input: &NoiseInput, src: &Source, r: Pt) -> f64 {
    let Some(roofs) = &input.roofs else {
        return 0.0;
    };
    let length = dist(src.at, r);
    let mut hits = Vec::new();
    input.walls.segment_hits(src.at, r, &mut hits);
    let mut section = Vec::with_capacity(hits.len());
    for (t, wall) in hits {
        let top = roofs
            .tops
            .get(wall as usize)
            .copied()
            .unwrap_or(f64::INFINITY);
        if !top.is_finite() {
            return 0.0;
        }
        section.push([t * length, top]);
    }
    let mut ground = Vec::new();
    roofs.ground_profile(src.at, r, 0.0, &mut ground);
    let ends = roofs.ends(src.at, r);
    section_factor(input, src.wavelength, ends, &section, &ground, &[], length)
}

/// The barrier attenuation of ISO 9613-2, as a factor, along the upper convex hull of a vertical section:
/// `ends` are the heights at 0 and at `length`, `section` holds the obstacles between them as (distance,
/// height) in order and `ground` the terrain in the same way. `mirrors` are the walls that reflect the sound
/// on its way, as (distance, height): the way has to meet every one of them below its top.
///
/// The ground is always close below the sound, so it cannot be treated like a roof that nearly touches the
/// line of sight. Only what rises above the straight line between the ground at both ends counts, the more the
/// closer it comes to the line of sight. Even slopes and valleys take nothing.
pub(crate) fn section_factor(
    input: &NoiseInput,
    wavelength: f64,
    ends: Ends,
    section: &[Pt],
    ground: &[Pt],
    mirrors: &[Pt],
    length: f64,
) -> f64 {
    let (zs, zr) = ends.z;
    let (gs, gr) = ends.ground;
    let straight = length.hypot(zr - zs);
    // on a slope the way is longer than on the map
    let climb = length * length / (length * length + (gr - gs) * (gr - gs)).max(1e-12);
    let climb = if gr == gs { 1.0 } else { climb };
    // the edge that comes closest to the straight line from below, if nothing rises above the line
    let mut clearance = f64::INFINITY;
    let mut hull: Vec<Pt> = vec![[0.0, zs]];
    let mut add = |p: Pt| {
        while hull.len() > 1
            && cross(
                sub(hull[hull.len() - 1], hull[hull.len() - 2]),
                sub(p, hull[hull.len() - 1]),
            ) >= 0.0
        {
            hull.pop();
        }
        hull.push(p);
    };
    let below = |x: f64, z: f64| x.hypot(z - zs) + (length - x).hypot(zr - z) - straight;
    // what the ground below the line of sight takes, 1 (nothing) to 3 (it touches the line)
    let mut grazing = 1.0f64;
    let mut bumps = ground.iter().peekable();
    let mut rise = |x: f64, z: f64, add: &mut dyn FnMut(Pt)| {
        let line = zs + (zr - zs) * x / length;
        let even = gs + (gr - gs) * x / length;
        if z > line {
            add([x, z]);
        } else if z > even {
            let share = ((z - even) / (line - even)).powi(2);
            let near = (3.0 - 40.0 * below(x, z) / wavelength).max(1.0);
            grazing = grazing.max(1.0 + (near - 1.0) * share);
        }
    };
    for &[x, top] in section {
        while let Some(&[at, z]) = bumps.next_if(|b| b[0] <= x) {
            rise(at, z, &mut add);
        }
        if top > zs + (zr - zs) * x / length {
            add([x, top]);
        } else {
            clearance = clearance.min(below(x, top));
        }
    }
    for &[at, z] in bumps {
        rise(at, z, &mut add);
    }
    add([length, zr]);
    let mut leg = 0;
    for &[x, top] in mirrors {
        while leg + 2 < hull.len() && hull[leg + 1][0] < x {
            leg += 1;
        }
        let (p, q) = (hull[leg], hull[leg + 1]);
        let z = p[1] + (q[1] - p[1]) * (x - p[0]) / (q[0] - p[0]).max(1e-9);
        // a wall no higher than the way only grazes it: the wall two houses share, for one
        if z >= top - GRAZING {
            return 0.0;
        }
    }
    let edges = hull.len() - 2;
    if edges == 0 {
        // the sound passes above everything: from the attenuation of the shadow boundary down to none
        let gain = input.ground_gain;
        let near = (3.0 - 40.0 * clearance / wavelength).max(grazing);
        return climb * gain / near.max(gain);
    }
    let way: f64 = hull.windows(2).map(|w| dist(w[0], w[1])).sum();
    let (c3, least) = if edges == 1 {
        (1.0, MIN_DIFFRACTION_FACTOR)
    } else {
        let apart: f64 = hull[1..=edges].windows(2).map(|w| dist(w[0], w[1])).sum();
        let q = (5.0 * wavelength / apart).powi(2);
        ((1.0 + q) / (1.0 / 3.0 + q), MIN_DOUBLE_DIFFRACTION_FACTOR)
    };
    // the ground reflects on both sides of the roofs: once here, once with every receiver
    let barrier = 1.0 / (3.0 + 40.0 * c3 * (way - straight).max(0.0) / wavelength);
    climb * barrier.max(least) * input.ground_gain
}

/// Attenuation by vegetation along `p -> q`: rate times the length inside tree polygons.
pub(crate) fn vegetation_db(
    input: &NoiseInput,
    src: &Source,
    p: Pt,
    q: Pt,
    crossings: &mut Vec<f64>,
) -> f64 {
    if src.veg_db_per_m <= 0.0 {
        return 0.0;
    }
    let is_in = input.trees.is_some_and(|trees| inside(trees, p, crossings));
    vegetation_from(input, src, p, q, is_in, crossings)
}

fn vegetation_starts<P>(input: &NoiseInput, points: P) -> Vec<bool>
where
    P: IndexedParallelIterator<Item = Pt>,
{
    match input.trees {
        Some(trees) => points
            .map_init(Vec::new, |crossings, p| inside(trees, p, crossings))
            .collect(),
        None => vec![false; points.len()],
    }
}

fn vegetation_from(
    input: &NoiseInput,
    src: &Source,
    p: Pt,
    q: Pt,
    mut is_in: bool,
    crossings: &mut Vec<f64>,
) -> f64 {
    let Some(trees) = input.trees else {
        return 0.0;
    };
    if src.veg_db_per_m <= 0.0 {
        return 0.0;
    }
    trees.segment_crossings(p, q, crossings);
    if crossings.is_empty() {
        return if is_in {
            src.veg_db_per_m * dist(p, q)
        } else {
            0.0
        };
    }
    let mut prev = 0.0;
    let mut length = 0.0;
    for t in crossings.iter().copied().chain(std::iter::once(1.0)) {
        if is_in {
            length += t - prev;
        }
        is_in = !is_in;
        prev = t;
    }
    src.veg_db_per_m * length * dist(p, q)
}

/// Point-in-union test by crossing parity of a horizontal ray to the right.
fn inside(trees: &Obstacles, p: Pt, crossings: &mut Vec<f64>) -> bool {
    let far = [p[0] + 1e7, p[1] + 1e-7];
    trees.segment_crossings(p, far, crossings);
    crossings.len() % 2 == 1
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::visibility::{Seg, Wall};

    fn square(cx: f64, cy: f64, h: f64) -> Vec<Wall> {
        let p = [
            [cx - h, cy - h],
            [cx + h, cy - h],
            [cx + h, cy + h],
            [cx - h, cy + h],
        ];
        (0..4)
            .map(|k| Wall {
                seg: Seg {
                    a: p[k],
                    b: p[(k + 1) % 4],
                },
                one_sided: true,
            })
            .collect()
    }

    /// The corners of `square`, each with a point 5 cm outside it on the diagonal.
    fn square_corners(cx: f64, cy: f64, h: f64) -> Vec<Corner> {
        let p = [
            [cx - h, cy - h],
            [cx + h, cy - h],
            [cx + h, cy + h],
            [cx - h, cy + h],
        ];
        (0..4)
            .map(|k| Corner {
                at: p[k],
                prev: p[(k + 3) % 4],
                next: p[(k + 1) % 4],
                outside: [
                    p[k][0] + (p[k][0] - cx).signum() * 0.035,
                    p[k][1] + (p[k][1] - cy).signum() * 0.035,
                ],
                links: [Some(((k + 3) % 4) as u32), Some(((k + 1) % 4) as u32)],
            })
            .collect()
    }

    fn run(walls: Vec<Wall>, trees: Option<Vec<Seg>>, reflection_n: usize) -> (Vec<f64>, GridSpec) {
        run_with(walls, trees, reflection_n, &[])
    }

    fn run_with(
        walls: Vec<Wall>,
        trees: Option<Vec<Seg>>,
        reflection_n: usize,
        corners: &[Corner],
    ) -> (Vec<f64>, GridSpec) {
        let n = walls.len();
        let obstacles = Obstacles::from_walls(walls, 50.0);
        let trees = trees.map(|t| Obstacles::new(t, 50.0));
        let grid = GridSpec {
            x0: -50.0,
            y0: -50.0,
            step: 1.0,
            nx: 101,
            ny: 101,
        };
        let source = Source {
            at: [0.0, 0.0],
            level_db: 90.0,
            air_db_per_m: 0.0,
            veg_db_per_m: 0.1,
            max_dist: 70.0,
            reflection_reach: 70.0,
            wavelength: 0.343,
            bend_reach: f64::INFINITY,
            ring: Ring::ALL,
        };
        let input = NoiseInput {
            walls: &obstacles,
            wall_loss_db: &vec![0.0; n],
            trees: trees.as_ref(),
            sources: std::slice::from_ref(&source),
            grid,
            active: &vec![true; grid.nx * grid.ny],
            reflection_n,
            reflection_max_dist: 1e9,

            corners,
            floor_energy: 1.0,
            needed_energy: 0.0,
            roofs: None,
            ground_gain: 1.0,
        };
        (receiver_energy(&input), grid)
    }

    fn level(e: &[f64], g: GridSpec, x: f64, y: f64) -> f64 {
        let i = ((x - g.x0) / g.step).round() as usize;
        let j = ((y - g.y0) / g.step).round() as usize;
        10.0 * e[j * g.nx + i].log10()
    }

    #[test]
    fn star_test_matches_segment_blocking() {
        // a few buildings around the source; compare the star polygon with direct blocking tests
        let mut walls = square(20.0, 0.0, 5.0);
        walls.extend(square(-15.0, 12.0, 4.0));
        walls.extend(square(3.0, -25.0, 6.0));
        walls.extend(square(30.0, 30.0, 3.0));
        let obstacles = Obstacles::from_walls(walls, 80.0);
        let mut sc = Scratch::default();
        let src = [0.5, 0.25];
        let runs = obstacles.visible_runs(src, 80.0, 64, &mut sc).unwrap();
        let star = Star::new(src, runs.ring(80.0)).unwrap();
        let mut mismatches = 0;
        let mut total = 0;
        for i in 0..121 {
            for j in 0..121 {
                let p = [-60.0 + i as f64 * 1.0 + 0.3, -60.0 + j as f64 * 1.0 + 0.7];
                if dist(p, src) > 75.0 {
                    continue;
                }
                let inside_any = |c: Pt, h: f64| (p[0] - c[0]).abs() < h && (p[1] - c[1]).abs() < h;
                if inside_any([20.0, 0.0], 5.0)
                    || inside_any([-15.0, 12.0], 4.0)
                    || inside_any([3.0, -25.0], 6.0)
                    || inside_any([30.0, 30.0], 3.0)
                {
                    continue;
                }
                total += 1;
                if star.contains(p) == obstacles.segment_blocked(src, p, None) {
                    mismatches += 1;
                }
            }
        }
        assert!(total > 1000);
        assert_eq!(mismatches, 0, "{mismatches} of {total}");
    }

    #[test]
    fn free_field_follows_the_distance_law() {
        let (e, g) = run(Vec::new(), None, 1);
        assert!((level(&e, g, 10.0, 0.0) - (90.0 - 20.0)).abs() < 1e-9);
        assert!((level(&e, g, 0.0, -40.0) - (90.0 - 20.0 * 40f64.log10())).abs() < 1e-9);
    }

    #[test]
    fn building_casts_a_shadow_and_reflects() {
        let (e, g) = run(square(20.0, 0.0, 5.0), None, 1);
        assert!(
            e[(50) * g.nx + 50 + 40] == 0.0,
            "behind the building nothing arrives"
        );
        // in front of the building the reflection adds energy: louder than free field
        let free = 90.0 - 20.0 * 10f64.log10();
        assert!(level(&e, g, 10.0, 0.0) > free + 0.5);
        let (e0, _) = run(square(20.0, 0.0, 5.0), None, 0);
        assert!((level(&e0, g, 10.0, 0.0) - free).abs() < 1e-9);
    }

    #[test]
    fn diffraction_bends_sound_around_a_corner() {
        // the source at the origin sees the two left corners of the building at its edges
        let (e, g) = run_with(
            square(20.0, 0.0, 5.0),
            None,
            0,
            &square_corners(20.0, 0.0, 5.0),
        );
        let (e0, _) = run(square(20.0, 0.0, 5.0), None, 0);
        let at = |e: &[f64], x: f64, y: f64| {
            e[((y - g.y0) / g.step).round() as usize * g.nx
                + ((x - g.x0) / g.step).round() as usize]
        };
        // receivers that see the source keep the direct sound only
        assert_eq!(at(&e, 10.0, 0.0), at(&e0, 10.0, 0.0));
        assert_eq!(at(&e, 30.0, 20.0), at(&e0, 30.0, 20.0));
        // in the shadow beside the top-left corner: the way around it minus Maekawa's attenuation, plus the
        // way around the two lower corners at the 25 dB limit
        let (s, v, r) = ([0.0, 0.0], [15.0, 5.0], [40.0, 8.0]);
        assert_eq!(at(&e0, r[0], r[1]), 0.0);
        let way = dist(s, v) + dist(v, r);
        let below = dist(s, [15.0, -5.0]) + 10.0 + dist([25.0, -5.0], r);
        let barrier = 3.0 + 40.0 * (way - dist(s, r)) / 0.343;
        let factor = 1.0 / (barrier * way * way) + 10f64.powf(-2.5) / (below * below);
        let expected = 90.0 + 10.0 * factor.log10();
        assert!((level(&e, g, r[0], r[1]) - expected).abs() < 1e-9);
        // right behind the building it bends around two corners, above and below: 25 dB each way
        assert_eq!(at(&e0, 40.0, 0.0), 0.0);
        let way = dist(s, v) + 10.0 + dist([25.0, 5.0], [40.0, 0.0]);
        let expected = 90.0 - 20.0 * way.log10() - 25.0 + 10.0 * 2f64.log10();
        assert!((level(&e, g, 40.0, 0.0) - expected).abs() < 1e-9);
    }

    #[test]
    fn vegetation_attenuates_by_length_inside() {
        let ring = [[10.0, -5.0], [20.0, -5.0], [20.0, 5.0], [10.0, 5.0]];
        let trees: Vec<Seg> = (0..4)
            .map(|k| Seg {
                a: ring[k],
                b: ring[(k + 1) % 4],
            })
            .collect();
        let (e, g) = run(Vec::new(), Some(trees), 0);
        let free = 90.0 - 20.0 * 30f64.log10();
        assert!((level(&e, g, 30.0, 0.0) - (free - 0.1 * 10.0)).abs() < 1e-6);
        // inside the trees: 5 m of foliage
        let free15 = 90.0 - 20.0 * 15f64.log10();
        assert!((level(&e, g, 15.0, 0.0) - (free15 - 0.1 * 5.0)).abs() < 1e-6);
    }
}

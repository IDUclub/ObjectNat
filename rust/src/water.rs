//! Water: widths of rivers across the flow, currents of open water and transport of a substance between cells.

use rayon::prelude::*;

/// Distance to the banks on both sides of each point along `normals`, at most `reach` to a side.
pub fn across(
    points: &[[f64; 2]],
    normals: &[[f64; 2]],
    segments: &[[f64; 4]],
    cell: f64,
    reach: f64,
) -> Vec<f64> {
    if points.is_empty() {
        return Vec::new();
    }
    let mut lo = [f64::INFINITY; 2];
    let mut hi = [f64::NEG_INFINITY; 2];
    for p in points {
        for k in 0..2 {
            lo[k] = lo[k].min(p[k] - reach);
            hi[k] = hi[k].max(p[k] + reach);
        }
    }
    let nx = ((hi[0] - lo[0]) / cell) as usize + 1;
    let ny = ((hi[1] - lo[1]) / cell) as usize + 1;
    let span = |s: &[f64; 4]| {
        let low = |k: usize, n: usize| {
            ((s[k].min(s[k + 2]) - lo[k]) / cell)
                .floor()
                .clamp(0.0, n as f64) as usize
        };
        let high = |k: usize, n: usize| {
            ((s[k].max(s[k + 2]) - lo[k]) / cell)
                .floor()
                .clamp(-1.0, n as f64 - 1.0)
        };
        (low(0, nx), high(0, nx), low(1, ny), high(1, ny))
    };
    let mut start = vec![0usize; nx * ny + 1];
    let each = |s: &[f64; 4], put: &mut dyn FnMut(usize)| {
        let (i0, i1, j0, j1) = span(s);
        for j in j0..(j1 + 1.0) as usize {
            for i in i0..(i1 + 1.0) as usize {
                put(j * nx + i);
            }
        }
    };
    for s in segments {
        each(s, &mut |c| start[c + 1] += 1);
    }
    for c in 0..nx * ny {
        start[c + 1] += start[c];
    }
    let mut at = start.clone();
    let mut items = vec![0u32; start[nx * ny]];
    for (k, s) in segments.iter().enumerate() {
        each(s, &mut |c| {
            items[at[c]] = k as u32;
            at[c] += 1;
        });
    }
    let cast = |p: &[f64; 2], dx: f64, dy: f64| {
        let mut best = reach;
        let mut t = 0.0;
        // Cells of a ray are visited by steps of half a cell with their neighbours: none is missed.
        while t < best + cell {
            let i = ((p[0] + dx * t - lo[0]) / cell) as isize;
            let j = ((p[1] + dy * t - lo[1]) / cell) as isize;
            for jj in (j - 1).max(0)..(j + 2).min(ny as isize) {
                for ii in (i - 1).max(0)..(i + 2).min(nx as isize) {
                    let c = jj as usize * nx + ii as usize;
                    for &k in &items[start[c]..start[c + 1]] {
                        let s = &segments[k as usize];
                        let (ex, ey) = (s[2] - s[0], s[3] - s[1]);
                        let det = dx * ey - dy * ex;
                        if det == 0.0 {
                            continue;
                        }
                        let (ox, oy) = (s[0] - p[0], s[1] - p[1]);
                        let a = (ox * ey - oy * ex) / det;
                        let b = (ox * dy - oy * dx) / det;
                        if a >= 0.0 && a < best && (0.0..=1.0).contains(&b) {
                            best = a;
                        }
                    }
                }
            }
            t += cell;
        }
        best
    };
    points
        .par_iter()
        .zip(normals)
        .map(|(p, n)| cast(p, n[0], n[1]) + cast(p, -n[0], -n[1]))
        .collect()
}

/// Forces and sizes of a basin: cells of `step` metres, `depth` 0 on land, `level` cells of a fixed water level.
pub struct Basin<'a> {
    pub nx: usize,
    pub ny: usize,
    pub step: f64,
    pub depth: &'a [f64],
    pub inflow: &'a [f64],
    pub level: &'a [bool],
    pub stress: [f64; 2],
    pub coriolis: f64,
    pub drag: f64,
    pub background: f64,
}

pub struct Currents {
    /// Flow through the west and south sides of cells, m3/s.
    pub qx: Vec<f64>,
    pub qy: Vec<f64>,
    pub steps: usize,
    /// Relative change of the flow over the last check.
    pub change: f64,
}

impl Basin<'_> {
    /// Steady depth-averaged currents: the linear shallow water equations with rotation and quadratic friction on a
    /// staggered grid are run until they stop changing. Gravity is lowered, which only shortens the way there: in the
    /// steady state it scales the tilt of the surface and not the flow.
    pub fn currents(&self, hours: f64, tolerance: f64) -> Currents {
        let (nx, ny, dx) = (self.nx, self.ny, self.step);
        let n = nx * ny;
        let deepest = self.depth.iter().cloned().fold(0.0, f64::max);
        let speed = 4.0f64;
        let gravity = speed * speed / deepest.max(1e-9);
        let dt = 0.6 * dx / (speed * std::f64::consts::SQRT_2);
        let face = |a: usize, b: usize| {
            if self.depth[a] > 0.0 && self.depth[b] > 0.0 {
                2.0 * self.depth[a] * self.depth[b] / (self.depth[a] + self.depth[b])
            } else {
                0.0
            }
        };
        let hx: Vec<f64> = (0..n)
            .map(|c| if c % nx == 0 { 0.0 } else { face(c - 1, c) })
            .collect();
        let hy: Vec<f64> = (0..n)
            .map(|c| if c < nx { 0.0 } else { face(c - nx, c) })
            .collect();
        let mut qx = vec![0.0f64; n];
        let mut qy = vec![0.0f64; n];
        let mut eta = vec![0.0f64; n];
        let most = ((hours * 3600.0 / dt) as usize).max(1);
        // The last fifth is averaged: it takes out the swings of the surface and the inertial circles.
        let from = most - most / 5;
        let (mut sx, mut sy, mut taken) = (vec![0.0f64; n], vec![0.0f64; n], 0usize);
        let every = 400;
        // The flow a wind would drive without the tilt of the surface: a thousandth of it is no flow.
        let still = 1e-3 * self.stress[0].hypot(self.stress[1])
            / (self.drag * self.background).max(1e-9)
            * self.depth.iter().sum::<f64>();
        let mut last = vec![0.0f64; n];
        let (mut change, mut done) = (f64::INFINITY, 0);
        for s in 1..=most {
            {
                let (qx, qy) = (&qx, &qy);
                eta.par_chunks_mut(nx).enumerate().for_each(|(j, row)| {
                    for (i, e) in row.iter_mut().enumerate() {
                        let c = j * nx + i;
                        if self.depth[c] <= 0.0 || self.level[c] {
                            continue;
                        }
                        let east = if i + 1 < nx { qx[c + 1] } else { 0.0 };
                        let north = if j + 1 < ny { qy[c + nx] } else { 0.0 };
                        *e +=
                            dt * ((qx[c] - east + qy[c] - north) / dx + self.inflow[c] / (dx * dx));
                    }
                });
            }
            let push = |q: &mut Vec<f64>, other: &Vec<f64>, along_x: bool| {
                let (h, back, stress, turn) = if along_x {
                    (&hx, 1, self.stress[0], self.coriolis)
                } else {
                    (&hy, nx, self.stress[1], -self.coriolis)
                };
                q.par_chunks_mut(nx).enumerate().for_each(|(j, row)| {
                    for (i, q) in row.iter_mut().enumerate() {
                        let c = j * nx + i;
                        if h[c] <= 0.0 {
                            continue;
                        }
                        // The flow across, averaged from the four nearest sides.
                        let get = |k: usize| other.get(k).copied().unwrap_or(0.0);
                        let side = if along_x {
                            0.25 * (get(c) + get(c - 1) + get(c + nx) + get(c + nx - 1))
                        } else {
                            let east = i + 1 < nx;
                            0.25 * (get(c)
                                + get(c - nx)
                                + if east {
                                    get(c + 1) + get(c + 1 - nx)
                                } else {
                                    0.0
                                })
                        };
                        let u = (*q * *q + side * side).sqrt() / h[c];
                        let friction =
                            self.drag * (u * u + self.background * self.background).sqrt() / h[c];
                        let tilt = gravity * h[c] * (eta[c] - eta[c - back]) / dx;
                        *q = (*q + dt * (turn * side - tilt + stress)) / (1.0 + dt * friction);
                    }
                });
            };
            if s % 2 == 0 {
                push(&mut qx, &qy, true);
                push(&mut qy, &qx, false);
            } else {
                push(&mut qy, &qx, false);
                push(&mut qx, &qy, true);
            }
            done = s;
            if s > from {
                sx.par_iter_mut().zip(&qx).for_each(|(a, q)| *a += q);
                sy.par_iter_mut().zip(&qy).for_each(|(a, q)| *a += q);
                taken += 1;
            }
            if s % every == 0 || s == most {
                let (diff, size) = qx
                    .par_chunks(BLOCK)
                    .zip(last.par_chunks(BLOCK))
                    .map(|(a, b)| {
                        a.iter().zip(b).fold((0.0, 0.0), |(diff, size), (a, b)| {
                            (diff + (a - b).abs(), size + a.abs())
                        })
                    })
                    .collect::<Vec<_>>()
                    .into_iter()
                    .fold((0.0, 0.0), |a, b| (a.0 + b.0, a.1 + b.1));
                change = diff / size.max(still).max(f64::MIN_POSITIVE);
                last.copy_from_slice(&qx);
                if s > 2 * every && change < tolerance {
                    break;
                }
            }
        }
        if taken > 0 && change >= tolerance {
            qx.iter_mut()
                .zip(&sx)
                .for_each(|(q, a)| *q = a / taken as f64);
            qy.iter_mut()
                .zip(&sy)
                .for_each(|(q, a)| *q = a / taken as f64);
        }
        self.balance(&mut qx, &mut qy, &hx, &hy);
        qx.iter_mut().chain(qy.iter_mut()).for_each(|q| *q *= dx);
        Currents {
            qx,
            qy,
            steps: done,
            change,
        }
    }

    /// Removes what is left of the divergence: the least correction of the flow, found by conjugate gradients.
    fn balance(&self, qx: &mut [f64], qy: &mut [f64], hx: &[f64], hy: &[f64]) {
        let (nx, ny, dx) = (self.nx, self.ny, self.step);
        let n = nx * ny;
        let free: Vec<bool> = (0..n)
            .map(|c| self.depth[c] > 0.0 && !self.level[c])
            .collect();
        let sides = |c: usize| {
            [
                (hx[c], c.wrapping_sub(1)),
                (hy[c], c.wrapping_sub(nx)),
                (if c % nx + 1 < nx { hx[c + 1] } else { 0.0 }, c + 1),
                (if c + nx < n { hy[c + nx] } else { 0.0 }, c + nx),
            ]
        };
        let diagonal: Vec<f64> = (0..n)
            .map(|c| {
                if free[c] {
                    sides(c).iter().map(|s| s.0).sum()
                } else {
                    0.0
                }
            })
            .collect();
        let mut rest: Vec<f64> = (0..n)
            .map(|c| {
                if !free[c] || diagonal[c] == 0.0 {
                    return 0.0;
                }
                let east = if c % nx + 1 < nx { qx[c + 1] } else { 0.0 };
                let north = if c + nx < n { qy[c + nx] } else { 0.0 };
                qx[c] - east + qy[c] - north + self.inflow[c] / dx
            })
            .collect();
        // Fixed blocks and an ordered sum keep convergence independent of the pool size.
        let dot = |a: &[f64], b: &[f64]| {
            a.par_chunks(BLOCK)
                .zip(b.par_chunks(BLOCK))
                .map(|(a, b)| a.iter().zip(b).map(|(a, b)| a * b).sum::<f64>())
                .collect::<Vec<_>>()
                .into_iter()
                .sum::<f64>()
        };
        let scaled = |r: &[f64]| -> Vec<f64> {
            r.par_iter()
                .zip(&diagonal)
                .map(|(r, d)| if *d > 0.0 { r / d } else { 0.0 })
                .collect()
        };
        let goal = dot(&rest, &rest).max(dot(self.inflow, self.inflow) / (dx * dx)) * 1e-20;
        let mut x = vec![0.0f64; n];
        let mut z = scaled(&rest);
        let mut p = z.clone();
        let mut rz = dot(&rest, &z);
        for _ in 0..20 * (nx + ny) {
            if dot(&rest, &rest) <= goal || rz == 0.0 {
                break;
            }
            let ap: Vec<f64> = (0..n)
                .into_par_iter()
                .map(|c| {
                    if !free[c] {
                        return 0.0;
                    }
                    sides(c)
                        .iter()
                        .filter(|s| s.0 > 0.0)
                        .map(|(h, o)| h * (p[c] - if free[*o] { p[*o] } else { 0.0 }))
                        .sum()
                })
                .collect();
            let alpha = rz / dot(&p, &ap);
            x.par_iter_mut().zip(&p).for_each(|(x, p)| *x += alpha * p);
            rest.par_iter_mut()
                .zip(&ap)
                .for_each(|(r, a)| *r -= alpha * a);
            z = scaled(&rest);
            let new = dot(&rest, &z);
            let beta = new / rz;
            rz = new;
            p.par_iter_mut()
                .zip(&z)
                .for_each(|(p, z)| *p = z + beta * *p);
        }
        for c in 0..n {
            if hx[c] > 0.0 {
                qx[c] += hx[c] * (x[c - 1] - x[c]);
            }
            if hy[c] > 0.0 {
                qy[c] += hy[c] * (x[c - nx] - x[c]);
            }
        }
    }
}

/// Cells and the sides between them; `to` is `u32::MAX` where the water leaves the model.
pub struct Cells {
    volume: Vec<f64>,
    start: Vec<u32>,
    to: Vec<u32>,
    /// Flow out of the cell through the side, negative for an inflow, and mixing through it, m3/s.
    flow: Vec<f64>,
    mixing: Vec<f64>,
    /// The cell on the other side of this one, straight behind the side; `OUT` to use all the inflow instead.
    behind: Vec<u32>,
}

pub struct Release {
    pub cell: usize,
    pub start: f64,
    pub end: f64,
    pub mass: f64,
}

pub struct Outcome {
    pub peak: Vec<f32>,
    pub peak_time: Vec<f32>,
    pub arrival: Vec<f32>,
    pub dose: Vec<f32>,
    pub frames: Vec<f32>,
    pub probes: Vec<f32>,
    /// Mass released, left in the water, decayed and carried out of the model; volume added for the time step.
    pub balance: [f64; 5],
    pub most: f64,
}

const OUT: u32 = u32::MAX;
const BLOCK: usize = 256;

impl Cells {
    pub fn new(
        volume: Vec<f64>,
        a: &[u32],
        b: &[u32],
        flow: &[f64],
        mixing: &[f64],
        behind: &[u32],
    ) -> Self {
        let n = volume.len();
        let mut start = vec![0u32; n + 1];
        for (a, b) in a.iter().zip(b) {
            start[*a as usize + 1] += 1;
            if *b != OUT {
                start[*b as usize + 1] += 1;
            }
        }
        for c in 0..n {
            start[c + 1] += start[c];
        }
        let size = start[n] as usize;
        let mut at = start.clone();
        let (mut to, mut out, mut mix) = (vec![0u32; size], vec![0.0; size], vec![0.0; size]);
        let mut back = vec![OUT; size];
        for k in 0..a.len() {
            for (c, o, sign) in [(a[k], b[k], 1.0), (b[k], a[k], -1.0)] {
                if c == OUT {
                    continue;
                }
                let i = at[c as usize] as usize;
                to[i] = o;
                out[i] = sign * flow[k];
                mix[i] = mixing[k];
                back[i] = behind[k];
                at[c as usize] += 1;
            }
        }
        Self {
            volume,
            start,
            to,
            flow: out,
            mixing: mix,
            behind: back,
        }
    }

    fn sides(&self, c: usize) -> std::ops::Range<usize> {
        self.start[c] as usize..self.start[c + 1] as usize
    }

    /// Transport by explicit steps of second order in space and time: upwind flow sharpened by a limiter (monotonized
    /// central), two stages. No new extremes, mass kept to rounding. Cells too small for the time step are given the
    /// volume the step needs. Only blocks with the substance and their neighbours are computed.
    #[allow(clippy::too_many_arguments)]
    pub fn run(
        &self,
        releases: &[Release],
        decay: f64,
        dt: f64,
        steps: usize,
        frames: &[usize],
        probes: &[usize],
        threshold: f64,
        sharp: bool,
    ) -> Outcome {
        let n = self.volume.len();
        let (volume, mixing, swollen) = self.fit(dt);
        let blocks = n.div_ceil(BLOCK);
        let near: Vec<Vec<u32>> = (0..blocks)
            .into_par_iter()
            .map(|b| {
                let mut v: Vec<u32> = (b * BLOCK..((b + 1) * BLOCK).min(n))
                    .flat_map(|c| self.sides(c))
                    .filter(|s| self.to[*s] != OUT)
                    .map(|s| self.to[s] / BLOCK as u32)
                    .collect();
                v.push(b as u32);
                v.sort_unstable();
                v.dedup();
                v
            })
            .collect();
        let mut now = vec![0.0f64; n];
        let mut half = vec![0.0f64; n];
        let mut next = vec![0.0f64; n];
        let mut up = vec![0.0f64; n];
        let mut wet = vec![false; blocks];
        let mut out = Outcome {
            peak: vec![0.0; n],
            peak_time: vec![f32::NAN; n],
            arrival: vec![f32::NAN; n],
            dose: vec![0.0; n],
            frames: Vec::with_capacity(frames.len() * n),
            probes: Vec::with_capacity(steps * probes.len()),
            balance: [0.0, 0.0, 0.0, 0.0, swollen],
            most: 0.0,
        };
        let keep = (-decay * dt).exp();
        for step in 0..steps {
            let (t0, t1) = (step as f64 * dt, (step + 1) as f64 * dt);
            for r in releases {
                let part = if r.end > r.start {
                    ((t1.min(r.end) - t0.max(r.start)) / (r.end - r.start)).max(0.0)
                } else if r.start >= t0 && r.start < t1 {
                    1.0
                } else {
                    0.0
                };
                if part > 0.0 {
                    now[r.cell] += r.mass * part / volume[r.cell];
                    out.balance[0] += r.mass * part;
                    wet[r.cell / BLOCK] = true;
                }
            }
            // Two stages carry the substance over two sides, so the halo is two blocks deep.
            let grow = |w: &[bool]| -> Vec<bool> {
                (0..blocks)
                    .map(|b| near[b].iter().any(|o| w[*o as usize]))
                    .collect()
            };
            let active = grow(&grow(&wet));
            let first = self.stage(
                &now, None, &mut half, &mut up, &volume, &mixing, &active, dt, sharp,
            );
            let second = self.stage(
                &half,
                Some(&now),
                &mut next,
                &mut up,
                &volume,
                &mixing,
                &active,
                dt,
                sharp,
            );
            out.balance[3] += 0.5 * (first + second);
            let sums = next
                .par_chunks_mut(BLOCK)
                .zip(wet.par_iter_mut())
                .zip(out.peak.par_chunks_mut(BLOCK))
                .zip(out.peak_time.par_chunks_mut(BLOCK))
                .zip(out.arrival.par_chunks_mut(BLOCK))
                .zip(out.dose.par_chunks_mut(BLOCK))
                .enumerate()
                .filter(|(b, _)| active[*b])
                .map(|(b, (((((next, wet), peak), when), arrival), dose))| {
                    let (mut lost, mut top) = (0.0, 0.0f64);
                    for (k, c) in next.iter_mut().enumerate() {
                        lost += *c * (1.0 - keep) * volume[b * BLOCK + k];
                        *c *= keep;
                        top = top.max(*c);
                        dose[k] += (*c * dt) as f32;
                        if *c as f32 > peak[k] {
                            peak[k] = *c as f32;
                            when[k] = t1 as f32;
                        }
                        if arrival[k].is_nan() && *c >= threshold {
                            arrival[k] = t1 as f32;
                        }
                    }
                    *wet = top > 0.0;
                    (lost, top)
                })
                .collect::<Vec<_>>()
                .into_iter()
                .fold((0.0, 0.0f64), |a, b| (a.0 + b.0, a.1.max(b.1)));
            out.balance[2] += sums.0;
            out.most = out.most.max(sums.1);
            // Blocks that hold a vanishing amount wait for more: the front moves a cell a step, the matter does not.
            let least = out.most * 1e-14;
            now.par_chunks_mut(BLOCK)
                .zip(next.par_chunks(BLOCK))
                .zip(wet.par_iter_mut())
                .enumerate()
                .filter(|(b, _)| active[*b])
                .for_each(|(_, ((now, next), wet))| {
                    now.copy_from_slice(next);
                    *wet = next.iter().any(|c| *c > least);
                });
            for p in probes {
                out.probes.push(now[*p] as f32);
            }
            if frames.contains(&(step + 1)) {
                out.frames.extend(now.iter().map(|c| *c as f32));
            }
        }
        out.balance[1] = now.iter().zip(&volume).map(|(c, v)| c * v).sum();
        out
    }

    /// Volumes and mixing that the time step can bear, and the volume that had to be added to the water.
    ///
    /// A cell that empties faster than a step takes the missing volume from its neighbours along the flow, so the
    /// time of travel stays the same. Mixing between small cells is lowered to what is stable.
    fn fit(&self, dt: f64) -> (Vec<f64>, Vec<f64>, f64) {
        let n = self.volume.len();
        let through: Vec<f64> = (0..n)
            .into_par_iter()
            .map(|c| self.sides(c).map(|s| self.flow[s].max(0.0)).sum::<f64>())
            .collect();
        let need: Vec<f64> = through.iter().map(|q| dt * q / 0.45).collect();
        let mut volume = self.volume.clone();
        let mut short: Vec<usize> = (0..n).filter(|c| volume[*c] < need[*c]).collect();
        for _ in 0..8 {
            for &c in &short {
                let mut around: Vec<usize> = self
                    .sides(c)
                    .filter(|s| self.to[*s] != OUT && self.flow[*s] != 0.0)
                    .collect();
                around.sort_by(|a, b| self.flow[*b].abs().total_cmp(&self.flow[*a].abs()));
                for s in around {
                    let o = self.to[s] as usize;
                    let take = (need[c] - volume[c]).min(volume[o] - need[o]);
                    if take > 0.0 {
                        volume[c] += take;
                        volume[o] -= take;
                    }
                }
            }
            // What is still missing is passed on, so that a run of small cells reaches the big one behind them.
            short.retain(|c| volume[*c] < need[*c] * (1.0 - 1e-9));
            for &c in &short {
                let next = self
                    .sides(c)
                    .filter(|s| self.to[*s] != OUT && self.flow[*s] > 0.0)
                    .max_by(|a, b| self.flow[*a].total_cmp(&self.flow[*b]));
                if let Some(s) = next {
                    let o = self.to[s] as usize;
                    let take = (need[c] - volume[c]).min(0.9 * volume[o]);
                    volume[c] += take;
                    volume[o] -= take;
                }
            }
            short = (0..n)
                .filter(|c| volume[*c] < need[*c] * (1.0 - 1e-9))
                .collect();
            if short.is_empty() {
                break;
            }
        }
        let mut swollen = 0.0;
        for c in short {
            swollen += need[c] - volume[c];
            volume[c] = need[c];
        }
        let bear: Vec<f64> = (0..n)
            .into_par_iter()
            .map(|c| {
                let mix: f64 = self.sides(c).map(|s| self.mixing[s]).sum();
                if mix > 0.0 {
                    ((0.7 * volume[c] / dt - through[c]) / mix).clamp(0.0, 1.0)
                } else {
                    1.0
                }
            })
            .collect();
        let mut mixing = self.mixing.clone();
        for c in 0..n {
            for s in self.sides(c) {
                if self.to[s] != OUT {
                    mixing[s] *= bear[c].min(bear[self.to[s] as usize]);
                }
            }
        }
        (volume, mixing, swollen)
    }

    /// One Euler step from `c`, averaged with `old` in the second stage; returns what left the model.
    #[allow(clippy::too_many_arguments)]
    fn stage(
        &self,
        c: &[f64],
        old: Option<&[f64]>,
        next: &mut [f64],
        up: &mut [f64],
        volume: &[f64],
        mixing: &[f64],
        active: &[bool],
        dt: f64,
        sharp: bool,
    ) -> f64 {
        if sharp {
            up.par_chunks_mut(BLOCK)
                .enumerate()
                .filter(|(b, _)| active[*b])
                .for_each(|(b, chunk)| {
                    for (k, u) in chunk.iter_mut().enumerate() {
                        let i = b * BLOCK + k;
                        let (mut q, mut m) = (0.0, 0.0);
                        for s in self.sides(i) {
                            if self.flow[s] < 0.0 && self.to[s] != OUT {
                                q -= self.flow[s];
                                m -= self.flow[s] * c[self.to[s] as usize];
                            }
                        }
                        *u = if q > 0.0 { m / q } else { c[i] };
                    }
                });
        }
        let up = &*up;
        // What a side carries. The value of the cell the water comes from blurs the front like extra mixing; the
        // correction takes it back: in full where the mixing of the side is larger than the blur, elsewhere as much
        // as the limiter allows.
        let carried = |s: usize, from: usize, to: usize, q: f64| {
            let d = c[to] - c[from];
            if !sharp || d == 0.0 {
                return q * c[from];
            }
            let back = if self.behind[s] == OUT {
                up[from]
            } else {
                c[self.behind[s] as usize]
            };
            let r = (c[from] - back) / d;
            let limited = (2.0 * r).min(0.5 * (1.0 + r)).clamp(0.0, 2.0);
            let covered = (2.0 * mixing[s] / q).min(1.0);
            q * (c[from] + 0.5 * d * limited.max(covered))
        };
        next.par_chunks_mut(BLOCK)
            .enumerate()
            .filter(|(b, _)| active[*b])
            .map(|(b, chunk)| {
                let mut gone = 0.0;
                for (k, new) in chunk.iter_mut().enumerate() {
                    let i = b * BLOCK + k;
                    let mut flux = 0.0;
                    for s in self.sides(i) {
                        let (q, o) = (self.flow[s], self.to[s]);
                        if o == OUT {
                            flux += q.max(0.0) * c[i];
                            gone += q.max(0.0) * c[i] * dt;
                            continue;
                        }
                        let o = o as usize;
                        flux += mixing[s] * (c[i] - c[o]);
                        if q > 0.0 {
                            flux += carried(s, i, o, q);
                        } else if q < 0.0 {
                            flux -= carried(s, o, i, -q);
                        }
                    }
                    let value = c[i] - dt * flux / volume[i];
                    *new = match old {
                        Some(old) => 0.5 * (old[i] + value),
                        None => value,
                    };
                }
                gone
            })
            .sum()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn single_thread(test: impl FnOnce() + Send) {
        rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .unwrap()
            .install(test);
    }

    #[test]
    fn water_closed_box_at_rest_under_constant_wind() {
        single_thread(|| {
            let basin = Basin {
                nx: 9,
                ny: 7,
                step: 100.0,
                depth: &[3.0; 63],
                inflow: &[0.0; 63],
                level: &[false; 63],
                stress: [2e-4, 0.0],
                coriolis: 1e-4,
                drag: 2.5e-3,
                background: 0.05,
            };
            let currents = basin.currents(48.0, 1e-6);
            let largest = currents
                .qx
                .iter()
                .chain(&currents.qy)
                .map(|q| q.abs())
                .fold(0.0, f64::max);
            assert!(largest < 1e-4, "residual face flow: {largest}");
        });
    }

    #[test]
    fn water_through_flow_balances_each_cell() {
        single_thread(|| {
            let (nx, ny) = (9, 7);
            let mut inflow = vec![0.0; nx * ny];
            inflow[3 * nx] = 12.0;
            inflow[4 * nx - 1] = -12.0;
            let basin = Basin {
                nx,
                ny,
                step: 100.0,
                depth: &[3.0; 63],
                inflow: &inflow,
                level: &[false; 63],
                stress: [0.0, 0.0],
                coriolis: 1e-4,
                drag: 2.5e-3,
                background: 0.05,
            };
            let currents = basin.currents(2.0, 1e-4);
            for (cell, source) in inflow.iter().enumerate() {
                let east = if cell % nx < nx - 1 {
                    currents.qx[cell + 1]
                } else {
                    0.0
                };
                let north = currents.qy.get(cell + nx).copied().unwrap_or(0.0);
                let error = currents.qx[cell] - east + currents.qy[cell] - north + source;
                assert!(error.abs() < 1e-8, "cell {cell}: unbalanced flow {error}");
            }
            let cross_section: f64 = (0..ny).map(|row| currents.qx[row * nx + nx / 2]).sum();
            assert!((cross_section - 12.0).abs() < 1e-8);
        });
    }

    fn channel(volume: Vec<f64>, flow: f64, mixing: f64) -> Cells {
        let count = volume.len() as u32;
        let a: Vec<_> = (0..count).collect();
        let mut b: Vec<_> = (1..count).collect();
        b.push(OUT);
        let mut dispersion = vec![mixing; count as usize];
        dispersion[count as usize - 1] = 0.0;
        let behind: Vec<_> = a
            .iter()
            .map(|cell| cell.checked_sub(1).unwrap_or(OUT))
            .collect();
        Cells::new(
            volume,
            &a,
            &b,
            &vec![flow; count as usize],
            &dispersion,
            &behind,
        )
    }

    #[test]
    fn water_pulse_matches_exact_gaussian() {
        single_thread(|| {
            let (spacing, velocity, dispersion) = (10.0, 1.0, 6.0);
            let cells = channel(vec![spacing; 200], velocity, dispersion / spacing);
            let steps = 600;
            let dt = 1.0;
            let release = Release {
                cell: 25,
                start: 0.0,
                end: 0.0,
                mass: 1.0,
            };
            let time = dt * steps as f64;
            let mean = release.cell as f64 * spacing + velocity * time;
            let variance = 2.0 * dispersion * time;
            let result = cells.run(&[release], 0.0, dt, steps, &[steps], &[], 1e-6, true);
            let error: f64 = result
                .frames
                .iter()
                .enumerate()
                .map(|(cell, actual)| {
                    let x = cell as f64 * spacing;
                    let exact = (-(x - mean).powi(2) / (2.0 * variance)).exp()
                        / (2.0 * std::f64::consts::PI * variance).sqrt();
                    (f64::from(*actual) - exact).abs() * spacing
                })
                .sum();
            assert!(error < 0.05, "L1 error: {error}");
        });
    }

    #[test]
    fn water_tiny_cells_preserve_mass_and_travel_time() {
        single_thread(|| {
            let mut volumes = vec![50.0; 60];
            volumes[15..18].fill(0.01);
            volumes[28] = 0.001;
            let travel: f64 = volumes[..59].iter().sum();
            let cells = channel(volumes, 1.0, 0.15);
            let peak_at = |dt: f64| {
                let release = Release {
                    cell: 0,
                    start: 0.0,
                    end: 0.0,
                    mass: 1.0,
                };
                let result = cells.run(
                    &[release],
                    0.0,
                    dt,
                    (4400.0 / dt) as usize,
                    &[],
                    &[],
                    1e-6,
                    true,
                );
                assert!(
                    (result.balance[0] - result.balance[1..=3].iter().sum::<f64>()).abs() < 1e-9
                );
                f64::from(result.peak_time[59])
            };
            let fine = peak_at(4.0);
            let coarse = peak_at(10.0);
            assert!(
                (fine - travel).abs() < 0.05 * travel,
                "{fine} vs expected {travel}"
            );
            assert!((fine - coarse).abs() < 0.05 * fine, "{fine} vs {coarse}");
        });
    }
}

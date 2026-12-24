//! Rasters of the ecological network: distance to a mask compared with a limit, and straight lines over a cost.

use std::cmp::Reverse;
use std::collections::BinaryHeap;

use rayon::prelude::*;

/// Whole part of the square root; exact below 2^52.
fn root(x: u64) -> u64 {
    (x as f64).sqrt() as u64
}

/// Marks the cells whose centre lies at most `sqrt(limit)` cells from the centre of a marked cell.
///
/// Every row first gets the distance to the nearest marked cell along each column; a column at vertical
/// distance `d` then covers `sqrt(limit - d^2)` cells to both sides. Time is linear in the number of cells.
pub fn cells_within(mask: &[bool], nx: usize, limit: u64) -> Vec<bool> {
    let mut found = vec![false; mask.len()];
    if nx == 0 || mask.is_empty() {
        return found;
    }
    let ny = mask.len() / nx;
    let reach = root(limit).min((nx + ny) as u64) as usize;
    let far = u32::try_from(reach + 1).unwrap_or(u32::MAX);
    let half: Vec<usize> = (0..=reach as u64)
        .map(|d| root(limit - d * d).min(nx as u64) as usize)
        .collect();
    // Bands of rows are independent: the columns of each are followed over `reach` rows around it.
    let rows = ny
        .div_ceil(4 * rayon::current_num_threads())
        .max(reach)
        .max(16);
    found
        .par_chunks_mut(rows * nx)
        .enumerate()
        .for_each(|(band, out)| {
            let first = band * rows;
            let last = first + out.len() / nx;
            let mut below = vec![far; out.len()];
            let mut gap = vec![far; nx];
            let step = |gap: &mut [u32], row: usize| {
                for (g, &m) in gap.iter_mut().zip(&mask[row * nx..(row + 1) * nx]) {
                    *g = if m { 0 } else { (*g + 1).min(far) };
                }
            };
            for row in first.saturating_sub(reach)..last {
                step(&mut gap, row);
                if row >= first {
                    below[(row - first) * nx..][..nx].copy_from_slice(&gap);
                }
            }
            gap.fill(far);
            let mut change = vec![0i32; nx + 1];
            for row in (first..(last + reach).min(ny)).rev() {
                step(&mut gap, row);
                if row >= last {
                    continue;
                }
                change.fill(0);
                let at = (row - first) * nx;
                for (i, (&up, &down)) in gap.iter().zip(&below[at..at + nx]).enumerate() {
                    let d = up.min(down);
                    if d < far {
                        let w = half[d as usize];
                        change[i.saturating_sub(w)] += 1;
                        change[(i + w + 1).min(nx)] -= 1;
                    }
                }
                let mut open = 0;
                for (cell, c) in out[at..at + nx].iter_mut().zip(&change) {
                    open += c;
                    *cell = open > 0;
                }
            }
        });
    found
}

/// Longest move of a directed search, cells.
const MOVE: i64 = 4;
const DIRECTIONS: usize = 8 * MOVE as usize;
/// A change of direction below this angle, degrees, is a bend of the street and not a turn.
const BEND: f64 = 15.0;
const SHARPEST: f64 = 100.0;

/// Cheapest path between two sets of cells where every turn costs `turn` per 90 degrees.
///
/// The search moves up to four cells at a time in 32 directions, so that streets at any angle are straight. It stays in
/// the rectangle `window` = `(x0, y0, x1, y1)`, ends excluded. Returns all cells of the path or `None`.
pub fn directed_path(
    cost: &[f32],
    nx: usize,
    window: (usize, usize, usize, usize),
    starts: &[i64],
    ends: &[i64],
    turn: f64,
) -> Option<Vec<i64>> {
    let (x0, y0, x1, y1) = window;
    let (w, h) = (x1 - x0, y1 - y0);
    let local = |c: i64| {
        let (x, y) = (c as usize % nx, c as usize / nx);
        (x >= x0 && x < x1 && y >= y0 && y < y1).then(|| (y - y0) * w + x - x0)
    };
    let at = |c: usize| cost[(c / w + y0) * nx + c % w + x0];
    let mut target = vec![false; w * h];
    for c in ends.iter().filter_map(|&c| local(c)) {
        target[c] = true;
    }
    let near = cells_within(&target, w, (2 * MOVE * MOVE) as u64);
    let steps: Vec<(i64, i64)> = (-MOVE..=MOVE)
        .flat_map(|y| (-MOVE..=MOVE).map(move |x| (x, y)))
        .filter(|(x, y)| x.abs().max(y.abs()) == MOVE)
        .map(|(x, y)| {
            // the shortest move in this direction, so that a turn can be made at any cell of a narrow street
            let n = (1..=MOVE)
                .rev()
                .find(|n| x % n == 0 && y % n == 0)
                .unwrap_or(1);
            (x / n, y / n)
        })
        .collect();
    let angle = |a: (i64, i64), b: (i64, i64)| {
        let (cross, dot) = (a.0 * b.1 - a.1 * b.0, a.0 * b.0 + a.1 * b.1);
        (cross as f64).atan2(dot as f64).abs().to_degrees()
    };
    let price = |a: f64| match a {
        a if a < BEND => Some(0.0),
        a if a <= SHARPEST => Some((turn * a / 90.0) as f32),
        _ => None,
    };
    let turns: Vec<Vec<(usize, f32)>> = steps
        .iter()
        .map(|&a| {
            let options = steps.iter().enumerate();
            options
                .filter_map(|(k, &b)| price(angle(a, b)).map(|p| (k, p)))
                .collect()
        })
        .collect();
    // Cells of a straight move after its first one, and its cost; `None` outside the window or in closed cells.
    let walk = |from: usize, step: (i64, i64), cells: &mut Vec<usize>| -> Option<f32> {
        cells.clear();
        let n = step.0.abs().max(step.1.abs());
        let (x, y) = ((from % w) as i64, (from / w) as i64);
        let each = (step.0 as f32).hypot(step.1 as f32) / n as f32;
        let (mut sum, mut last) = (0.0, at(from));
        for k in 1..=n {
            let part = |d: i64| (d as f64 * k as f64 / n as f64).round() as i64;
            let (cx, cy) = (x + part(step.0), y + part(step.1));
            if cx < 0 || cy < 0 || cx >= w as i64 || cy >= h as i64 {
                return None;
            }
            let c = cy as usize * w + cx as usize;
            let here = at(c);
            if !here.is_finite() {
                return None;
            }
            sum += each * 0.5 * (last + here);
            last = here;
            cells.push(c);
        }
        Some(sum)
    };
    // State: cell and direction of arrival; the last slot of a cell is a start without a direction.
    let slots = DIRECTIONS + 1;
    let mut best = vec![f32::INFINITY; w * h * slots];
    let mut from = vec![u32::MAX; w * h * slots];
    let mut heap = BinaryHeap::new();
    let key = |c: f32| (c as f64 * 256.0) as u64;
    for c in starts.iter().filter_map(|&c| local(c)) {
        if at(c).is_finite() {
            best[c * slots + DIRECTIONS] = 0.0;
            heap.push(Reverse((0u64, (c * slots + DIRECTIONS) as u32)));
        }
    }
    let all: Vec<(usize, f32)> = (0..DIRECTIONS).map(|k| (k, 0.0)).collect();
    let (mut end, mut end_cost) = (None, f32::INFINITY);
    let mut cells = Vec::new();
    while let Some(Reverse((k, state))) = heap.pop() {
        let state = state as usize;
        let (cell, dir) = (state / slots, state % slots);
        let so_far = best[state];
        if so_far >= end_cost {
            break;
        }
        if k > key(so_far) {
            continue;
        }
        if near[cell] {
            for y in -MOVE..=MOVE {
                for x in -MOVE..=MOVE {
                    let (cx, cy) = ((cell % w) as i64 + x, (cell / w) as i64 + y);
                    if cx < 0 || cy < 0 || cx >= w as i64 || cy >= h as i64 {
                        continue;
                    }
                    let c = cy as usize * w + cx as usize;
                    if !target[c] {
                        continue;
                    }
                    let last = if c == cell || dir == DIRECTIONS {
                        Some(0.0)
                    } else {
                        price(angle(steps[dir], (x, y)))
                    };
                    let way = if c == cell {
                        Some(0.0)
                    } else {
                        walk(cell, (x, y), &mut cells)
                    };
                    if let (Some(a), Some(b)) = (last, way) {
                        if so_far + a + b < end_cost {
                            end_cost = so_far + a + b;
                            end = Some((state, c));
                        }
                    }
                }
            }
        }
        for &(k, price) in if dir == DIRECTIONS { &all } else { &turns[dir] } {
            if let Some(c) = walk(cell, steps[k], &mut cells) {
                let next = cells[cells.len() - 1] * slots + k;
                let total = so_far + price + c;
                if total < best[next] {
                    best[next] = total;
                    from[next] = state as u32;
                    heap.push(Reverse((key(total), next as u32)));
                }
            }
        }
    }
    let (mut state, last) = end?;
    let mut corners = vec![last, state / slots];
    while from[state] != u32::MAX {
        state = from[state] as usize;
        corners.push(state / slots);
    }
    corners.reverse();
    corners.dedup();
    let mut path = vec![corners[0]];
    for pair in corners.windows(2) {
        let step = (
            (pair[1] % w) as i64 - (pair[0] % w) as i64,
            (pair[1] / w) as i64 - (pair[0] / w) as i64,
        );
        walk(pair[0], step, &mut cells)?;
        path.extend(&cells);
    }
    Some(
        path.iter()
            .map(|c| ((c / w + y0) * nx + c % w + x0) as i64)
            .collect(),
    )
}

/// Cells of a path to keep so that straight lines between them cost least, every turn adding `turn`.
///
/// The cost of a line is its length in cells times the mean cost of the cells under it. A line spans at most
/// `reach` cells of the path; the first and the last cell are always kept.
pub fn straighten(cost: &[f32], nx: usize, path: &[i64], turn: f64, reach: usize) -> Vec<bool> {
    let n = path.len();
    let mut keep = vec![false; n];
    if n == 0 {
        return keep;
    }
    let at: Vec<(i64, i64)> = path
        .iter()
        .map(|&c| (c % nx as i64, c / nx as i64))
        .collect();
    let line = |a: (i64, i64), b: (i64, i64), limit: f64| {
        let (dx, dy) = ((b.0 - a.0) as f64, (b.1 - a.1) as f64);
        let steps = dx.abs().max(dy.abs()) as usize;
        if steps == 0 {
            return 0.0;
        }
        let each = dx.hypot(dy) / steps as f64;
        let mut sum = 0.0;
        for k in 0..=steps {
            let t = k as f64 / steps as f64;
            let (x, y) = (
                (a.0 as f64 + t * dx).round() as usize,
                (a.1 as f64 + t * dy).round() as usize,
            );
            let half = if k == 0 || k == steps { 0.5 } else { 1.0 };
            sum += half * each * cost[y * nx + x] as f64;
            if sum >= limit {
                return f64::INFINITY;
            }
        }
        sum
    };
    let mut best = vec![f64::INFINITY; n];
    let mut from = vec![0usize; n];
    best[0] = 0.0;
    for j in 1..n {
        for i in (j.saturating_sub(reach)..j).rev() {
            let limit = best[j] - best[i] - turn;
            if limit > 0.0 {
                let c = line(at[i], at[j], limit);
                if c < limit {
                    best[j] = best[i] + turn + c;
                    from[j] = i;
                }
            }
        }
        if best[j].is_infinite() {
            // A step of the path itself is always possible.
            best[j] = best[j - 1] + turn;
            from[j] = j - 1;
        }
    }
    let mut j = n - 1;
    while j > 0 {
        keep[j] = true;
        j = from[j];
    }
    keep[0] = true;
    keep
}

#[cfg(test)]
mod tests {
    use super::{cells_within, directed_path, straighten};

    #[test]
    fn a_long_street_wins_over_a_zigzag() {
        // two ways of nearly one length: a zigzag of cheap cells or two straight streets
        let nx = 60usize;
        let mut cost = vec![100.0f32; nx * nx];
        let mut street = |x0: usize, y0: usize, x1: usize, y1: usize, c: f32| {
            for y in y0..=y1 {
                cost[y * nx + x0..=y * nx + x1].fill(c);
            }
        };
        street(0, 0, 59, 1, 1.0);
        street(58, 0, 59, 59, 1.0);
        for k in 0..5 {
            street(12 * k, 12 * k, 12 * k + 1, (12 * k + 12).min(59), 0.95);
            street(
                12 * k,
                (12 * k + 12).min(58),
                (12 * k + 12).min(59),
                (12 * k + 13).min(59),
                0.95,
            );
        }
        let last = (nx * nx - 1) as i64;
        let turns = |path: &[i64]| {
            straighten(&cost, nx, path, 5.0, 200)
                .iter()
                .filter(|&&k| k)
                .count()
        };
        let run = |turn| directed_path(&cost, nx, (0, 0, nx, nx), &[0], &[last], turn).unwrap();
        let (short, straight) = (run(0.0), run(40.0));
        assert_eq!((straight[0], straight[straight.len() - 1]), (0, last));
        assert!(turns(&short) > turns(&straight));
        // halfway down it is on the long street, not on the diagonal
        assert!((58..60).any(|x| straight.contains(&(30 * nx as i64 + x))));
        assert!(directed_path(&cost, nx, (0, 0, 20, 20), &[0], &[last], 1.0).is_none());
    }

    #[test]
    fn stairs_become_a_line_and_walls_stay_outside() {
        let nx = 40usize;
        // a staircase from (0, 0) to (30, 15)
        let mut path = vec![0i64];
        for k in 0..15i64 {
            path.extend([
                k * nx as i64 + 2 * k + 1,
                k * nx as i64 + 2 * k + 2,
                (k + 1) * nx as i64 + 2 * k + 2,
            ]);
        }
        let mut cost = vec![1.0f32; nx * 20];
        let kept = straighten(&cost, nx, &path, 5.0, 200);
        assert_eq!(kept.iter().filter(|&&k| k).count(), 2);
        // around the corner of a wall one turn is needed
        let corner: Vec<i64> = (0..30).chain((1..15).map(|j| j * nx as i64 + 29)).collect();
        for j in 1..20 {
            cost[j * nx..j * nx + 29].fill(1000.0);
        }
        let kept = straighten(&cost, nx, &corner, 5.0, 200);
        assert_eq!(kept.iter().filter(|&&k| k).count(), 3);
        assert!(kept[29]);
    }

    #[test]
    fn matches_brute_force() {
        let (nx, ny) = (37usize, 71usize);
        let mut seed = 7u64;
        for limit in [0u64, 1, 2, 5, 25, 26, 400, 100_000] {
            let mask: Vec<bool> = (0..nx * ny)
                .map(|_| {
                    seed = seed
                        .wrapping_mul(6364136223846793005)
                        .wrapping_add(1442695040888963407);
                    (seed >> 40) % 97 == 0
                })
                .collect();
            let got = cells_within(&mask, nx, limit);
            for (k, &cell) in got.iter().enumerate() {
                let expected = mask.iter().enumerate().any(|(m, &on)| {
                    let dx = (m % nx).abs_diff(k % nx) as u64;
                    let dy = (m / nx).abs_diff(k / nx) as u64;
                    on && dx * dx + dy * dy <= limit
                });
                assert_eq!(cell, expected, "limit {limit}, cell {k}");
            }
        }
        assert!(!cells_within(&[false; 12], 4, 9).contains(&true));
    }
}

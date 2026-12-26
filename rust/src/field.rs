//! Travel cost off the streets: fast marching from street cells of fixed cost, around buildings, then into them.

use std::cmp::Ordering;
use std::collections::BinaryHeap;

#[derive(Clone, Copy, PartialEq)]
struct Trial {
    time: f64,
    index: usize,
}

impl Eq for Trial {}

impl PartialOrd for Trial {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for Trial {
    fn cmp(&self, other: &Self) -> Ordering {
        // Only finite times enter the heap. Reverse both keys for a min-heap.
        other
            .time
            .partial_cmp(&self.time)
            .unwrap()
            .then_with(|| other.index.cmp(&self.index))
    }
}

struct Front<'a> {
    seeds: &'a [f64],
    nx: usize,
    step: f64,
    limit: f64,
    accepted: Vec<f64>,
    trial: Vec<f64>,
    source: Vec<usize>,
    heap: BinaryHeap<Trial>,
}

impl Front<'_> {
    #[inline]
    fn neighbors(&self, index: usize) -> [usize; 4] {
        let end = self.seeds.len();
        let col = index % self.nx;
        [
            if col > 0 { index - 1 } else { end },
            if col + 1 < self.nx { index + 1 } else { end },
            if index >= self.nx {
                index - self.nx
            } else {
                end
            },
            (index + self.nx).min(end),
        ]
    }

    #[inline]
    fn earlier(&self, a: usize, b: usize) -> bool {
        self.accepted[a] < self.accepted[b] || (self.accepted[a] == self.accepted[b] && a < b)
    }

    #[inline]
    fn offer(&mut self, index: usize) {
        let [left, right, up, down] = self.neighbors(index);
        let x = if self.earlier(left, right) {
            left
        } else {
            right
        };
        let y = if self.earlier(up, down) { up } else { down };
        let (first, second) = if self.earlier(x, y) { (x, y) } else { (y, x) };
        let low = self.accepted[first];
        if !low.is_finite() {
            return;
        }
        let gap = self.accepted[second] - low;
        let time = if gap < self.step {
            // Scale before squaring so very large or small steps stay representable.
            let ratio = gap / self.step;
            low + self.step * (0.5 * (ratio + (2.0 - ratio * ratio).sqrt()))
        } else {
            low + self.step
        };
        if time >= self.trial[index] || time > self.limit {
            return;
        }
        self.trial[index] = time;
        self.source[index] = self.source[first];
        self.heap.push(Trial { time, index });
    }

    #[inline]
    fn advance(&mut self, index: usize) {
        for neighbor in self.neighbors(index) {
            if self.trial[neighbor] != f64::NEG_INFINITY {
                self.offer(neighbor);
            }
        }
    }

    fn march(&mut self) {
        while let Some(Trial { time, index }) = self.heap.pop() {
            if time == self.trial[index] {
                self.trial[index] = f64::NEG_INFINITY;
                self.accepted[index] = time;
                self.advance(index);
            }
        }
    }
}

pub(crate) fn travel_field(
    seeds: &[f64],
    barriers: &[u8],
    nx: usize,
    step: f64,
    limit: f64,
    labels: Option<&[i32]>,
) -> (Vec<f64>, Option<Vec<i32>>) {
    let len = seeds.len();
    let mut front = Front {
        seeds,
        nx,
        step,
        limit,
        // The extra slot represents all out-of-grid neighbors.
        accepted: vec![f64::INFINITY; len + 1],
        trial: vec![f64::NEG_INFINITY; len + 1],
        source: vec![0; len],
        heap: BinaryHeap::new(),
    };
    for (index, (&seed, &barrier)) in seeds.iter().zip(barriers).enumerate() {
        if seed.is_nan() {
            if barrier == 0 {
                front.trial[index] = f64::INFINITY;
            }
        } else if seed <= limit {
            front.accepted[index] = seed;
            front.source[index] = index;
        }
    }
    for (index, &seed) in seeds.iter().enumerate() {
        if seed.is_finite() && seed <= limit {
            front.advance(index);
        }
    }
    front.march();

    // Only newly unlocked cells can start the second front.
    for (index, &barrier) in barriers.iter().enumerate() {
        if barrier == 1 && seeds[index].is_nan() {
            front.trial[index] = f64::INFINITY;
            front.offer(index);
        }
    }
    front.march();

    let mut cost = front.accepted;
    cost.pop();
    let labels = labels.map(|labels| {
        cost.iter()
            .zip(front.source)
            .map(|(time, source)| if time.is_finite() { labels[source] } else { -1 })
            .collect()
    });
    for time in &mut cost {
        if !time.is_finite() {
            *time = f64::NAN;
        }
    }
    (cost, labels)
}

#[cfg(test)]
mod tests {
    use super::travel_field;

    const INF: f64 = f64::INFINITY;
    const EMPTY: f64 = f64::NAN;

    #[test]
    fn point_source_is_symmetric_and_close_to_euclidean() {
        let side = 41;
        let center = side / 2;
        let mut seeds = vec![EMPTY; side * side];
        seeds[center * side + center] = 0.0;
        let (cost, labels) = travel_field(&seeds, &vec![0; seeds.len()], side, 1.0, INF, None);
        assert!(labels.is_none());
        assert_eq!(cost[center * side], center as f64);
        for row in 0..side {
            for col in 0..side {
                let time = cost[row * side + col];
                let distance = (row.abs_diff(center) as f64).hypot(col.abs_diff(center) as f64);
                assert!(time >= distance - 1e-12 && time <= distance + 1.1);
                assert_eq!(time, cost[col * side + row]);
                assert_eq!(time, cost[(side - 1 - row) * side + col]);
            }
        }
    }

    #[test]
    fn street_keeps_its_cost_and_resets_the_front_to_its_own_source() {
        let seeds = [0.0, EMPTY, 20.0, EMPTY];
        let (cost, labels) = travel_field(&seeds, &[0, 0, 2, 0], 4, 1.0, INF, Some(&[3, 0, 4, 0]));
        assert_eq!(cost, [0.0, 1.0, 20.0, 21.0]);
        assert_eq!(labels.unwrap(), [3, 3, 4, 4]);
    }

    #[test]
    fn front_goes_around_an_impassable_wall() {
        let mut seeds = [EMPTY; 15];
        seeds[5] = 0.0;
        let mut barriers = [0; 15];
        barriers[2] = 2;
        barriers[7] = 2;
        let (cost, _) = travel_field(&seeds, &barriers, 5, 1.0, INF, None);
        assert!(cost[7].is_nan());
        assert!(cost[9] > 5.0 && cost[9] < 6.0);
    }

    #[test]
    fn buildings_open_in_second_pass_but_water_stays_closed() {
        let mut seeds = [EMPTY; 25];
        seeds[10] = 0.0;
        let barriers = [
            0, 0, 0, 0, 0, //
            0, 1, 1, 1, 0, //
            0, 1, 0, 2, 0, //
            0, 1, 1, 1, 0, //
            0, 0, 0, 0, 0,
        ];
        let (cost, labels) = travel_field(&seeds, &barriers, 5, 1.0, INF, Some(&[7; 25]));
        let labels = labels.unwrap();
        assert_eq!(cost[11], 1.0);
        assert_eq!(cost[12], 2.0);
        assert_eq!(labels[12], 7);
        assert!(cost[13].is_nan());
        assert_eq!(labels[13], -1);
        assert!(cost[14] > 5.0);
    }

    #[test]
    fn limit_excludes_expensive_streets_and_stops_at_the_boundary() {
        let seeds = [0.0, EMPTY, 9.0, EMPTY, 3.0, EMPTY];
        let (cost, labels) = travel_field(&seeds, &[0, 0, 1, 1, 0, 0], 6, 1.0, 3.0, Some(&[4; 6]));
        assert_eq!(cost[..2], [0.0, 1.0]);
        assert_eq!(cost[4], 3.0);
        assert!([2, 3, 5].into_iter().all(|index| cost[index].is_nan()));
        assert_eq!(labels.unwrap(), [4, 4, -1, -1, 4, -1]);
    }

    #[test]
    fn equal_cost_uses_the_lower_neighbor_index() {
        let seeds = [0.0, EMPTY, 0.0];
        let (cost, labels) = travel_field(&seeds, &[0; 3], 3, 1.0, INF, Some(&[11, 0, 12]));
        assert_eq!(cost, [0.0, 1.0, 0.0]);
        assert_eq!(labels.unwrap(), [11, 11, 12]);
    }

    #[test]
    fn empty_grids_and_single_column() {
        for nx in [0, 5] {
            let (cost, labels) = travel_field(&[], &[], nx, 1.0, INF, Some(&[]));
            assert!(cost.is_empty());
            assert!(labels.unwrap().is_empty());
        }
        let (cost, _) = travel_field(&[EMPTY, 0.0, EMPTY, EMPTY], &[0; 4], 1, 1.0, INF, None);
        assert_eq!(cost, [1.0, 0.0, 1.0, 2.0]);
    }
}

// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Turning fitness values into offspring counts (plan §2.1).

/// Rank score of every individual, in `(0, 1]`.
///
/// The worst individual gets `1/P` and the best `1`. Tied values share the average of
/// their ranks. Only the order of the fitness values matters, so the scores do not
/// change when fitness is shifted or scaled, and negative values are fine.
/// The caller must have rejected non-finite values.
pub(crate) fn rank_scores(fitness: &[f64]) -> Vec<f64> {
    let n = fitness.len();
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| fitness[a].total_cmp(&fitness[b]).then(a.cmp(&b)));

    let mut scores = vec![0.0; n];
    let mut start = 0;
    while start < n {
        let mut end = start + 1;
        while end < n && fitness[order[end]] == fitness[order[start]] {
            end += 1;
        }
        // 1-based ranks start+1 ..= end share their average.
        let average_rank = (start + 1 + end) as f64 / 2.0;
        for &i in &order[start..end] {
            scores[i] = average_rank / n as f64;
        }
        start = end;
    }
    scores
}

/// Split `total` slots between groups in proportion to `shares`, with the
/// largest-remainder (Hamilton) method. The result always sums to `total`.
///
/// Each group first gets the floor of its quota. Remaining slots go to the largest
/// fractional parts; ties go to the larger share, then to the lower index. If every
/// share is zero, the groups are treated as equal.
pub(crate) fn apportion(shares: &[f64], total: usize) -> Vec<usize> {
    let k = shares.len();
    if k == 0 {
        return Vec::new();
    }
    let sum: f64 = shares.iter().sum();
    let shares: Vec<f64> = if sum > 0.0 {
        shares.to_vec()
    } else {
        vec![1.0; k]
    };
    let sum: f64 = shares.iter().sum();

    let quotas: Vec<f64> = shares.iter().map(|s| total as f64 * s / sum).collect();
    let mut slots: Vec<usize> = quotas.iter().map(|q| q.floor() as usize).collect();
    let fraction = |i: usize| quotas[i] - quotas[i].floor();

    // Groups ordered by who should receive a leftover slot first.
    let mut priority: Vec<usize> = (0..k).collect();
    priority.sort_by(|&a, &b| {
        fraction(b)
            .total_cmp(&fraction(a))
            .then(shares[b].total_cmp(&shares[a]))
            .then(a.cmp(&b))
    });

    let assigned: usize = slots.iter().sum();
    if assigned < total {
        for &i in priority.iter().cycle().take(total - assigned) {
            slots[i] += 1;
        }
    } else {
        // Rounding error can, in rare cases, over-assign by a slot or two.
        let mut excess = assigned - total;
        for &i in priority.iter().rev() {
            if excess == 0 {
                break;
            }
            let taken = slots[i].min(excess);
            slots[i] -= taken;
            excess -= taken;
        }
    }
    slots
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ranks_handle_ties_and_signs() {
        let s = rank_scores(&[-5.0, 3.0, 3.0, 0.0]);
        // sorted: -5 (rank 1), 0 (rank 2), 3, 3 (ranks 3, 4 → 3.5)
        assert_eq!(s, vec![1.0 / 4.0, 3.5 / 4.0, 3.5 / 4.0, 2.0 / 4.0]);
    }

    #[test]
    fn equal_fitness_gives_equal_scores() {
        let s = rank_scores(&[0.0; 5]);
        assert!(s.iter().all(|&x| x == 3.0 / 5.0));
    }

    #[test]
    fn ranks_ignore_shift_and_scale() {
        let a = [1.0, 7.0, -2.0, 4.0];
        let b: Vec<f64> = a.iter().map(|x| x * 1000.0 - 50.0).collect();
        assert_eq!(rank_scores(&a), rank_scores(&b));
    }

    #[test]
    fn apportion_sums_to_total() {
        for total in [0, 1, 7, 150, 1000] {
            for shares in [
                vec![1.0],
                vec![0.3, 0.3, 0.3],
                vec![0.9, 0.05, 0.05, 0.0],
                vec![0.0, 0.0],
                vec![1e-300, 1.0],
            ] {
                let slots = apportion(&shares, total);
                assert_eq!(slots.iter().sum::<usize>(), total, "{shares:?} {total}");
            }
        }
    }

    #[test]
    fn apportion_is_proportional_with_largest_remainder() {
        assert_eq!(apportion(&[1.0, 1.0, 1.0], 10), vec![4, 3, 3]);
        assert_eq!(apportion(&[3.0, 1.0], 10), vec![8, 2]); // 7.5 / 2.5: tie on fraction → larger share
        assert_eq!(apportion(&[0.0, 2.0], 5), vec![0, 5]);
    }
}

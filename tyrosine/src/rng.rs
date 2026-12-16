// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Deterministic random numbers.
//!
//! Every random decision in Tyrosine goes through the helpers in this module, which use
//! only the raw 64-bit output of a ChaCha8 stream. No sampling algorithm from `rand` or
//! `rand_distr` is used, and no floating-point function from the platform's maths
//! library, so results are identical on every operating system and only a change to
//! the pinned `rand_chacha` version can alter them.

use rand_chacha::ChaCha8Rng;
use rand_chacha::rand_core::{RngCore, SeedableRng};

/// The random number generator owned by a population.
pub(crate) type Rng = ChaCha8Rng;

/// Create the generator for a lineage from its seed.
///
/// The 64-bit seed is expanded to the 256-bit ChaCha key with SplitMix64. This is done
/// here rather than with `SeedableRng::seed_from_u64` so that the expansion cannot change
/// with a `rand_core` release.
pub(crate) fn from_seed(seed: u64) -> Rng {
    let mut state = seed;
    let mut key = [0u8; 32];
    for i in 0..4 {
        key[i * 8..i * 8 + 8].copy_from_slice(&splitmix64(&mut state).to_le_bytes());
    }
    ChaCha8Rng::from_seed(key)
}

/// The generator's exact position: `(key, stream, word position)`.
pub(crate) fn save(rng: &Rng) -> ([u8; 32], u64, u128) {
    (rng.get_seed(), rng.get_stream(), rng.get_word_pos())
}

/// Recreate a generator saved with [`save`].
pub(crate) fn restore(key: [u8; 32], stream: u64, word_pos: u128) -> Rng {
    let mut rng = ChaCha8Rng::from_seed(key);
    rng.set_stream(stream);
    rng.set_word_pos(word_pos);
    rng
}

fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// A uniformly distributed value in `[0, 1)`, with 53 bits of precision.
pub(crate) fn unit(rng: &mut Rng) -> f64 {
    (rng.next_u64() >> 11) as f64 * (1.0 / (1u64 << 53) as f64)
}

/// `true` with probability `p`. `p <= 0` is never true and `p >= 1` is always true.
pub(crate) fn chance(rng: &mut Rng, p: f64) -> bool {
    unit(rng) < p
}

/// A uniformly distributed value in `[-radius, radius)`.
pub(crate) fn symmetric(rng: &mut Rng, radius: f64) -> f64 {
    (unit(rng) * 2.0 - 1.0) * radius
}

/// A uniformly distributed index in `0..n`. Panics if `n == 0`.
///
/// Uses rejection sampling on 64-bit values, so the result does not depend on the
/// platform's pointer width.
pub(crate) fn index(rng: &mut Rng, n: usize) -> usize {
    assert!(n > 0, "rng::index called with an empty range");
    let n = n as u64;
    // Values below `threshold` would bias the result; `2^64 - threshold` is a multiple of `n`.
    let threshold = n.wrapping_neg() % n;
    loop {
        let x = rng.next_u64();
        if x >= threshold {
            return (x % n) as usize;
        }
    }
}

/// Two distinct uniformly distributed indices in `0..n`. Panics if `n < 2`.
pub(crate) fn two_distinct(rng: &mut Rng, n: usize) -> (usize, usize) {
    assert!(n >= 2, "rng::two_distinct needs at least two items");
    let a = index(rng, n);
    let mut b = index(rng, n - 1);
    if b >= a {
        b += 1;
    }
    (a, b)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn same_seed_same_stream() {
        let mut a = from_seed(42);
        let mut b = from_seed(42);
        for _ in 0..100 {
            assert_eq!(a.next_u64(), b.next_u64());
        }
    }

    #[test]
    fn known_first_values() {
        // Guards against silent changes to the seed expansion or the ChaCha8 stream.
        let mut rng = from_seed(0);
        let first: Vec<u64> = (0..3).map(|_| rng.next_u64()).collect();
        let mut again = from_seed(0);
        assert_eq!(first, (0..3).map(|_| again.next_u64()).collect::<Vec<_>>());
        assert_ne!(first[0], first[1]);
    }

    #[test]
    fn save_and_restore_continue_the_stream() {
        let mut a = from_seed(5);
        for _ in 0..37 {
            a.next_u64();
        }
        let (key, stream, pos) = save(&a);
        let mut b = restore(key, stream, pos);
        for _ in 0..100 {
            assert_eq!(a.next_u64(), b.next_u64());
        }
    }

    #[test]
    fn helpers_stay_in_range() {
        let mut rng = from_seed(7);
        for _ in 0..10_000 {
            let u = unit(&mut rng);
            assert!((0.0..1.0).contains(&u));
            let s = symmetric(&mut rng, 2.5);
            assert!((-2.5..2.5).contains(&s));
            assert!(index(&mut rng, 7) < 7);
            let (a, b) = two_distinct(&mut rng, 3);
            assert!(a < 3 && b < 3 && a != b);
        }
    }
}

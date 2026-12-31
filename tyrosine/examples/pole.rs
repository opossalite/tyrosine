// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Evolve a controller that balances two poles of different lengths on one cart (double
//! pole balancing *with* velocities), the benchmark of the NEAT paper.
//!
//! The network sees the cart's position and velocity and each pole's angle and angular
//! velocity (six inputs), and chooses the force on the cart (one output). The networks
//! are feed-forward, so the velocities have to be inputs. The harder version of the task
//! without velocities needs memory, and with it recurrent connections.
//!
//! Every individual gets its own cart, and all carts advance together: each time step is
//! one call to [`Lineage::activate_all_flat`]. Fitness is the number of time steps both poles stay
//! up. The paper requires 100 000 steps; to keep the example quick the default is fewer.
//!
//! Run with `cargo run --release --example pole [seed] [steps]`.

use tyrosine::{Lineage, LineageConfig, Project};

const POPULATION: usize = 150;
const MAX_GENERATIONS: u64 = 200;
const DEFAULT_STEPS: u32 = 1000; // 20 seconds of simulated time

// The cart and two poles, with the constants commonly used for this benchmark (the
// equations are Wieland's, 1991). Lengths are half-lengths.
const GRAVITY: f64 = -9.8;
const CART_MASS: f64 = 1.0;
const POLE_MASS: [f64; 2] = [0.1, 0.01];
const POLE_LENGTH: [f64; 2] = [0.5, 0.05];
const POLE_FRICTION: f64 = 0.000_002;
const FORCE: f64 = 10.0; // newtons, at most, in either direction
const DT: f64 = 0.01; // one integration step; a time step of the controller is two
const TRACK_LIMIT: f64 = 2.4;
const ANGLE_LIMIT: f64 = 36.0 * std::f64::consts::PI / 180.0;
/// The long pole starts 4° from upright; everything else starts at rest and centred.
const START_ANGLE: f64 = 4.0 * std::f64::consts::PI / 180.0;

/// `[x, x_dot, angle_1, angle_1_dot, angle_2, angle_2_dot]`
type State = [f64; 6];

/// The time derivative of the state under a force on the cart.
fn derivative(s: &State, force: f64) -> State {
    let mut push = force; // the force on the cart, plus what the poles push back with
    let mut mass = CART_MASS;
    let mut gravity_term = [0.0; 2];
    let mut friction_term = [0.0; 2];
    let mut cos = [0.0; 2];
    for i in 0..2 {
        let (angle, angle_dot) = (s[2 + 2 * i], s[3 + 2 * i]);
        let (sin_a, cos_a) = (libm::sin(angle), libm::cos(angle));
        let moment = POLE_LENGTH[i] * POLE_MASS[i];
        cos[i] = cos_a;
        gravity_term[i] = GRAVITY * sin_a;
        friction_term[i] = POLE_FRICTION * angle_dot / moment;
        push += moment * angle_dot * angle_dot * sin_a
            + 0.75 * POLE_MASS[i] * cos_a * (friction_term[i] + gravity_term[i]);
        mass += POLE_MASS[i] * (1.0 - 0.75 * cos_a * cos_a);
    }
    let x_acc = push / mass;
    let angle_acc =
        |i: usize| -0.75 * (x_acc * cos[i] + gravity_term[i] + friction_term[i]) / POLE_LENGTH[i];
    [s[1], x_acc, s[3], angle_acc(0), s[5], angle_acc(1)]
}

/// One step of the classic fourth-order Runge-Kutta method.
fn rk4(s: &State, force: f64) -> State {
    let shifted = |k: &State, factor: f64| -> State {
        let mut out = *s;
        for (o, d) in out.iter_mut().zip(k) {
            *o += factor * d;
        }
        out
    };
    let k1 = derivative(s, force);
    let k2 = derivative(&shifted(&k1, DT / 2.0), force);
    let k3 = derivative(&shifted(&k2, DT / 2.0), force);
    let k4 = derivative(&shifted(&k3, DT), force);
    let mut next = *s;
    for i in 0..6 {
        next[i] += DT / 6.0 * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i]);
    }
    next
}

/// Advance one control step (two integration steps) under the network's output in -1..1.
fn advance(s: &State, output: f64) -> State {
    let force = output * FORCE;
    rk4(&rk4(s, force), force)
}

fn standing(s: &State) -> bool {
    s[0].abs() < TRACK_LIMIT && s[2].abs() < ANGLE_LIMIT && s[4].abs() < ANGLE_LIMIT
}

/// The network's inputs: the state, scaled to roughly -1..1.
fn inputs(s: &State) -> [f64; 6] {
    [
        s[0] / TRACK_LIMIT,
        s[1] / 2.0,
        s[2] / ANGLE_LIMIT,
        s[3] / 2.0,
        s[4] / ANGLE_LIMIT,
        s[5] / 2.0,
    ]
}

/// The number of steps every individual keeps both poles up (at most `max_steps`).
fn evaluate(lineage: &Lineage, max_steps: u32) -> Vec<u32> {
    let mut states = vec![[0.0, 0.0, START_ANGLE, 0.0, 0.0, 0.0]; POPULATION];
    let mut alive = [true; POPULATION];
    let mut steps = vec![0; POPULATION];
    let mut flat_inputs = vec![0.0; POPULATION * 6];
    let mut outputs = vec![0.0; POPULATION];
    for _ in 0..max_steps {
        if !alive.iter().any(|&a| a) {
            break;
        }
        for (row, state) in flat_inputs.chunks_mut(6).zip(&states) {
            row.copy_from_slice(&inputs(state));
        }
        // One call moves every cart: row `i` goes to individual `i`.
        lineage
            .activate_all_flat(&flat_inputs, &mut outputs)
            .expect("sizes match");
        for i in 0..POPULATION {
            if alive[i] {
                states[i] = advance(&states[i], outputs[i]);
                alive[i] = standing(&states[i]);
                steps[i] += u32::from(alive[i]);
            }
        }
    }
    steps
}

fn main() {
    let mut args = std::env::args().skip(1);
    let seed = args.next().and_then(|s| s.parse().ok()).unwrap_or(1);
    let max_steps = args
        .next()
        .and_then(|s| s.parse().ok())
        .unwrap_or(DEFAULT_STEPS);
    let config = LineageConfig::new(6, 1)
        .population_size(POPULATION)
        .seed(seed);
    let project = Project::temporary().expect("a temporary folder");
    let mut lineage = project
        .create_lineage("pole", config)
        .expect("valid configuration");

    for _ in 0..MAX_GENERATIONS {
        let steps = evaluate(&lineage, max_steps);
        let best = *steps.iter().max().expect("a population is never empty");
        let current = lineage.current();
        println!(
            "generation {:3}: best {best:5} of {max_steps} steps, {:2} species",
            current.number(),
            current.species().len()
        );
        if best == max_steps {
            let winner = steps.iter().position(|&s| s == best).expect("it is there");
            let genome = current.individual(winner).expect("valid position").genome();
            println!(
                "solved in generation {}: the winner has {} connections and {} hidden nodes",
                current.number(),
                genome.connections.iter().filter(|c| c.enabled).count(),
                genome.nodes.len() - 6 - 1 - 1,
            );
            return;
        }
        let fitness: Vec<f64> = steps.iter().map(|&s| f64::from(s)).collect();
        lineage.evolve(&fitness).expect("finite fitness");
    }
    println!("not solved within {MAX_GENERATIONS} generations");
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_long_pole_falls_at_the_rate_physics_predicts() {
        // For small angles and no force, the long pole's angle grows like
        // theta0 * cosh(omega * t), with omega squared = 0.75 * g / half-length.
        let omega = (0.75 * 9.8 / POLE_LENGTH[0]).sqrt();
        let mut s = [0.0, 0.0, START_ANGLE, 0.0, 0.0, 0.0];
        for step in 1..=12 {
            s = advance(&s, 0.0);
            let t = f64::from(step) * 2.0 * DT;
            let predicted = START_ANGLE * (omega * t).cosh();
            assert!(
                (s[2] / predicted - 1.0).abs() < 0.10,
                "at {t}s the angle is {} but the small-angle model says {predicted}",
                s[2]
            );
        }
    }

    #[test]
    fn uncontrolled_poles_fall_and_pushes_move_the_cart() {
        // No force: the poles tip over within about a second.
        let mut s = [0.0, 0.0, START_ANGLE, 0.0, 0.0, 0.0];
        let mut steps = 0;
        while standing(&s) && steps < 1000 {
            s = advance(&s, 0.0);
            steps += 1;
        }
        // The short pole is whipped by the cart's motion and goes first.
        assert!(
            (10..50).contains(&steps),
            "something fell after {steps} steps"
        );
        assert!(s[4].abs() >= ANGLE_LIMIT && s[2].abs() < ANGLE_LIMIT);
        assert!(s[2] > 0.0 && s[4] > 0.0, "the poles fall the way they lean");

        // A push to the right moves the cart right and tilts the pole left (backwards).
        let at_rest = [0.0; 6];
        let pushed = advance(&at_rest, 1.0);
        assert!(pushed[0] > 0.0 && pushed[1] > 0.0);
        assert!(pushed[3] < 0.0 && pushed[5] < 0.0);
        // And left for the opposite.
        let pushed = advance(&at_rest, -1.0);
        assert!(pushed[0] < 0.0 && pushed[3] > 0.0);

        // Standing upright and still, nothing happens.
        assert_eq!(advance(&at_rest, 0.0), at_rest);
    }
}

// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Ancestry and descendants of an individual, from a lineage's evaluated generations.
//!
//! Families in NEAT are graphs, not trees: siblings mate, and an elite parents children
//! in many generations, so one ancestor is reached by many paths. [`Ancestry`] therefore
//! lists every ancestor once, keyed by ID, and [`AncestorRef`] walks the graph.
//!
//! Two facts keep the searches short. Parents always come from the generation before
//! their child's first one. And IDs are handed out in order, so the generation an
//! individual was born in can be found by binary search on the ID counter each
//! generation file stores, without reading every file.

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use serde::{Deserialize, Serialize};

use crate::error::TyrosineError;
use crate::population::{IndividualId, Parents};

/// The ancestors of one individual: see
/// [`Lineage::ancestry`](crate::Lineage::ancestry).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct Ancestry {
    /// The individual this is about.
    pub individual: IndividualId,
    /// Its parents.
    pub parents: Parents,
    /// The generation it was born in.
    pub first_generation: u64,
    /// The last evaluated generation it was alive in (later than `first_generation` for
    /// elites).
    pub last_generation: u64,
    /// Every ancestor found, once each.
    pub ancestors: BTreeMap<IndividualId, Ancestor>,
}

/// One ancestor in an [`Ancestry`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct Ancestor {
    /// Its parents.
    pub parents: Parents,
    /// The generation it was born in.
    pub first_generation: u64,
    /// The last evaluated generation it was alive in (later than `first_generation` for
    /// elites).
    pub last_generation: u64,
}

impl Ancestry {
    /// The individual itself, as the starting point for walking the family graph.
    pub fn root(&self) -> AncestorRef<'_> {
        AncestorRef {
            ancestry: self,
            id: self.individual,
        }
    }

    /// The ancestor with this ID, or the individual itself, if it is in this ancestry.
    pub fn get(&self, id: IndividualId) -> Option<AncestorRef<'_>> {
        (id == self.individual || self.ancestors.contains_key(&id))
            .then_some(AncestorRef { ancestry: self, id })
    }

    /// The ancestors alive in generation `generation`, by ascending ID.
    pub fn in_generation(&self, generation: u64) -> Vec<IndividualId> {
        self.ancestors
            .iter()
            .filter(|(_, a)| (a.first_generation..=a.last_generation).contains(&generation))
            .map(|(&id, _)| id)
            .collect()
    }

    /// Every generation that has ancestors alive in it, newest first, with those
    /// ancestors by ascending ID.
    pub fn by_generation(&self) -> Vec<(u64, Vec<IndividualId>)> {
        let first = self.ancestors.values().map(|a| a.first_generation).min();
        let last = self.ancestors.values().map(|a| a.last_generation).max();
        let (Some(first), Some(last)) = (first, last) else {
            return Vec::new();
        };
        (first..=last)
            .rev()
            .map(|g| (g, self.in_generation(g)))
            .filter(|(_, ids)| !ids.is_empty())
            .collect()
    }
}

/// A handle for walking an [`Ancestry`]: the individual or one of its ancestors.
#[derive(Debug, Clone, Copy)]
pub struct AncestorRef<'a> {
    ancestry: &'a Ancestry,
    id: IndividualId,
}

impl<'a> AncestorRef<'a> {
    /// Its ID.
    pub fn id(&self) -> IndividualId {
        self.id
    }

    /// The generation it was born in.
    pub fn first_generation(&self) -> u64 {
        self.lifetime().1
    }

    /// The last evaluated generation it was alive in.
    pub fn last_generation(&self) -> u64 {
        self.lifetime().2
    }

    /// The IDs of its parents, whether or not they are in this ancestry.
    pub fn parent_ids(&self) -> Parents {
        self.lifetime().0
    }

    /// Its parents that are in this ancestry. With
    /// [`ancestry_within`](crate::Lineage::ancestry_within), parents older than the
    /// window are left out; [`parent_ids`](AncestorRef::parent_ids) still names them.
    pub fn parents(&self) -> impl Iterator<Item = AncestorRef<'a>> + 'a {
        let ancestry = self.ancestry;
        self.parent_ids()
            .ids()
            .filter(move |id| ancestry.ancestors.contains_key(id))
            .map(move |id| AncestorRef { ancestry, id })
    }

    fn lifetime(&self) -> (Parents, u64, u64) {
        if self.id == self.ancestry.individual {
            let a = self.ancestry;
            (a.parents, a.first_generation, a.last_generation)
        } else {
            let a = &self.ancestry.ancestors[&self.id];
            (a.parents, a.first_generation, a.last_generation)
        }
    }
}

impl Parents {
    /// The parents' IDs: none, one or two.
    pub fn ids(&self) -> impl Iterator<Item = IndividualId> + use<> {
        let ids = match *self {
            Parents::None => [None, None],
            Parents::One(a) => [Some(a), None],
            Parents::Two(a, b) => [Some(a), Some(b)],
        };
        ids.into_iter().flatten()
    }
}

/// What ancestry needs from one evaluated generation.
pub(crate) struct GenerationIds {
    /// The ID counter after this generation was created: every ID below it was born in
    /// this generation or before.
    pub next_individual_id: u64,
    /// Every individual, with its parents.
    pub individuals: Vec<(IndividualId, Parents)>,
}

/// Reads evaluated generations for the searches below, each at most once.
pub(crate) struct Reader<'r> {
    num_evaluated: u64,
    read: &'r mut dyn FnMut(u64) -> Result<GenerationIds, TyrosineError>,
    cache: BTreeMap<u64, GenerationIds>,
    lineage: &'r str,
}

impl<'r> Reader<'r> {
    pub(crate) fn new(
        lineage: &'r str,
        num_evaluated: u64,
        read: &'r mut dyn FnMut(u64) -> Result<GenerationIds, TyrosineError>,
    ) -> Self {
        Reader {
            num_evaluated,
            read,
            cache: BTreeMap::new(),
            lineage,
        }
    }

    fn get(&mut self, generation: u64) -> Result<&GenerationIds, TyrosineError> {
        if !self.cache.contains_key(&generation) {
            let ids = (self.read)(generation)?;
            self.cache.insert(generation, ids);
        }
        Ok(&self.cache[&generation])
    }

    fn not_found(&self, individual: IndividualId) -> TyrosineError {
        TyrosineError::IndividualNotFound {
            lineage: self.lineage.to_owned(),
            individual,
        }
    }

    fn corrupt(&self, message: String) -> TyrosineError {
        TyrosineError::Corrupt {
            path: format!("lineages/{}/generations", self.lineage),
            message,
        }
    }

    /// The generation `id` was born in: the first whose ID counter is above it.
    fn birth(&mut self, id: IndividualId) -> Result<u64, TyrosineError> {
        let (mut low, mut high) = (0, self.num_evaluated);
        while low < high {
            let mid = low + (high - low) / 2;
            if id < self.get(mid)?.next_individual_id {
                high = mid;
            } else {
                low = mid + 1;
            }
        }
        if low == self.num_evaluated {
            return Err(self.not_found(id));
        }
        if !self.get(low)?.individuals.iter().any(|&(i, _)| i == id) {
            return Err(self.corrupt(format!(
                "individual {id} was born in generation {low} but is not in it"
            )));
        }
        Ok(low)
    }

    /// Extend each of `ids`' lifetimes generation by generation, in `generations` order,
    /// for as long as it is still present. Elites are present in consecutive
    /// generations, so the first generation without an ID ends its search.
    fn extend(
        &mut self,
        ids: BTreeSet<IndividualId>,
        generations: impl Iterator<Item = u64>,
        mut record: impl FnMut(IndividualId, u64),
    ) -> Result<(), TyrosineError> {
        let mut alive = ids;
        for g in generations {
            if alive.is_empty() {
                break;
            }
            let present: BTreeSet<IndividualId> =
                self.get(g)?.individuals.iter().map(|&(i, _)| i).collect();
            alive.retain(|id| present.contains(id));
            for &id in &alive {
                record(id, g);
            }
        }
        Ok(())
    }

    /// The ancestry of `id`: every ancestor if `generations_back` is `None`, otherwise
    /// only those alive in the `generations_back` generations before `id`'s first one.
    pub(crate) fn ancestry(
        &mut self,
        id: IndividualId,
        generations_back: Option<u64>,
    ) -> Result<Ancestry, TyrosineError> {
        let born = self.birth(id)?;
        let start = generations_back.map_or(0, |n| born.saturating_sub(n));

        // Who was alive in the window, with parents and the generations seen in it.
        let mut life: BTreeMap<IndividualId, (Parents, u64, u64)> = BTreeMap::new();
        for g in start..=born {
            for &(i, parents) in &self.get(g)?.individuals {
                life.entry(i)
                    .and_modify(|l| l.2 = g)
                    .or_insert((parents, g, g));
            }
        }

        // Walk up from `id`. The parents of an individual first seen in generation g are
        // alive in g − 1, so they are in the window only if g − 1 ≥ start. An
        // individual first seen at `start` may have been born earlier: its parents are
        // outside the window either way.
        let root_parents = life[&id].0;
        let mut ancestors: BTreeMap<IndividualId, Ancestor> = BTreeMap::new();
        let mut queue: VecDeque<IndividualId> = VecDeque::new();
        if born > start {
            queue.extend(root_parents.ids());
        }
        while let Some(a) = queue.pop_front() {
            if ancestors.contains_key(&a) {
                continue;
            }
            let Some(&(parents, first, last)) = life.get(&a) else {
                return Err(self.corrupt(format!(
                    "individual {a} is a parent but is not in the generation before its child"
                )));
            };
            ancestors.insert(
                a,
                Ancestor {
                    parents,
                    first_generation: first,
                    last_generation: last,
                },
            );
            if first > start {
                queue.extend(parents.ids());
            }
        }

        // Lifetimes reaching outside the window: elites first seen at its start may be
        // older, and anyone alive at its end may live on.
        let older: BTreeSet<IndividualId> = ancestors
            .iter()
            .filter(|(_, a)| a.first_generation == start)
            .map(|(&i, _)| i)
            .collect();
        self.extend(older, (0..start).rev(), |i, g| {
            ancestors.get_mut(&i).expect("an ancestor").first_generation = g;
        })?;
        let mut last_generation = born;
        let mut living: BTreeSet<IndividualId> = ancestors
            .iter()
            .filter(|(_, a)| a.last_generation == born)
            .map(|(&i, _)| i)
            .collect();
        living.insert(id);
        self.extend(living, born + 1..self.num_evaluated, |i, g| {
            if i == id {
                last_generation = g;
            } else {
                ancestors.get_mut(&i).expect("an ancestor").last_generation = g;
            }
        })?;

        Ok(Ancestry {
            individual: id,
            parents: root_parents,
            first_generation: born,
            last_generation,
            ancestors,
        })
    }

    /// Every evaluated individual descending from `id`, in order of first appearance.
    pub(crate) fn descendants(
        &mut self,
        id: IndividualId,
    ) -> Result<Vec<IndividualId>, TyrosineError> {
        let born = self.birth(id)?;
        let mut seen = BTreeSet::new();
        let mut found = BTreeSet::from([id]);
        let mut descendants = Vec::new();
        for g in born..self.num_evaluated {
            let individuals = self.get(g)?.individuals.clone();
            for (i, parents) in individuals {
                if !seen.insert(i) {
                    continue; // an elite seen in an earlier generation
                }
                if parents.ids().any(|p| found.contains(&p)) {
                    found.insert(i);
                    descendants.push(i);
                }
            }
        }
        Ok(descendants)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A hand-made family over five generations (IDs in brackets are elites carried on):
    ///
    /// ```text
    /// gen 0: 0 1 2 3            next id 4
    /// gen 1: [0] 4(0,1) 5(2) 6(1,3)   next id 7
    /// gen 2: [0] 7(4,5) 8(0) 9(6)     next id 10
    /// gen 3: [0] 10(7,8) 11(9) 12(8)  next id 13
    /// gen 4: [10] 13(10,0) 14(11) 15(12) next id 16
    /// ```
    fn family() -> Vec<GenerationIds> {
        use Parents::{None as N, One, Two};
        let g = |next, individuals: Vec<(u64, Parents)>| GenerationIds {
            next_individual_id: next,
            individuals,
        };
        vec![
            g(4, vec![(0, N), (1, N), (2, N), (3, N)]),
            g(7, vec![(0, N), (4, Two(0, 1)), (5, One(2)), (6, Two(1, 3))]),
            g(10, vec![(0, N), (7, Two(4, 5)), (8, One(0)), (9, One(6))]),
            g(
                13,
                vec![(0, N), (10, Two(7, 8)), (11, One(9)), (12, One(8))],
            ),
            g(
                16,
                vec![
                    (10, Two(7, 8)),
                    (13, Two(10, 0)),
                    (14, One(11)),
                    (15, One(12)),
                ],
            ),
        ]
    }

    fn with_reader<T>(f: impl FnOnce(&mut Reader<'_>) -> T) -> (T, usize) {
        let gens = family();
        let mut reads = 0;
        let mut read = |g: u64| {
            reads += 1;
            let src = &gens[g as usize];
            Ok(GenerationIds {
                next_individual_id: src.next_individual_id,
                individuals: src.individuals.clone(),
            })
        };
        let mut reader = Reader::new("000001", gens.len() as u64, &mut read);
        let result = f(&mut reader);
        drop(reader);
        (result, reads)
    }

    /// Every ancestor by walking parents with no window, as a reference.
    fn brute_force(id: IndividualId) -> BTreeSet<IndividualId> {
        let mut parents = BTreeMap::new();
        for g in family() {
            for (i, p) in g.individuals {
                parents.insert(i, p);
            }
        }
        let mut out = BTreeSet::new();
        let mut stack: Vec<_> = parents[&id].ids().collect();
        while let Some(a) = stack.pop() {
            if out.insert(a) {
                stack.extend(parents[&a].ids());
            }
        }
        out
    }

    #[test]
    fn full_ancestry_matches_a_brute_force_walk() {
        for id in 0..16 {
            let (ancestry, _) = with_reader(|r| r.ancestry(id, None));
            let ancestry = ancestry.unwrap();
            let found: BTreeSet<_> = ancestry.ancestors.keys().copied().collect();
            assert_eq!(found, brute_force(id), "individual {id}");
        }
    }

    #[test]
    fn lifetimes_and_generations() {
        let (ancestry, _) = with_reader(|r| r.ancestry(13, None));
        let a = ancestry.unwrap();
        assert_eq!((a.first_generation, a.last_generation), (4, 4));
        assert_eq!(a.parents, Parents::Two(10, 0));
        // 0 is an elite from generation 0 to 3; 10 lives on into generation 4.
        assert_eq!(
            (
                a.ancestors[&0].first_generation,
                a.ancestors[&0].last_generation
            ),
            (0, 3)
        );
        assert_eq!(
            (
                a.ancestors[&10].first_generation,
                a.ancestors[&10].last_generation
            ),
            (3, 4)
        );
        assert_eq!(a.in_generation(3), vec![0, 10]);
        assert_eq!(a.in_generation(2), vec![0, 7, 8]);
        assert_eq!(a.by_generation()[0], (4, vec![10]));
        assert_eq!(a.by_generation().last().unwrap(), &(0, vec![0, 1, 2]));
        // Walking the graph by handles reaches every ancestor.
        let mut seen = BTreeSet::new();
        let mut stack = vec![a.root()];
        while let Some(x) = stack.pop() {
            for p in x.parents() {
                if seen.insert(p.id()) {
                    stack.push(p);
                }
            }
        }
        assert_eq!(seen, a.ancestors.keys().copied().collect());
    }

    #[test]
    fn a_window_keeps_only_recent_ancestors_with_true_lifetimes() {
        let (full, _) = with_reader(|r| r.ancestry(13, None));
        let full = full.unwrap();
        for back in 0..6 {
            let (window, _) = with_reader(|r| r.ancestry(13, Some(back)));
            let window = window.unwrap();
            let start = 4u64.saturating_sub(back);
            // Exactly the ancestors alive in [start, 3], with their full lifetimes.
            let expected: BTreeMap<_, _> = full
                .ancestors
                .iter()
                .filter(|(_, a)| a.last_generation >= start && a.first_generation < 4)
                .filter(|&(&i, _)| back > 0 && reaches_within(&full, i, start))
                .map(|(&i, &a)| (i, a))
                .collect();
            assert_eq!(window.ancestors, expected, "{back} generations back");
        }
        // Old ancestors' parents are named but not followed.
        let (window, _) = with_reader(|r| r.ancestry(13, Some(1)));
        let window = window.unwrap();
        let ten = window.get(10).unwrap();
        assert_eq!(ten.parent_ids(), Parents::Two(7, 8));
        assert_eq!(ten.parents().count(), 0);
    }

    /// Whether `id` is reachable from 13 through individuals whose parents are in
    /// the window: what a windowed search can find.
    fn reaches_within(full: &Ancestry, id: IndividualId, start: u64) -> bool {
        let mut stack: Vec<IndividualId> = full.parents.ids().collect();
        let mut seen = BTreeSet::new();
        while let Some(a) = stack.pop() {
            if a == id {
                return true;
            }
            if seen.insert(a) && full.ancestors[&a].first_generation > start {
                stack.extend(full.ancestors[&a].parents.ids());
            }
        }
        false
    }

    #[test]
    fn a_short_window_reads_few_files() {
        // 15 was born in generation 4. The binary search reads generations 2, 4 and 3;
        // the window needs 3 and 4, and generation 2 (to see that 15's parent 12 was
        // born in 3), all already read. An elite ancestor would make it read back as
        // far as the elite lived.
        let (_, reads) = with_reader(|r| r.ancestry(15, Some(1)));
        assert_eq!(reads, 3);
    }

    #[test]
    fn descendants_in_order_of_appearance() {
        let (d, _) = with_reader(|r| r.descendants(8));
        assert_eq!(d.unwrap(), vec![10, 12, 13, 15]);
        let (d, _) = with_reader(|r| r.descendants(15));
        assert_eq!(d.unwrap(), Vec::<u64>::new());
    }

    #[test]
    fn unknown_individuals_are_not_found() {
        let (a, _) = with_reader(|r| r.ancestry(16, None));
        assert!(matches!(
            a,
            Err(TyrosineError::IndividualNotFound { individual: 16, .. })
        ));
        let (d, _) = with_reader(|r| r.descendants(99));
        assert!(matches!(d, Err(TyrosineError::IndividualNotFound { .. })));
    }
}

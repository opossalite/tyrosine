// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! `manifest.msgpack`: a rebuildable index of the lineages in a project.
//!
//! The manifest is only a cache. It is updated (best effort) after every commit, and
//! rebuilt by scanning `lineages/` whenever it is missing or unreadable, so a lost or
//! corrupt manifest never causes an error. [`Project::lineages`](crate::Project::lineages)
//! uses an entry only when it agrees with the generation files on disk, so a stale
//! manifest never shows up there; external tools can read it to list lineages cheaply.
//!
//! With several processes writing different lineages at once, an update can be lost.
//! The entry is then stale until that lineage's next commit; the lineage's own files are
//! never affected.

use crate::lineage::{newest_generation, read_summary};
use crate::persist::{self, v1};
use crate::storage::Storage;

pub(crate) const PATH: &str = "manifest.msgpack";

/// Record `entry` in the manifest, rebuilding the manifest first if it is unusable.
/// Failures are ignored: the manifest is only a cache.
pub(crate) fn update(storage: &dyn Storage, entry: v1::ManifestEntry) {
    let mut file = read(storage).unwrap_or_else(|| rebuild(storage));
    file.lineages.retain(|e| e.id != entry.id);
    file.lineages.push(entry);
    file.lineages.sort_by(|a, b| a.id.cmp(&b.id));
    let _ = storage.write_atomic(PATH, &persist::encode_named(persist::KIND_MANIFEST, &file));
}

/// Forget a deleted lineage. Failures are ignored, like in [`update`].
pub(crate) fn remove(storage: &dyn Storage, id: &str) {
    let mut file = read(storage).unwrap_or_else(|| rebuild(storage));
    file.lineages.retain(|e| e.id != id);
    let _ = storage.write_atomic(PATH, &persist::encode_named(persist::KIND_MANIFEST, &file));
}

/// The manifest, if it exists and is valid.
pub(crate) fn read(storage: &dyn Storage) -> Option<v1::ManifestFile> {
    let bytes = storage.read(PATH).ok()??;
    persist::decode(persist::KIND_MANIFEST, &bytes).ok()
}

/// Build the manifest from what is on disk. Lineage folders that cannot be read are
/// left out.
pub(crate) fn rebuild(storage: &dyn Storage) -> v1::ManifestFile {
    let mut lineages = Vec::new();
    for id in storage.list("lineages").unwrap_or_default() {
        let Ok(Some(bytes)) = storage.read(&format!("lineages/{id}/lineage.msgpack")) else {
            continue;
        };
        if persist::decode::<v1::LineageFile>(persist::KIND_LINEAGE, &bytes).is_err() {
            continue;
        }
        let Ok(newest) = newest_generation(storage, &id) else {
            continue;
        };
        let summary = newest.and_then(|g| read_summary(storage, &id, g).ok());
        lineages.push(v1::ManifestEntry {
            num_evaluated: newest.map_or(0, |g| g + 1),
            best_fitness: summary.as_ref().map(|s| s.best_fitness),
            best_species: summary.as_ref().map(|s| s.best_species),
            id,
        });
    }
    lineages.sort_by(|a, b| a.id.cmp(&b.id));
    v1::ManifestFile { lineages }
}

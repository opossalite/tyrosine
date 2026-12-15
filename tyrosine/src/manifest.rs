// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! `manifest.msgpack`: a rebuildable index of the runs under a persistence root.
//!
//! The manifest is only a cache. It is updated (best effort) after every commit, and
//! rebuilt by scanning `runs/` whenever it is missing or unreadable, so a lost or corrupt
//! manifest never causes an error. Nothing in the library reads it back for correctness:
//! [`History`](crate::History) always reports what is actually on disk. It exists so that
//! external tools can list runs cheaply.
//!
//! With several processes writing different runs at once, an update can be lost. The
//! entry is then stale until that run's next commit; the run's own files are never
//! affected.

use crate::persist::{self, v1};
use crate::storage::Storage;

pub(crate) const PATH: &str = "manifest.msgpack";

/// Record `entry` in the manifest, rebuilding the manifest first if it is unusable.
/// Failures are ignored: the manifest is only a cache.
pub(crate) fn update(storage: &dyn Storage, entry: v1::ManifestEntry) {
    let mut file = read(storage).unwrap_or_else(|| rebuild(storage));
    file.runs.retain(|e| e.id != entry.id);
    file.runs.push(entry);
    file.runs.sort_by(|a, b| a.id.cmp(&b.id));
    let _ = storage.write_atomic(PATH, &persist::encode_named(persist::KIND_MANIFEST, &file));
}

/// The manifest, if it exists and is valid.
pub(crate) fn read(storage: &dyn Storage) -> Option<v1::ManifestFile> {
    let bytes = storage.read(PATH).ok()??;
    persist::decode(persist::KIND_MANIFEST, &bytes).ok()
}

/// Build the manifest from what is on disk. Run directories that cannot be read are
/// left out.
pub(crate) fn rebuild(storage: &dyn Storage) -> v1::ManifestFile {
    let mut runs = Vec::new();
    for id in storage.list("runs").unwrap_or_default() {
        let dir = format!("runs/{id}");
        let Ok(Some(bytes)) = storage.read(&format!("{dir}/run.msgpack")) else {
            continue;
        };
        if persist::decode::<v1::RunFile>(persist::KIND_RUN, &bytes).is_err() {
            continue;
        }
        let latest_generation = storage
            .list(&format!("{dir}/generations"))
            .unwrap_or_default()
            .iter()
            .filter_map(|n| persist::parse_generation_file_name(n))
            .max();
        let has_working = matches!(storage.read(&format!("{dir}/working.msgpack")), Ok(Some(_)));
        runs.push(v1::ManifestEntry {
            id,
            latest_generation,
            finalized: latest_generation.is_some() && !has_working,
        });
    }
    runs.sort_by(|a, b| a.id.cmp(&b.id));
    v1::ManifestFile { runs }
}

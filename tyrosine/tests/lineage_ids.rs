// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Lineage IDs are chosen by callers (the server's clients), so they must never be able
//! to reach files outside `lineages/`.

use tyrosine::{LineageConfig, Project, TyrosineError};

fn is_not_found<T>(result: Result<T, TyrosineError>) -> bool {
    matches!(result, Err(TyrosineError::LineageNotFound { .. }))
}

#[test]
fn ids_that_are_not_plain_names_never_find_a_lineage() {
    let base = std::env::temp_dir().join(format!("tyrosine-ids-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    let root = base.join("root");

    let project = Project::open(&root).unwrap();
    let mut lineage = project
        .create_lineage(LineageConfig::new(2, 1).population_size(10).seed(1))
        .unwrap();
    lineage.evolve(&[1.0; 10]).unwrap();
    drop(lineage);

    // A complete, valid lineage folder in a place that `lineages/<id>` could only reach
    // with `..`.
    copy_dir(&root.join("lineages/000001"), &root.join("decoy"));
    copy_dir(&root.join("lineages/000001"), &base.join("outside"));

    for id in [
        "../decoy",
        "../../outside",
        "..",
        ".",
        "",
        "a/b",
        "a\\b",
        "C:",
        "000001/..",
        "000001\0",
        &"x".repeat(65),
    ] {
        assert!(is_not_found(project.lineage(id)), "open {id:?}");
        assert!(is_not_found(project.inspect_lineage(id)), "inspect {id:?}");
    }
    // The decoys were not touched: opening would have locked them.
    assert!(!root.join("decoy/lineage.lock").exists());
    assert!(!base.join("outside/lineage.lock").exists());
    // Real IDs still work.
    assert!(project.lineage("000001").is_ok());

    std::fs::remove_dir_all(&base).unwrap();
}

fn copy_dir(from: &std::path::Path, to: &std::path::Path) {
    std::fs::create_dir_all(to).unwrap();
    for entry in std::fs::read_dir(from).unwrap() {
        let entry = entry.unwrap();
        let target = to.join(entry.file_name());
        if entry.file_type().unwrap().is_dir() {
            copy_dir(&entry.path(), &target);
        } else if entry.file_name() != "lineage.lock" {
            std::fs::copy(entry.path(), target).unwrap();
        }
    }
}

#[test]
fn a_folder_with_the_largest_number_is_an_error_not_a_panic() {
    let project = Project::temporary().unwrap();
    std::fs::create_dir_all(project.path().join("lineages").join(u64::MAX.to_string())).unwrap();
    assert!(matches!(
        project.create_lineage(LineageConfig::new(2, 1).population_size(10)),
        Err(TyrosineError::Persistence { .. })
    ));
}

// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Run IDs are chosen by callers (the server's clients), so they must never be able to
//! reach files outside `runs/`.

use tyrosine::{NeatConfig, Project, RunConfig, TyrosineError};

fn is_not_found<T>(result: Result<T, TyrosineError>) -> bool {
    matches!(result, Err(TyrosineError::RunNotFound { .. }))
}

#[test]
fn ids_that_are_not_plain_names_never_find_a_run() {
    let base = std::env::temp_dir().join(format!("tyrosine-ids-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    let root = base.join("root");

    let config = RunConfig {
        num_inputs: 2,
        num_outputs: 1,
        population_size: 10,
        seed: 1,
        neat: NeatConfig::default(),
    };
    let mut run = Project::open_or_create(root.clone())
        .unwrap()
        .create_run(config)
        .unwrap();
    run.evolve(&[1.0; 10]).unwrap();
    drop(run);

    // A complete, valid run directory in a place that `runs/<id>` could only reach with `..`.
    copy_dir(&root.join("runs/000001"), &root.join("decoy"));
    copy_dir(&root.join("runs/000001"), &base.join("outside"));

    let history = Project::open(&root).unwrap();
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
        assert!(
            is_not_found(Project::open(&root).unwrap().open_run(id)),
            "open {id:?}"
        );
        assert!(
            is_not_found(Project::open(&root).unwrap().fork_run(id, 0)),
            "fork {id:?}"
        );
        assert!(is_not_found(history.generations(id)), "generations {id:?}");
        assert!(is_not_found(history.generation(id, 0)), "generation {id:?}");
        assert!(is_not_found(history.lineage(id, 0)), "lineage {id:?}");
    }
    // The decoys were not touched: opening would have locked and repaired them.
    assert!(!root.join("decoy/run.lock").exists());
    assert!(!base.join("outside/run.lock").exists());
    // Real IDs still work.
    assert!(Project::open(&root).unwrap().open_run("000001").is_ok());

    std::fs::remove_dir_all(&base).unwrap();
}

fn copy_dir(from: &std::path::Path, to: &std::path::Path) {
    std::fs::create_dir_all(to).unwrap();
    for entry in std::fs::read_dir(from).unwrap() {
        let entry = entry.unwrap();
        let target = to.join(entry.file_name());
        if entry.file_type().unwrap().is_dir() {
            copy_dir(&entry.path(), &target);
        } else if entry.file_name() != "run.lock" {
            std::fs::copy(entry.path(), target).unwrap();
        }
    }
}

#[test]
fn a_folder_with_the_largest_number_is_an_error_not_a_panic() {
    let root = std::env::temp_dir().join(format!("tyrosine-ids-max-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    let project = Project::open_or_create(root.clone()).unwrap();
    std::fs::create_dir_all(root.join("runs").join(u64::MAX.to_string())).unwrap();
    assert!(matches!(
        project.create_run(RunConfig::new(2, 1).population(10)),
        Err(TyrosineError::Persistence {
            committed: false,
            ..
        })
    ));
    std::fs::remove_dir_all(&root).unwrap();
}

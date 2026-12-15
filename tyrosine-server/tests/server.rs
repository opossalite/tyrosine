// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! End-to-end tests over real local sockets. Wherever a reply carries library data, it is
//! compared with the same call made directly on the library.

mod common;

use std::time::Duration;

use common::{
    Client, PROJECT, Scratch, TestServer, assert_error, config, fitness_of, inputs, outputs,
};
use tyrosine::{Project, Run};
use tyrosine_server::protocol::{
    ClientMessage, ErrorLayer, MAX_FRAME_BYTES, Op, PROTOCOL_VERSION, Reply, ServerMessage, encode,
};

use ErrorLayer::{Application, Protocol};

fn create_persistent(client: &mut Client, seed: u64) -> String {
    match client.call(Op::CreateRun {
        project: PROJECT.into(),
        config: config(seed),
    }) {
        Ok(Reply::RunId(id)) => id,
        other => panic!("expected a run ID, got {other:?}"),
    }
}

/// Evolve the server's run and a direct run once, with the same fitness.
fn evolve_both(client: &mut Client, direct: &mut Run, salt: f64) {
    let config = direct.info().config;
    let input = inputs(&config, salt);
    let (rows, values) = outputs(client.call(Op::Activate {
        inputs: input.clone(),
    }));
    let mut expected = vec![0.0; values.len()];
    direct.activate_flat(&input, &mut expected).unwrap();
    assert_eq!(
        (rows as usize, &values),
        (config.population_size, &expected)
    );

    let fitness = fitness_of(&values, config.num_outputs);
    assert_eq!(
        client.call(Op::Evolve {
            fitness: fitness.clone()
        }),
        Ok(Reply::Done)
    );
    direct.evolve(&fitness).unwrap();
}

fn assert_same_population(client: &mut Client, direct: &Run) {
    assert_eq!(client.call(Op::Info), Ok(Reply::Info(direct.info())));
    assert_eq!(
        client.call(Op::Individuals),
        Ok(Reply::Individuals(direct.individuals()))
    );
    assert_eq!(
        client.call(Op::Species),
        Ok(Reply::Species(direct.species()))
    );
}

// ---------------------------------------------------------------------------------
// Connection and protocol
// ---------------------------------------------------------------------------------

#[test]
fn the_handshake_returns_the_versions() {
    let server = TestServer::start();
    let mut client = Client::connect(&server.socket);
    client.send(&ClientMessage::Hello {
        protocol_version: PROTOCOL_VERSION,
        client_name: "test".into(),
    });
    assert_eq!(
        client.read(),
        Some(ServerMessage::Welcome {
            protocol_version: PROTOCOL_VERSION,
            server_version: env!("CARGO_PKG_VERSION").into(),
        })
    );
}

#[test]
fn a_different_protocol_version_is_refused_and_the_connection_closed() {
    let server = TestServer::start();
    let mut client = Client::connect(&server.socket);
    client.send(&ClientMessage::Hello {
        protocol_version: PROTOCOL_VERSION + 1,
        client_name: "future".into(),
    });
    match client.read() {
        Some(ServerMessage::Response { id: 0, result }) => {
            assert_error(result, Protocol, "version_mismatch");
        }
        other => panic!("unexpected {other:?}"),
    }
    client.assert_closed();
}

#[test]
fn a_request_before_hello_is_refused_and_the_connection_closed() {
    let server = TestServer::start();
    let mut client = Client::connect(&server.socket);
    client.send(&ClientMessage::Request {
        id: 42,
        op: Op::ListRuns {
            project: PROJECT.into(),
        },
    });
    match client.read() {
        Some(ServerMessage::Response { id: 42, result }) => {
            assert_error(result, Protocol, "expected_hello");
        }
        other => panic!("unexpected {other:?}"),
    }
    client.assert_closed();
}

#[test]
fn garbage_before_hello_closes_the_connection() {
    let server = TestServer::start();
    let mut client = Client::connect(&server.socket);
    client.write_raw(&[0, 0, 0, 3, 0xc1, 0xc1, 0xc1]);
    match client.read() {
        Some(ServerMessage::Response { id: 0, result }) => {
            assert_error(result, Protocol, "bad_message");
        }
        other => panic!("unexpected {other:?}"),
    }
    client.assert_closed();
}

#[test]
fn an_oversized_frame_is_refused_and_the_connection_closed() {
    let server = TestServer::start();
    let mut client = server.client();
    // Only the header is sent: the server must refuse before waiting for the payload.
    client.write_raw(&(MAX_FRAME_BYTES + 1).to_be_bytes());
    match client.read() {
        Some(ServerMessage::Response { id: 0, result }) => {
            assert_error(result, Protocol, "frame_too_large");
        }
        other => panic!("unexpected {other:?}"),
    }
    client.assert_closed();
    // The server is unaffected.
    assert!(
        server
            .client()
            .call(Op::ListRuns {
                project: PROJECT.into()
            })
            .is_ok()
    );
}

#[test]
fn bad_messages_get_an_error_and_the_session_continues() {
    let server = TestServer::start();
    let mut client = server.client();
    client.write_raw(&[0, 0, 0, 2, 0xc1, 0xc1]);
    match client.read() {
        Some(ServerMessage::Response { id: 0, result }) => {
            assert_error(result, Protocol, "bad_message");
        }
        other => panic!("unexpected {other:?}"),
    }
    // A well-formed frame with an unknown operation is also just an error.
    let unknown = rmp_value_request(5, "Explode");
    client.write_raw(&unknown);
    match client.read() {
        Some(ServerMessage::Response { id: 0, result }) => {
            assert_error(result, Protocol, "bad_message");
        }
        other => panic!("unexpected {other:?}"),
    }
    assert!(
        client
            .call(Op::ListRuns {
                project: PROJECT.into()
            })
            .is_ok(),
        "still usable"
    );
}

/// A framed `{"Request": {"id": id, "op": "<name>"}}` with an operation name chosen freely.
fn rmp_value_request(id: u64, op: &str) -> Vec<u8> {
    #[derive(serde::Serialize)]
    struct Request<'a> {
        id: u64,
        op: &'a str,
    }
    #[derive(serde::Serialize)]
    enum Message<'a> {
        Request(Request<'a>),
    }
    let bytes = rmp_serde::to_vec_named(&Message::Request(Request { id, op })).unwrap();
    let mut framed = (bytes.len() as u32).to_be_bytes().to_vec();
    framed.extend(bytes);
    framed
}

#[test]
fn a_second_hello_is_refused_but_harmless() {
    let server = TestServer::start();
    let mut client = server.client();
    client.send(&ClientMessage::Hello {
        protocol_version: PROTOCOL_VERSION,
        client_name: "again".into(),
    });
    match client.read() {
        Some(ServerMessage::Response { id: 0, result }) => {
            assert_error(result, Protocol, "unexpected_hello");
        }
        other => panic!("unexpected {other:?}"),
    }
    assert!(
        client
            .call(Op::ListRuns {
                project: PROJECT.into()
            })
            .is_ok()
    );
}

#[test]
fn frames_arriving_in_pieces_are_reassembled() {
    let server = TestServer::start();
    let mut client = Client::connect(&server.socket);
    let hello = encode(&ClientMessage::Hello {
        protocol_version: PROTOCOL_VERSION,
        client_name: "slow".into(),
    })
    .unwrap();
    let mut frame = (hello.len() as u32).to_be_bytes().to_vec();
    frame.extend(hello);
    for byte in frame.chunks(3) {
        client.write_raw(byte);
        std::thread::sleep(Duration::from_millis(2));
    }
    assert!(matches!(client.read(), Some(ServerMessage::Welcome { .. })));
}

#[test]
fn operations_that_need_a_run_say_so() {
    let server = TestServer::start();
    let mut client = server.client();
    let needs_run = [
        Op::Activate { inputs: vec![] },
        Op::ActivateSubset {
            positions: vec![],
            inputs: vec![],
        },
        Op::Evolve { fitness: vec![] },
        Op::FinalizeGeneration { fitness: vec![] },
        Op::Info,
        Op::Individuals,
        Op::Individual { position: 0 },
        Op::Genome { position: 0 },
        Op::Species,
    ];
    for op in needs_run {
        let name = format!("{op:?}");
        let error = assert_error(client.call(op), Protocol, "no_open_run");
        assert!(!error.message.is_empty(), "{name}");
    }
}

#[test]
fn a_session_has_at_most_one_run() {
    let server = TestServer::start();
    let mut client = server.client();
    let id = create_persistent(&mut client, 1);
    for op in [
        Op::CreateRunInMemory { config: config(2) },
        Op::OpenRun {
            project: PROJECT.into(),
            id: id.clone(),
        },
        Op::ForkRun {
            project: PROJECT.into(),
            run: id.clone(),
            generation: 0,
        },
    ] {
        assert_error(client.call(op), Protocol, "run_already_open");
    }
    // After closing, another run can be opened.
    assert_eq!(client.call(Op::CloseRun), Ok(Reply::Done));
    assert_eq!(
        client.call(Op::OpenRun {
            project: PROJECT.into(),
            id
        }),
        Ok(Reply::Done)
    );
}

// ---------------------------------------------------------------------------------
// One test per operation, compared with the library
// ---------------------------------------------------------------------------------

#[test]
fn the_workflow_operations_match_the_library() {
    let server = TestServer::start();
    let mut client = server.client();
    let cfg = config(5);
    // CreateRun (in memory)
    assert_eq!(
        client.call(Op::CreateRunInMemory {
            config: cfg.clone()
        }),
        Ok(Reply::RunId("memory".into()))
    );
    let mut direct = Run::create_in_memory(cfg.clone()).unwrap();

    for generation in 0..6u32 {
        assert_same_population(&mut client, &direct);

        // Individual, Genome
        for position in [0usize, 7, 23] {
            assert_eq!(
                client.call(Op::Individual {
                    position: position as u64
                }),
                Ok(Reply::Individual(direct.individual(position).unwrap()))
            );
            assert_eq!(
                client.call(Op::Genome {
                    position: position as u64
                }),
                Ok(Reply::Genome(direct.genome(position).unwrap()))
            );
        }

        // ActivateSubset: out of order, with a repeated position
        let positions = [3usize, 0, 3, 23];
        let subset_inputs: Vec<f64> = (0..positions.len() * cfg.num_inputs)
            .map(|i| (i as f64 + f64::from(generation)).cos())
            .collect();
        let rows: Vec<Vec<f64>> = subset_inputs
            .chunks(cfg.num_inputs)
            .map(<[f64]>::to_vec)
            .collect();
        let expected = direct.activate_subset(&positions, &rows).unwrap();
        let (n, values) = outputs(client.call(Op::ActivateSubset {
            positions: positions.iter().map(|&p| p as u64).collect(),
            inputs: subset_inputs,
        }));
        assert_eq!(n as usize, positions.len());
        assert_eq!(values, expected.into_iter().flatten().collect::<Vec<_>>());

        // Activate and Evolve
        evolve_both(&mut client, &mut direct, f64::from(generation));
    }
    assert_same_population(&mut client, &direct);
    assert_eq!(direct.info().generation, 6);
}

#[test]
fn finalize_close_and_open_match_the_library() {
    let server = TestServer::start();
    let direct_root = Scratch::new("direct");
    let mut client = server.client();
    let id = create_persistent(&mut client, 8);
    let mut direct = Project::open_or_create(direct_root.0.clone())
        .unwrap()
        .create_run(config(8))
        .unwrap();
    assert_eq!(id, direct.id());
    for salt in 0..3 {
        evolve_both(&mut client, &mut direct, f64::from(salt));
    }

    // FinalizeGeneration records the generation and closes the run.
    let fitness: Vec<f64> = (0..24).map(|i| f64::from(i % 5)).collect();
    assert_eq!(
        client.call(Op::FinalizeGeneration {
            fitness: fitness.clone()
        }),
        Ok(Reply::Done)
    );
    direct.finalize_generation(&fitness).unwrap();
    assert_error(client.call(Op::Info), Protocol, "no_open_run");
    drop(direct);

    // OpenRun continues it, exactly like Run::open does.
    assert_eq!(
        client.call(Op::OpenRun {
            project: PROJECT.into(),
            id: id.clone()
        }),
        Ok(Reply::Done)
    );
    let mut direct = Project::open(&direct_root.0)
        .unwrap()
        .open_run(&id)
        .unwrap();
    assert_same_population(&mut client, &direct);
    evolve_both(&mut client, &mut direct, 9.0);
    assert_same_population(&mut client, &direct);

    // CloseRun does not finalize, and closing twice is fine.
    assert_eq!(client.call(Op::CloseRun), Ok(Reply::Done));
    assert_eq!(client.call(Op::CloseRun), Ok(Reply::Done));
    drop(direct);
    assert_eq!(
        client.call(Op::OpenRun {
            project: PROJECT.into(),
            id: id.clone()
        }),
        Ok(Reply::Done)
    );
    let direct = Project::open(&direct_root.0)
        .unwrap()
        .open_run(&id)
        .unwrap();
    assert_same_population(&mut client, &direct);
    assert!(!direct.info().finalized);
}

#[test]
fn fork_matches_the_library() {
    let server = TestServer::start();
    let direct_root = Scratch::new("direct-fork");
    let mut client = server.client();
    let id = create_persistent(&mut client, 3);
    let mut direct = Project::open_or_create(direct_root.0.clone())
        .unwrap()
        .create_run(config(3))
        .unwrap();
    for salt in 0..4 {
        evolve_both(&mut client, &mut direct, f64::from(salt));
    }
    assert_eq!(client.call(Op::CloseRun), Ok(Reply::Done));
    drop(direct);

    let reply = client.call(Op::ForkRun {
        project: PROJECT.into(),
        run: id.clone(),
        generation: 2,
    });
    let direct_fork = Project::open(&direct_root.0)
        .unwrap()
        .fork_run(&id, 2)
        .unwrap();
    assert_eq!(reply, Ok(Reply::RunId(direct_fork.id().to_owned())));
    assert_same_population(&mut client, &direct_fork);
    assert_eq!(
        direct_fork
            .info()
            .forked_from
            .map(|f| (f.run, f.generation)),
        Some((id, 2))
    );
}

#[test]
fn the_history_operations_match_the_library() {
    let server = TestServer::start();
    let direct_root = Scratch::new("direct-history");
    let mut client = server.client();
    let id = create_persistent(&mut client, 6);
    let mut direct = Project::open_or_create(direct_root.0.clone())
        .unwrap()
        .create_run(config(6))
        .unwrap();
    for salt in 0..5 {
        evolve_both(&mut client, &mut direct, f64::from(salt));
    }
    let history = Project::open(&direct_root.0).unwrap();

    // History works while the run is open, and when it is not.
    for open in [true, false] {
        if !open {
            assert_eq!(client.call(Op::CloseRun), Ok(Reply::Done));
        }
        assert_eq!(
            client.call(Op::ListRuns {
                project: PROJECT.into()
            }),
            Ok(Reply::Runs(history.runs().unwrap()))
        );
        assert_eq!(
            client.call(Op::ListGenerations {
                project: PROJECT.into(),
                run: id.clone()
            }),
            Ok(Reply::Generations(history.generations(&id).unwrap()))
        );
        for generation in [0, 3, 4] {
            assert_eq!(
                client.call(Op::Generation {
                    project: PROJECT.into(),
                    run: id.clone(),
                    generation
                }),
                Ok(Reply::Generation(
                    history.generation(&id, generation).unwrap()
                ))
            );
        }
        let last = history.generation(&id, 4).unwrap();
        for individual in last.individuals.iter().take(4) {
            assert_eq!(
                client.call(Op::Lineage {
                    project: PROJECT.into(),
                    run: id.clone(),
                    individual: individual.id
                }),
                Ok(Reply::Lineage(history.lineage(&id, individual.id).unwrap()))
            );
        }
    }
}

#[test]
fn library_errors_arrive_with_their_codes_and_the_session_survives() {
    let server = TestServer::start();
    let mut client = server.client();
    let id = create_persistent(&mut client, 2);
    let cfg = config(2);

    assert_error(
        client.call(Op::Evolve {
            fitness: vec![1.0; 3],
        }),
        Application,
        "fitness_length",
    );
    let mut with_nan = vec![1.0; cfg.population_size];
    with_nan[4] = f64::NAN;
    assert_error(
        client.call(Op::Evolve { fitness: with_nan }),
        Application,
        "non_finite_fitness",
    );
    assert_error(
        client.call(Op::Activate { inputs: vec![0.0] }),
        Application,
        "batch_length",
    );
    assert_error(
        client.call(Op::ActivateSubset {
            positions: vec![0, 1],
            inputs: vec![0.0; 5],
        }),
        Application,
        "batch_length",
    );
    for position in [cfg.population_size as u64, u64::MAX] {
        assert_error(
            client.call(Op::Individual { position }),
            Application,
            "position_out_of_range",
        );
        assert_error(
            client.call(Op::Genome { position }),
            Application,
            "position_out_of_range",
        );
        assert_error(
            client.call(Op::ActivateSubset {
                positions: vec![position],
                inputs: vec![0.0; cfg.num_inputs],
            }),
            Application,
            "position_out_of_range",
        );
    }
    assert_error(
        client.call(Op::Generation {
            project: PROJECT.into(),
            run: id.clone(),
            generation: 0,
        }),
        Application,
        "generation_not_found",
    );
    assert_error(
        client.call(Op::Lineage {
            project: PROJECT.into(),
            run: id.clone(),
            individual: 0,
        }),
        Application,
        "individual_not_found",
    );
    assert_error(
        client.call(Op::ListGenerations {
            project: PROJECT.into(),
            run: "999999".into(),
        }),
        Application,
        "run_not_found",
    );

    // None of that disturbed the run: it is still at generation 0 and evolves normally.
    let direct_root = Scratch::new("direct-errors");
    let mut direct = Project::open_or_create(direct_root.0.clone())
        .unwrap()
        .create_run(cfg)
        .unwrap();
    assert_same_population(&mut client, &direct);
    evolve_both(&mut client, &mut direct, 1.0);
    assert_same_population(&mut client, &direct);

    // Errors when no run is open.
    assert_eq!(client.call(Op::CloseRun), Ok(Reply::Done));
    assert_error(
        client.call(Op::OpenRun {
            project: PROJECT.into(),
            id: "999999".into(),
        }),
        Application,
        "run_not_found",
    );
    assert_error(
        client.call(Op::ForkRun {
            project: PROJECT.into(),
            run: id,
            generation: 99,
        }),
        Application,
        "generation_not_found",
    );
    let bad = tyrosine::RunConfig {
        population_size: 0,
        ..config(1)
    };
    assert_error(
        client.call(Op::CreateRunInMemory { config: bad }),
        Application,
        "invalid_config",
    );
}

#[test]
fn clients_cannot_name_paths_outside_the_root() {
    let server = TestServer::start();
    let mut client = server.client();
    for bad in ["../x", "../../etc", "/etc", "a/b", "..", ""] {
        let bad = bad.to_owned();
        for op in [
            Op::OpenRun {
                project: PROJECT.into(),
                id: bad.clone(),
            },
            Op::ForkRun {
                project: PROJECT.into(),
                run: bad.clone(),
                generation: 0,
            },
            Op::ListGenerations {
                project: PROJECT.into(),
                run: bad.clone(),
            },
            Op::Generation {
                project: PROJECT.into(),
                run: bad.clone(),
                generation: 0,
            },
            Op::Lineage {
                project: PROJECT.into(),
                run: bad.clone(),
                individual: 0,
            },
        ] {
            let name = format!("{op:?}");
            let error = client.call(op).unwrap_err();
            assert_eq!(error.code, "run_not_found", "{name}");
        }
    }
}

#[test]
fn clients_cannot_name_projects_outside_the_root() {
    let server = TestServer::start();
    let mut client = server.client();
    for bad in ["../x", "../../etc", "/etc", "a/b", "..", "", "a b"] {
        let p = bad.to_owned();
        for op in [
            Op::CreateProject { name: p.clone() },
            Op::CreateRun {
                project: p.clone(),
                config: config(1),
            },
            Op::OpenRun {
                project: p.clone(),
                id: "000001".into(),
            },
            Op::ForkRun {
                project: p.clone(),
                run: "000001".into(),
                generation: 0,
            },
            Op::ListRuns { project: p.clone() },
            Op::ListGenerations {
                project: p.clone(),
                run: "000001".into(),
            },
            Op::Generation {
                project: p.clone(),
                run: "000001".into(),
                generation: 0,
            },
            Op::Lineage {
                project: p.clone(),
                run: "000001".into(),
                individual: 0,
            },
        ] {
            assert_error(client.call(op), Application, "invalid_project_name");
        }
    }
    // Nothing was created anywhere.
    assert_eq!(
        client.call(Op::ListProjects),
        Ok(Reply::Projects(vec![PROJECT.into()]))
    );
}

#[test]
fn projects_are_created_listed_and_shared_with_the_library() {
    let server = TestServer::start();
    let mut client = server.client();

    // Create, refuse a duplicate, list.
    for name in ["zeta", "alpha"] {
        let op = Op::CreateProject { name: name.into() };
        assert_eq!(client.call(op), Ok(Reply::Done));
    }
    assert_error(
        client.call(Op::CreateProject {
            name: "alpha".into(),
        }),
        Application,
        "project_exists",
    );
    assert_eq!(
        client.call(Op::ListProjects),
        Ok(Reply::Projects(vec![
            "alpha".into(),
            PROJECT.into(),
            "zeta".into()
        ]))
    );

    // Runs need an existing project, and each project numbers its own runs.
    assert_error(
        client.call(Op::CreateRun {
            project: "missing".into(),
            config: config(1),
        }),
        Application,
        "project_not_found",
    );
    assert_error(
        client.call(Op::ListRuns {
            project: "missing".into(),
        }),
        Application,
        "project_not_found",
    );
    for project in ["alpha", "zeta"] {
        let reply = client.call(Op::CreateRun {
            project: project.into(),
            config: config(1),
        });
        assert_eq!(reply, Ok(Reply::RunId("000001".into())));
        client.call(Op::CloseRun).unwrap();
    }

    // The server's projects are ordinary library projects, both ways.
    let alpha = Project::open(Project::path_in_root(&server.root, "alpha").unwrap()).unwrap();
    assert_eq!(alpha.runs().unwrap().len(), 1);
    let made_here =
        Project::create(Project::path_in_root(&server.root, "from-library").unwrap()).unwrap();
    drop(made_here.create_run(config(2)).unwrap());
    match client.call(Op::ListRuns {
        project: "from-library".into(),
    }) {
        Ok(Reply::Runs(runs)) => assert_eq!(runs[0].id, "000001"),
        other => panic!("{other:?}"),
    }
    assert_eq!(
        client.call(Op::OpenRun {
            project: "from-library".into(),
            id: "000001".into(),
        }),
        Ok(Reply::Done)
    );
}

// ---------------------------------------------------------------------------------
// Sessions
// ---------------------------------------------------------------------------------

#[test]
fn a_run_open_in_one_session_is_busy_in_another() {
    let server = TestServer::start();
    let mut a = server.client();
    let mut b = server.client();
    let id = create_persistent(&mut a, 1);

    assert_error(
        b.call(Op::OpenRun {
            project: PROJECT.into(),
            id: id.clone(),
        }),
        Application,
        "run_busy",
    );
    // Other runs are not affected, and neither is reading history.
    assert!(
        b.call(Op::ListRuns {
            project: PROJECT.into()
        })
        .is_ok()
    );

    assert_eq!(a.call(Op::CloseRun), Ok(Reply::Done));
    assert_eq!(
        b.call(Op::OpenRun {
            project: PROJECT.into(),
            id: id.clone()
        }),
        Ok(Reply::Done)
    );
    assert_error(
        a.call(Op::OpenRun {
            project: PROJECT.into(),
            id,
        }),
        Application,
        "run_busy",
    );
}

/// Open a run, retrying while the server is still noticing that the previous session's
/// connection has dropped.
fn open_when_free(client: &mut Client, id: &str) {
    for _ in 0..500 {
        match client.call(Op::OpenRun {
            project: PROJECT.into(),
            id: id.to_owned(),
        }) {
            Ok(_) => return,
            Err(e) if e.code == "run_busy" => std::thread::sleep(Duration::from_millis(10)),
            Err(e) => panic!("{e:?}"),
        }
    }
    panic!("the run stayed busy after its client disconnected");
}

#[test]
fn a_client_that_drops_mid_run_leaves_a_run_that_can_be_continued() {
    let server = TestServer::start();
    let direct_root = Scratch::new("direct-drop");
    let mut first = server.client();
    let id = create_persistent(&mut first, 4);
    let mut direct = Project::open_or_create(direct_root.0.clone())
        .unwrap()
        .create_run(config(4))
        .unwrap();
    for salt in 0..3 {
        evolve_both(&mut first, &mut direct, f64::from(salt));
    }
    // No CloseRun, no finalize: the connection just goes away.
    drop(first);

    let mut second = server.client();
    open_when_free(&mut second, &id);
    assert_same_population(&mut second, &direct);
    // The history of the dropped session is all there, and the run continues identically.
    assert_eq!(
        second.call(Op::ListGenerations {
            project: PROJECT.into(),
            run: id.clone()
        }),
        Ok(Reply::Generations(vec![0, 1, 2]))
    );
    evolve_both(&mut second, &mut direct, 7.0);
    assert_same_population(&mut second, &direct);
    // It was not finalized by the drop.
    assert!(!direct.info().finalized);
}

#[test]
fn sessions_run_independently_and_at_the_same_time() {
    let server = TestServer::start();
    let handles: Vec<_> = (0..4u64)
        .map(|seed| {
            let mut client = server.client();
            std::thread::spawn(move || {
                let cfg = config(seed);
                let op = if seed % 2 == 0 {
                    Op::CreateRun {
                        project: PROJECT.into(),
                        config: cfg.clone(),
                    }
                } else {
                    Op::CreateRunInMemory {
                        config: cfg.clone(),
                    }
                };
                assert!(client.call(op).is_ok());
                let mut direct = Run::create_in_memory(cfg).unwrap();
                for salt in 0..8 {
                    evolve_both(&mut client, &mut direct, f64::from(salt));
                }
                assert_eq!(
                    client.call(Op::Individuals),
                    Ok(Reply::Individuals(direct.individuals()))
                );
            })
        })
        .collect();
    for handle in handles {
        handle.join().unwrap();
    }
}

/// Only the owner may connect: the socket file is mode 0600 on every Unix system (set
/// differently on Linux and on macOS, so CI checks both).
#[cfg(unix)]
#[test]
fn the_socket_belongs_to_its_owner_only() {
    use std::os::unix::fs::PermissionsExt;
    let server = TestServer::start();
    let mode = std::fs::metadata(&server.socket)
        .unwrap()
        .permissions()
        .mode();
    assert_eq!(mode & 0o777, 0o600, "mode {mode:o}");
    Client::connect(&server.socket); // and the owner can still connect
}

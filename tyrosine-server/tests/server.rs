// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! End-to-end tests over real local sockets. Wherever a reply carries library data, it is
//! compared with the same call made directly on the library.

mod common;

use std::time::Duration;

use common::{
    Client, PROJECT, TestServer, assert_error, config, done, fitness_of, inputs, outputs,
};
use tyrosine::{Lineage, LineageConfig, LineageHistory, LineageSummary, Project};
use tyrosine_server::protocol::{
    ClientMessage, ErrorLayer, GenerationInfo, LineageRef, MAX_FRAME_BYTES, Op, PROTOCOL_VERSION,
    Reply, ServerMessage, Setting, SummaryInfo, encode,
};

use ErrorLayer::{Application, Protocol};

fn create_persistent(client: &mut Client, seed: u64) -> String {
    let project: String = PROJECT.into();
    let number = match client.call(Op::ListLineages {
        project: project.clone(),
    }) {
        Ok(Reply::Lineages(lineages)) => lineages.len() + 1,
        _ => 1,
    };
    let lineage = format!("{number:06}");
    done(client.call(Op::CreateLineage {
        project,
        lineage: lineage.clone(),
        config: config(seed),
    }));
    lineage
}

fn saved(lineage: &str) -> LineageRef {
    LineageRef::Saved {
        project: PROJECT.into(),
        lineage: lineage.into(),
    }
}

/// A lineage made directly with the library, in its own temporary project.
fn direct_lineage(seed: u64) -> Lineage {
    Project::temporary()
        .unwrap()
        .create_lineage("000001", config(seed))
        .unwrap()
}

/// Evolve the server's open lineage and a direct one once, with the same fitness.
fn evolve_both(client: &mut Client, direct: &mut Lineage, salt: f64) {
    let config = direct.config().clone();
    let input = inputs(&config, salt);
    let (rows, values) = outputs(client.call(Op::ActivateAll {
        inputs: input.clone(),
    }));
    let mut expected = vec![0.0; values.len()];
    direct.activate_all_flat(&input, &mut expected).unwrap();
    assert_eq!(
        (rows as usize, &values),
        (config.population_size, &expected)
    );

    let fitness = fitness_of(&values, config.num_outputs);
    let summary = direct.evolve(&fitness).unwrap();
    assert_eq!(
        client.call(Op::Evolve { fitness }),
        Ok(Reply::Summary(SummaryInfo::from(&summary)))
    );
}

fn assert_same_current(client: &mut Client, direct: &Lineage) {
    assert_eq!(
        client.call(Op::Current),
        Ok(Reply::Generation(direct.current().info().into()))
    );
}

/// Compare a summary from the server with that of a lineage made directly.
///
/// The two lineages were created one after the other, so the clock may have moved on in
/// between: their creation times only have to be close. Everything else must be equal.
fn assert_same_summary(from_server: &LineageSummary, direct: &Lineage) {
    let mut expected = direct.summary().unwrap();
    let server_time = from_server.created_at.unwrap();
    let direct_time = expected.created_at.unwrap();
    assert!(
        server_time.abs_diff(direct_time) < 60,
        "created at {server_time} and {direct_time}"
    );
    expected.created_at = from_server.created_at;
    assert_eq!(from_server, &expected);
}

fn assert_same_info(client: &mut Client, lineage: LineageRef, direct: &Lineage) {
    match client.call(Op::Info { lineage }) {
        Ok(Reply::Lineage(summary)) => assert_same_summary(&summary, direct),
        other => panic!("{other:?}"),
    }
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
        op: Op::ListLineages {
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
            .call(Op::ListLineages {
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
            .call(Op::ListLineages {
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
fn the_default_configuration() {
    let server = TestServer::start();
    let reply = server.client().call(Op::DefaultConfig);
    assert_eq!(reply, Ok(Reply::Config(LineageConfig::new(1, 1))));
}

#[test]
fn deleting() {
    let server = TestServer::start();
    let mut client = server.client();
    let id = create_persistent(&mut client, 1);
    let delete = || Op::DeleteLineage {
        project: PROJECT.into(),
        lineage: id.clone(),
    };
    let mut manager = server.client();
    // Open in the first session, so nobody can delete it.
    assert_error(manager.call(delete()), Application, "lineage_busy");
    assert_error(client.call(delete()), Application, "lineage_busy");
    client.call(Op::CloseLineage).unwrap();
    assert_eq!(manager.call(delete()), Ok(Reply::Done));
    assert_error(manager.call(delete()), Application, "lineage_not_found");
}

#[test]
fn unknown_settings_are_refused_by_name() {
    /// A framed creation request whose `config` has an extra name, if given.
    fn create(id: u64, temporary: bool, extra: Option<&str>) -> Vec<u8> {
        use std::collections::BTreeMap;
        #[derive(serde::Serialize)]
        struct Config<'a> {
            num_inputs: u32,
            num_outputs: u32,
            population_size: u32,
            seed: u32,
            add_node_rate: f64,
            #[serde(flatten)]
            extra: BTreeMap<&'a str, f64>,
        }
        #[derive(serde::Serialize)]
        enum Op<'a> {
            CreateLineage {
                project: &'a str,
                lineage: &'a str,
                config: Config<'a>,
            },
            CreateTemporaryLineage {
                lineage: &'a str,
                config: Config<'a>,
            },
        }
        #[derive(serde::Serialize)]
        enum Message<'a> {
            Request { id: u64, op: Op<'a> },
        }
        let config = Config {
            num_inputs: 2,
            num_outputs: 1,
            population_size: 10,
            seed: 1,
            add_node_rate: 0.1,
            extra: extra.map(|name| (name, 1.0)).into_iter().collect(),
        };
        let lineage = "walker";
        let op = if temporary {
            Op::CreateTemporaryLineage { lineage, config }
        } else {
            Op::CreateLineage {
                project: PROJECT,
                lineage,
                config,
            }
        };
        let bytes = rmp_serde::to_vec_named(&Message::Request { id, op }).unwrap();
        let mut framed = (bytes.len() as u32).to_be_bytes().to_vec();
        framed.extend(bytes);
        framed
    }

    let server = TestServer::start();
    let mut client = server.client();
    let mut request = |bytes: Vec<u8>, expected_id: u64| {
        client.write_raw(&bytes);
        match client.read() {
            Some(ServerMessage::Response { id, result }) => {
                assert_eq!(id, expected_id);
                result
            }
            other => panic!("unexpected {other:?}"),
        }
    };
    for temporary in [false, true] {
        for (id, name) in [(7, "add_nod_rate"), (8, "activation"), (9, "neat")] {
            let result = request(create(id, temporary, Some(name)), id);
            let error = assert_error(result, Application, "invalid_config");
            assert!(error.message.contains(name), "{}", error.message);
        }
        // Nothing was created by the refused requests, and a correct one still works.
        done(request(create(10, temporary, None), 10));
    }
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
            .call(Op::ListLineages {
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
fn operations_that_need_an_open_lineage_say_so() {
    let server = TestServer::start();
    let mut client = server.client();
    let needs_lineage = [
        Op::Current,
        Op::ActivateAll { inputs: vec![] },
        Op::Activate {
            position: 0,
            inputs: vec![],
        },
        Op::Evolve { fitness: vec![] },
        Op::ForkLineage {
            source: LineageRef::Open,
            generation: 0,
            lineage: "fork".into(),
            changes: Default::default(),
        },
        Op::Info {
            lineage: LineageRef::Open,
        },
        Op::Generation {
            lineage: LineageRef::Open,
            generation: 0,
        },
        Op::Genome {
            lineage: LineageRef::Open,
            generation: 0,
            position: 0,
        },
        Op::Ancestry {
            lineage: LineageRef::Open,
            individual: 0,
            generations_back: None,
        },
        Op::Descendants {
            lineage: LineageRef::Open,
            individual: 0,
        },
    ];
    for op in needs_lineage {
        let name = format!("{op:?}");
        let error = assert_error(client.call(op), Protocol, "no_open_lineage");
        assert!(!error.message.is_empty(), "{name}");
    }
}

#[test]
fn opening_a_lineage_closes_the_previous_one() {
    let server = TestServer::start();
    let mut client = server.client();
    let first = create_persistent(&mut client, 1);
    let second = create_persistent(&mut client, 2);
    assert_ne!(first, second);
    // The first one was closed, so another session can open it.
    let mut other = server.client();
    let open = |c: &mut Client, id: &str| {
        c.call(Op::OpenLineage {
            project: PROJECT.into(),
            lineage: id.into(),
        })
    };
    assert_eq!(open(&mut other, &first), Ok(Reply::Done));
    assert_error(open(&mut other, &second), Application, "lineage_busy");
    // `other` failed to open the second, and that closed the first, which it had open.
    assert_eq!(open(&mut client, &first), Ok(Reply::Done));
    // Closing is idempotent.
    assert_eq!(client.call(Op::CloseLineage), Ok(Reply::Done));
    assert_eq!(client.call(Op::CloseLineage), Ok(Reply::Done));
}

// ---------------------------------------------------------------------------------
// One test per operation, compared with the library
// ---------------------------------------------------------------------------------

#[test]
fn the_workflow_operations_match_the_library() {
    let server = TestServer::start();
    let mut client = server.client();
    let cfg = config(5);
    done(client.call(Op::CreateTemporaryLineage {
        lineage: "000001".into(),
        config: cfg.clone(),
    }));
    let mut direct = direct_lineage(5);

    for generation in 0..6u64 {
        // Current
        assert_same_current(&mut client, &direct);

        // Genome of the current generation
        for position in [0usize, 7, 23] {
            assert_eq!(
                client.call(Op::Genome {
                    lineage: LineageRef::Open,
                    generation,
                    position: position as u64
                }),
                Ok(Reply::Genome(
                    direct.current().individual(position).unwrap().genome()
                ))
            );
        }

        // Activate: one network at a time
        for position in [3usize, 0, 23] {
            let input: Vec<f64> = (0..cfg.num_inputs)
                .map(|i| (i as f64 + generation as f64).cos())
                .collect();
            let expected = direct.current()[position].activate(&input);
            let (n, values) = outputs(client.call(Op::Activate {
                position: position as u64,
                inputs: input,
            }));
            assert_eq!((n, values), (1, expected));
        }

        // ActivateAll and Evolve
        evolve_both(&mut client, &mut direct, generation as f64);
    }
    assert_same_current(&mut client, &direct);
    assert_eq!(direct.num_evaluated(), 6);
    drop(direct);
    disconnect_and_wait(client, 5);
}

#[test]
fn close_and_open_match_the_library() {
    let server = TestServer::start();
    let mut client = server.client();
    let id = create_persistent(&mut client, 8);
    let mut direct = direct_lineage(8);
    for salt in 0..3 {
        evolve_both(&mut client, &mut direct, f64::from(salt));
    }

    // OpenLineage continues it, exactly as a lineage that stayed open.
    assert_eq!(client.call(Op::CloseLineage), Ok(Reply::Done));
    assert_eq!(
        client.call(Op::OpenLineage {
            project: PROJECT.into(),
            lineage: id.clone()
        }),
        Ok(Reply::Done)
    );
    assert_same_current(&mut client, &direct);
    evolve_both(&mut client, &mut direct, 9.0);
    assert_same_current(&mut client, &direct);
    assert_same_info(&mut client, LineageRef::Open, &direct);
}

#[test]
fn fork_matches_the_library() {
    let server = TestServer::start();
    let mut client = server.client();
    let id = create_persistent(&mut client, 3);
    let mut direct = direct_lineage(3);
    for salt in 0..4 {
        evolve_both(&mut client, &mut direct, f64::from(salt));
    }

    // From the open lineage: the fork is opened in its place.
    let fork_id = "fork".to_owned();
    done(client.call(Op::ForkLineage {
        source: LineageRef::Open,
        generation: 2,
        lineage: fork_id.clone(),
        changes: Default::default(),
    }));
    let direct_fork = direct.fork_from(&fork_id, 2).unwrap();
    assert_same_current(&mut client, &direct_fork);
    assert_same_info(&mut client, LineageRef::Open, &direct_fork);
    let origin = direct_fork.forked_from().unwrap();
    assert_eq!((&origin.lineage, origin.generation), (&id, 2));

    // With other settings.
    done(
        client.call(Op::ForkLineage {
            source: saved(&id),
            generation: 2,
            lineage: "changed".into(),
            changes: [
                ("species_stagnation_limit".to_owned(), Setting::Off),
                ("add_node_rate".to_owned(), Setting::Number(0.5)),
                ("population_size".to_owned(), Setting::Whole(35)),
                ("num_inputs".to_owned(), Setting::Whole(4)),
                ("trim_history".to_owned(), Setting::Flag(true)),
            ]
            .into(),
        }),
    );
    let direct_changed = direct
        .fork_from_with("changed", 2, |c| {
            c.set_species_stagnation_limit(None);
            c.set_add_node_rate(0.5);
            c.set_population_size(35);
            c.set_num_inputs(4);
            c.set_trim_history(true);
        })
        .unwrap();
    assert_same_current(&mut client, &direct_changed);
    assert_same_info(&mut client, LineageRef::Open, &direct_changed);
    for name in ["seed", "species_stagnation_limits"] {
        let error = client.call(Op::ForkLineage {
            source: saved(&id),
            generation: 2,
            lineage: "refused".into(),
            changes: [(name.to_owned(), Setting::Whole(9))].into(),
        });
        assert_error(error, Application, "invalid_config");
    }

    // From a saved lineage: the same generations, a new ID.
    let again = "again".to_owned();
    done(client.call(Op::ForkLineage {
        source: saved(&id),
        generation: 2,
        lineage: again.clone(),
        changes: Default::default(),
    }));
    let direct_again = direct.fork_from(&again, 2).unwrap();
    assert_same_current(&mut client, &direct_again);
}

/// Every read operation, on the open lineage and on the same lineage read as saved.
#[test]
fn the_read_operations_match_the_library() {
    let server = TestServer::start();
    let mut client = server.client();
    let id = create_persistent(&mut client, 6);
    let mut direct = direct_lineage(6);
    for salt in 0..5 {
        evolve_both(&mut client, &mut direct, f64::from(salt));
    }
    let history: LineageHistory =
        Project::open(Project::path_in_root(&server.root, PROJECT).unwrap())
            .unwrap()
            .inspect_lineage(&id)
            .unwrap();

    match client.call(Op::ListLineages {
        project: PROJECT.into(),
    }) {
        Ok(Reply::Lineages(list)) => {
            assert_eq!(list.len(), 1);
            assert_same_summary(&list[0], &direct);
        }
        other => panic!("{other:?}"),
    }

    for lineage in [LineageRef::Open, saved(&id)] {
        assert_eq!(
            client.call(Op::Info {
                lineage: lineage.clone()
            }),
            Ok(Reply::Lineage(history.summary().unwrap()))
        );
        for generation in [0, 3, 4] {
            let expected = direct.generation(generation).unwrap();
            assert_eq!(
                client.call(Op::Generation {
                    lineage: lineage.clone(),
                    generation
                }),
                Ok(Reply::Generation(GenerationInfo::from(expected.info())))
            );
            assert_eq!(
                client.call(Op::Genome {
                    lineage: lineage.clone(),
                    generation,
                    position: 5
                }),
                Ok(Reply::Genome(expected.individual(5).unwrap().genome()))
            );
        }
        let last = direct.generation(4).unwrap();
        for individual in last.individuals().take(4) {
            for generations_back in [None, Some(0), Some(2)] {
                let expected = match generations_back {
                    None => direct.ancestry(individual.id()),
                    Some(back) => direct.ancestry_within(individual.id(), back),
                };
                assert_eq!(
                    client.call(Op::Ancestry {
                        lineage: lineage.clone(),
                        individual: individual.id(),
                        generations_back
                    }),
                    Ok(Reply::Ancestry(expected.unwrap()))
                );
            }
        }
        let first = direct.generation(0).unwrap();
        for individual in first.individuals().take(4) {
            assert_eq!(
                client.call(Op::Descendants {
                    lineage: lineage.clone(),
                    individual: individual.id(),
                }),
                Ok(Reply::Descendants(
                    direct.descendants(individual.id()).unwrap()
                ))
            );
        }
    }
    // Reading as saved works while the lineage is closed too.
    assert_eq!(client.call(Op::CloseLineage), Ok(Reply::Done));
    assert_same_info(&mut client, saved(&id), &direct);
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
        client.call(Op::ActivateAll { inputs: vec![0.0] }),
        Application,
        "batch_length",
    );
    assert_error(
        client.call(Op::Activate {
            position: 0,
            inputs: vec![0.0; cfg.num_inputs + 1],
        }),
        Application,
        "input_length",
    );
    for position in [cfg.population_size as u64, u64::MAX] {
        assert_error(
            client.call(Op::Genome {
                lineage: LineageRef::Open,
                generation: 0,
                position,
            }),
            Application,
            "position_out_of_range",
        );
        assert_error(
            client.call(Op::Activate {
                position,
                inputs: vec![0.0; cfg.num_inputs],
            }),
            Application,
            "position_out_of_range",
        );
    }
    for lineage in [LineageRef::Open, saved(&id)] {
        assert_error(
            client.call(Op::Generation {
                lineage: lineage.clone(),
                generation: 0,
            }),
            Application,
            "generation_not_found",
        );
        assert_error(
            client.call(Op::Ancestry {
                lineage,
                individual: 0,
                generations_back: None,
            }),
            Application,
            "individual_not_found",
        );
    }
    assert_error(
        client.call(Op::Info {
            lineage: saved("999999"),
        }),
        Application,
        "lineage_not_found",
    );
    assert_error(
        client.call(Op::Info {
            lineage: LineageRef::Saved {
                project: "missing".into(),
                lineage: id.clone(),
            },
        }),
        Application,
        "project_not_found",
    );

    // None of that disturbed the lineage: it is still at generation 0 and evolves
    // normally.
    let mut direct = direct_lineage(2);
    assert_same_current(&mut client, &direct);
    evolve_both(&mut client, &mut direct, 1.0);
    assert_same_current(&mut client, &direct);

    // Errors when opening.
    assert_eq!(client.call(Op::CloseLineage), Ok(Reply::Done));
    assert_error(
        client.call(Op::OpenLineage {
            project: PROJECT.into(),
            lineage: "999999".into(),
        }),
        Application,
        "lineage_not_found",
    );
    assert_error(
        client.call(Op::ForkLineage {
            source: saved(&id),
            generation: 99,
            lineage: "fork".into(),
            changes: Default::default(),
        }),
        Application,
        "generation_not_found",
    );
    assert_error(
        client.call(Op::CreateTemporaryLineage {
            lineage: "walker".into(),
            config: config(1).population_size(0),
        }),
        Application,
        "invalid_config",
    );
}

#[test]
fn clients_cannot_name_paths_outside_the_root() {
    let server = TestServer::start();
    let mut client = server.client();
    for bad in ["../x", "../../etc", "/etc", "a/b", "..", ""] {
        let ops = [
            Op::OpenLineage {
                project: PROJECT.into(),
                lineage: bad.into(),
            },
            Op::ForkLineage {
                source: saved(bad),
                generation: 0,
                lineage: "fork".into(),
                changes: Default::default(),
            },
            Op::Info {
                lineage: saved(bad),
            },
            Op::Generation {
                lineage: saved(bad),
                generation: 0,
            },
            Op::Genome {
                lineage: saved(bad),
                generation: 0,
                position: 0,
            },
            Op::Ancestry {
                lineage: saved(bad),
                individual: 0,
                generations_back: None,
            },
            Op::Descendants {
                lineage: saved(bad),
                individual: 0,
            },
        ];
        for op in ops {
            let name = format!("{op:?}");
            let error = client.call(op).unwrap_err();
            assert_eq!(error.code, "lineage_not_found", "{name}");
        }
    }
}

#[test]
fn clients_cannot_name_projects_outside_the_root() {
    let server = TestServer::start();
    let mut client = server.client();
    for bad in ["../x", "../../etc", "/etc", "a/b", "..", "", "a b"] {
        let p = bad.to_owned();
        let elsewhere = LineageRef::Saved {
            project: p.clone(),
            lineage: "000001".into(),
        };
        for op in [
            Op::ListLineages { project: p.clone() },
            Op::CreateLineage {
                project: p.clone(),
                lineage: "000001".into(),
                config: config(1),
            },
            Op::OpenLineage {
                project: p.clone(),
                lineage: "000001".into(),
            },
            Op::ForkLineage {
                source: elsewhere.clone(),
                generation: 0,
                lineage: "fork".into(),
                changes: Default::default(),
            },
            Op::Info {
                lineage: elsewhere.clone(),
            },
            Op::Generation {
                lineage: elsewhere.clone(),
                generation: 0,
            },
            Op::Ancestry {
                lineage: elsewhere,
                individual: 0,
                generations_back: None,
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

    // Reading a missing project is an error and creates nothing.
    assert_error(
        client.call(Op::ListLineages {
            project: "missing".into(),
        }),
        Application,
        "project_not_found",
    );
    assert_eq!(
        client.call(Op::ListProjects),
        Ok(Reply::Projects(vec![PROJECT.into()]))
    );

    // Creating a lineage creates the project, and each project numbers its own lineages.
    for project in ["zeta", "alpha"] {
        let reply = client.call(Op::CreateLineage {
            project: project.into(),
            lineage: "000001".into(),
            config: config(1),
        });
        done(reply);
    }
    client.call(Op::CloseLineage).unwrap();
    assert_eq!(
        client.call(Op::ListProjects),
        Ok(Reply::Projects(vec![
            "alpha".into(),
            PROJECT.into(),
            "zeta".into()
        ]))
    );

    // The server's projects are ordinary library projects, both ways.
    let alpha = Project::open(Project::path_in_root(&server.root, "alpha").unwrap()).unwrap();
    assert_eq!(alpha.lineages().unwrap().len(), 1);
    let made_here =
        Project::open(Project::path_in_root(&server.root, "from-library").unwrap()).unwrap();
    drop(made_here.create_lineage("000001", config(2)).unwrap());
    match client.call(Op::ListLineages {
        project: "from-library".into(),
    }) {
        Ok(Reply::Lineages(lineages)) => assert_eq!(lineages[0].id, "000001"),
        other => panic!("{other:?}"),
    }
    assert_eq!(
        client.call(Op::OpenLineage {
            project: "from-library".into(),
            lineage: "000001".into(),
        }),
        Ok(Reply::Done)
    );
}

// ---------------------------------------------------------------------------------
// Sessions
// ---------------------------------------------------------------------------------

#[test]
fn a_lineage_open_in_one_session_is_busy_in_another() {
    let server = TestServer::start();
    let mut a = server.client();
    let mut b = server.client();
    let id = create_persistent(&mut a, 1);
    let open = |c: &mut Client| {
        c.call(Op::OpenLineage {
            project: PROJECT.into(),
            lineage: id.clone(),
        })
    };

    assert_error(open(&mut b), Application, "lineage_busy");
    // Reading it is not affected.
    assert!(
        b.call(Op::Info {
            lineage: saved(&id)
        })
        .is_ok()
    );

    assert_eq!(a.call(Op::CloseLineage), Ok(Reply::Done));
    assert_eq!(open(&mut b), Ok(Reply::Done));
    assert_error(open(&mut a), Application, "lineage_busy");
}

/// Open a lineage, retrying while the server is still noticing that the previous
/// session's connection has dropped.
fn open_when_free(client: &mut Client, id: &str) {
    for _ in 0..500 {
        match client.call(Op::OpenLineage {
            project: PROJECT.into(),
            lineage: id.to_owned(),
        }) {
            Ok(_) => return,
            Err(e) if e.code == "lineage_busy" => std::thread::sleep(Duration::from_millis(10)),
            Err(e) => panic!("{e:?}"),
        }
    }
    panic!("the lineage stayed busy after its client disconnected");
}

#[test]
fn a_client_that_drops_mid_lineage_leaves_a_lineage_that_can_be_continued() {
    let server = TestServer::start();
    let mut first = server.client();
    let id = create_persistent(&mut first, 4);
    let mut direct = direct_lineage(4);
    for salt in 0..3 {
        evolve_both(&mut first, &mut direct, f64::from(salt));
    }
    // No CloseLineage: the connection just goes away.
    drop(first);

    let mut second = server.client();
    open_when_free(&mut second, &id);
    assert_same_current(&mut second, &direct);
    // Everything the dropped session evaluated is there, and the lineage continues
    // identically.
    assert_same_info(&mut second, LineageRef::Open, &direct);
    evolve_both(&mut second, &mut direct, 7.0);
    assert_same_current(&mut second, &direct);
}

/// The temporary projects of this process holding a lineage with this seed.
///
/// Reads the lineage files directly: `Project::open` would create a project in a folder
/// that another test's cleanup has just deleted.
fn temporary_projects_with_seed(seed: u64) -> Vec<std::path::PathBuf> {
    #[derive(serde::Deserialize)]
    struct File {
        body: Body,
    }
    #[derive(serde::Deserialize)]
    struct Body {
        config: LineageConfig,
    }
    let prefix = format!("tyrosine-temp-{}-", std::process::id());
    let mut found = Vec::new();
    for entry in std::fs::read_dir(std::env::temp_dir()).unwrap().flatten() {
        if !entry.file_name().to_string_lossy().starts_with(&prefix) {
            continue;
        }
        // Folders may vanish while they are read: anything unreadable is skipped.
        let Ok(lineages) = std::fs::read_dir(entry.path().join("lineages")) else {
            continue;
        };
        let has_seed = lineages.flatten().any(|lineage| {
            std::fs::read(lineage.path().join("lineage.msgpack"))
                .ok()
                .and_then(|bytes| rmp_serde::from_slice::<File>(&bytes).ok())
                .is_some_and(|file| file.body.config.seed == seed)
        });
        if has_seed {
            found.push(entry.path());
        }
    }
    found
}

/// Close the connection and wait until the server has deleted the session's temporary
/// project, whose lineages have this seed, so no test leaves folders behind.
fn disconnect_and_wait(client: Client, seed: u64) {
    drop(client);
    for _ in 0..500 {
        if temporary_projects_with_seed(seed).is_empty() {
            return;
        }
        std::thread::sleep(Duration::from_millis(10));
    }
    panic!("the session's temporary project was not deleted");
}

#[test]
fn a_temporary_lineage_is_deleted_when_its_connection_closes() {
    const SEED: u64 = 0x7e3a_51c0_9d21;
    let server = TestServer::start();
    let mut client = server.client();
    done(client.call(Op::CreateTemporaryLineage {
        lineage: "000001".into(),
        config: config(SEED),
    }));
    let mut direct = direct_lineage(SEED);
    evolve_both(&mut client, &mut direct, 0.0);
    // A fork of a temporary lineage lands in the same temporary project.
    done(client.call(Op::ForkLineage {
        source: LineageRef::Open,
        generation: 0,
        lineage: "000002".into(),
        changes: Default::default(),
    }));
    let folders = temporary_projects_with_seed(SEED);
    assert_eq!(
        folders.len(),
        2,
        "this session's, and `direct`'s: {folders:?}"
    );
    drop(direct);
    disconnect_and_wait(client, SEED);
}

#[test]
fn sessions_run_independently_and_at_the_same_time() {
    let server = TestServer::start();
    // Seeds no other test uses, so the cleanup check sees only these sessions' projects.
    let handles: Vec<_> = (100..104u64)
        .map(|seed| {
            let mut client = server.client();
            std::thread::spawn(move || {
                let cfg = config(seed);
                let op = if seed % 2 == 0 {
                    Op::CreateLineage {
                        project: PROJECT.into(),
                        lineage: format!("seed-{seed}"),
                        config: cfg,
                    }
                } else {
                    Op::CreateTemporaryLineage {
                        lineage: "walker".into(),
                        config: cfg,
                    }
                };
                assert!(client.call(op).is_ok());
                let mut direct = direct_lineage(seed);
                for salt in 0..8 {
                    evolve_both(&mut client, &mut direct, f64::from(salt));
                }
                assert_same_current(&mut client, &direct);
                drop(direct);
                if seed % 2 == 1 {
                    disconnect_and_wait(client, seed);
                }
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

#[test]
fn ids_are_chosen_and_unique() {
    let server = TestServer::start();
    let mut client = server.client();
    let create = |lineage: &str| Op::CreateLineage {
        project: PROJECT.into(),
        lineage: lineage.into(),
        config: config(1),
    };
    let exists = |lineage: &str| Op::LineageExists {
        project: PROJECT.into(),
        lineage: lineage.into(),
    };
    // Asking never creates the project.
    let missing = Op::LineageExists {
        project: "missing".into(),
        lineage: "walker".into(),
    };
    assert_eq!(client.call(missing), Ok(Reply::Exists(false)));
    let projects = Reply::Projects(vec![PROJECT.into()]);
    assert_eq!(client.call(Op::ListProjects), Ok(projects));
    assert_eq!(client.call(exists("walker")), Ok(Reply::Exists(false)));
    done(client.call(create("walker")));
    assert_eq!(client.call(exists("walker")), Ok(Reply::Exists(true)));
    assert_eq!(client.call(exists("other")), Ok(Reply::Exists(false)));
    let mut other = server.client();
    assert_error(other.call(create("walker")), Application, "lineage_exists");
    assert_error(client.call(create("walker")), Application, "lineage_exists");
    assert_error(
        client.call(create("a b")),
        Application,
        "invalid_lineage_id",
    );
    let fork = client.call(Op::ForkLineage {
        source: saved("walker"),
        generation: 0,
        lineage: "walker".into(),
        changes: Default::default(),
    });
    assert_error(fork, Application, "generation_not_found");
}

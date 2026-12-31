// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! `tyrosine._tyrosine`: what the Python package `tyrosine` is built on.
//!
//! This only passes calls on to the library, and turns its plain data into dicts. The classes
//! that users see, with their documentation, are in `python/tyrosine/`. Only `Network` and
//! `TyrosineError` are used directly.

use std::path::PathBuf;
use std::sync::Arc;

use pyo3::exceptions::{PyException, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict};
use pythonize::{depythonize, pythonize};

use tyrosine::LineageConfig;

pyo3::create_exception!(
    tyrosine,
    TyrosineError,
    PyException,
    "Any error of Tyrosine. `code` is a short name for the kind of error, such as \
     `lineage_busy`, that never changes."
);

/// The Python exception for an error of the library.
fn error(py: Python<'_>, e: tyrosine::TyrosineError) -> PyErr {
    let error = TyrosineError::new_err(e.to_string());
    match error.value(py).setattr("code", e.code()) {
        Ok(()) => error,
        Err(e) => e,
    }
}

/// `config` with the settings in `changes`.
fn changed(config: &LineageConfig, changes: &Bound<'_, PyDict>) -> PyResult<LineageConfig> {
    let py = changes.py();
    let invalid = |message| error(py, tyrosine::TyrosineError::InvalidConfig(message));
    let mut config = config.clone();
    let settings = pythonize(py, &config)?;
    for (name, value) in changes {
        if !settings.contains(&name)? {
            return Err(invalid(format!("unknown setting `{name}`")));
        }
        settings.set_item(&name, value)?;
        // One at a time, to say which one is wrong.
        config = depythonize(&settings).map_err(|e| invalid(format!("{name}: {e}")))?;
    }
    Ok(config)
}

/// The default configuration, for 1 input and 1 output.
#[pyfunction]
fn default_config(py: Python<'_>) -> PyResult<Bound<'_, PyAny>> {
    Ok(pythonize(py, &LineageConfig::new(1, 1))?)
}

/// A neural network. It is independent of the lineage it comes from, so it can be kept, and
/// pickled to use it in another process.
#[pyclass(frozen, eq, module = "tyrosine")]
#[derive(PartialEq)]
struct Network(tyrosine::Network);

#[pymethods]
impl Network {
    /// The number of inputs, not counting the bias.
    #[getter]
    fn num_inputs(&self) -> usize {
        self.0.num_inputs()
    }

    /// The number of outputs.
    #[getter]
    fn num_outputs(&self) -> usize {
        self.0.num_outputs()
    }

    /// The outputs for these inputs. Networks have no memory: every call starts afresh.
    fn activate(&self, py: Python<'_>, inputs: Vec<f64>) -> PyResult<Vec<f64>> {
        self.0.try_activate(&inputs).map_err(|e| error(py, e))
    }

    fn __repr__(&self) -> String {
        format!(
            "<Network with {} inputs and {} outputs>",
            self.0.num_inputs(),
            self.0.num_outputs()
        )
    }

    /// For `pickle`.
    #[staticmethod]
    fn _from_bytes(bytes: &[u8]) -> PyResult<Network> {
        rmp_serde::from_slice(bytes)
            .map(Network)
            .map_err(|e| PyValueError::new_err(e.to_string()))
    }

    fn __reduce__<'py>(
        slf: &Bound<'py, Self>,
    ) -> PyResult<(Bound<'py, PyAny>, (Bound<'py, PyBytes>,))> {
        let bytes =
            rmp_serde::to_vec(&slf.get().0).map_err(|e| PyValueError::new_err(e.to_string()))?;
        let from_bytes = slf.get_type().getattr("_from_bytes")?;
        Ok((from_bytes, (PyBytes::new(slf.py(), &bytes),)))
    }
}

/// A summary with its network.
fn summary<'py>(
    py: Python<'py>,
    summary: &tyrosine::GenerationSummary,
) -> PyResult<Bound<'py, PyAny>> {
    let dict = pythonize(py, summary)?;
    dict.set_item("best", Network(summary.best.clone()))?;
    Ok(dict)
}

#[pyclass(frozen)]
struct RawGeneration(Arc<tyrosine::Generation>);

#[pymethods]
impl RawGeneration {
    fn number(&self) -> u64 {
        self.0.number()
    }

    fn __len__(&self) -> usize {
        self.0.len()
    }

    /// `position` must be in range, for this and `genome`.
    fn network(&self, position: usize) -> Network {
        Network(self.0[position].clone())
    }

    fn genome<'py>(&self, py: Python<'py>, position: usize) -> PyResult<Bound<'py, PyAny>> {
        let individual = self.0.individual(position).expect("in range");
        Ok(pythonize(py, &individual.genome())?)
    }

    fn individuals<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let individuals: Vec<_> = self.0.individuals().map(|i| i.info()).collect();
        Ok(pythonize(py, &individuals)?)
    }

    fn species<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        Ok(pythonize(py, self.0.species())?)
    }

    fn summary<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyAny>>> {
        self.0.summary().map(|s| summary(py, s)).transpose()
    }
}

enum Source {
    Open(Box<tyrosine::Lineage>),
    History(Box<tyrosine::LineageHistory>),
    Closed,
}

fn closed() -> PyErr {
    PyValueError::new_err("the lineage is closed")
}

/// Call a method that `Lineage` and `LineageHistory` both have.
macro_rules! read {
    ($lineage:expr, $method:ident($($arg:expr),*)) => {
        match &$lineage.0 {
            Source::Open(lineage) => Ok(lineage.$method($($arg),*)),
            Source::History(history) => Ok(history.$method($($arg),*)),
            Source::Closed => Err(closed()),
        }
    };
}

/// A lineage, open for evolving or only for reading.
#[pyclass]
struct RawLineage(Source);

impl RawLineage {
    fn open(&self) -> PyResult<&tyrosine::Lineage> {
        match &self.0 {
            Source::Open(lineage) => Ok(lineage),
            _ => Err(closed()),
        }
    }
}

#[pymethods]
impl RawLineage {
    fn id(&self) -> PyResult<String> {
        read!(self, id()).cloned()
    }

    fn config<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        Ok(pythonize(py, read!(self, config())?)?)
    }

    fn config_at<'py>(&self, py: Python<'py>, generation: u64) -> PyResult<Bound<'py, PyAny>> {
        let config = read!(self, config_at(generation))?.map_err(|e| error(py, e))?;
        Ok(pythonize(py, config)?)
    }

    fn summary<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let summary = read!(self, summary())?.map_err(|e| error(py, e))?;
        Ok(pythonize(py, &summary)?)
    }

    fn num_evaluated(&self, py: Python<'_>) -> PyResult<u64> {
        match &self.0 {
            Source::Open(lineage) => Ok(lineage.num_evaluated()),
            Source::History(history) => history.num_evaluated().map_err(|e| error(py, e)),
            Source::Closed => Err(closed()),
        }
    }

    fn generation(&self, py: Python<'_>, n: u64) -> PyResult<RawGeneration> {
        let generation = py.detach(|| read!(self, generation(n)))?;
        Ok(RawGeneration(Arc::new(
            generation.map_err(|e| error(py, e))?,
        )))
    }

    fn latest(&self, py: Python<'_>) -> PyResult<Option<RawGeneration>> {
        let latest = py.detach(|| read!(self, latest()))?;
        let latest = latest.map_err(|e| error(py, e))?;
        Ok(latest.map(|generation| RawGeneration(Arc::new(generation))))
    }

    fn ancestry<'py>(
        &self,
        py: Python<'py>,
        individual: u64,
        generations_back: Option<u64>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let ancestry = py.detach(|| match generations_back {
            None => read!(self, ancestry(individual)),
            Some(n) => read!(self, ancestry_within(individual, n)),
        })?;
        Ok(pythonize(py, &ancestry.map_err(|e| error(py, e))?)?)
    }

    fn descendants(&self, py: Python<'_>, individual: u64) -> PyResult<Vec<u64>> {
        py.detach(|| read!(self, descendants(individual)))?
            .map_err(|e| error(py, e))
    }

    fn fork_from(
        &self,
        py: Python<'_>,
        id: &str,
        generation: u64,
        changes: &Bound<'_, PyDict>,
    ) -> PyResult<RawLineage> {
        let config = read!(self, config_at(generation))?.map_err(|e| error(py, e))?;
        let config = changed(config, changes)?;
        let fork = py.detach(|| read!(self, fork_from_with(id, generation, |c| *c = config)))?;
        Ok(RawLineage(Source::Open(Box::new(
            fork.map_err(|e| error(py, e))?,
        ))))
    }

    // --- Only for an open one ---

    fn current(&self) -> PyResult<RawGeneration> {
        Ok(RawGeneration(Arc::new(self.open()?.current().clone())))
    }

    fn activate_all(&self, py: Python<'_>, inputs: Vec<Vec<f64>>) -> PyResult<Vec<Vec<f64>>> {
        let lineage = self.open()?;
        py.detach(|| lineage.activate_all(&inputs))
            .map_err(|e| error(py, e))
    }

    fn evolve<'py>(&mut self, py: Python<'py>, fitness: Vec<f64>) -> PyResult<Bound<'py, PyAny>> {
        let Source::Open(lineage) = &mut self.0 else {
            return Err(closed());
        };
        let evaluated = py
            .detach(|| lineage.evolve(&fitness))
            .map_err(|e| error(py, e))?;
        summary(py, &evaluated)
    }

    fn close(&mut self) {
        self.0 = Source::Closed;
    }
}

#[pyclass(frozen)]
struct RawProject(tyrosine::Project);

#[pymethods]
impl RawProject {
    #[staticmethod]
    fn open(py: Python<'_>, path: PathBuf) -> PyResult<RawProject> {
        let project = tyrosine::Project::open(path);
        project.map(RawProject).map_err(|e| error(py, e))
    }

    #[staticmethod]
    fn named(py: Python<'_>, name: &str) -> PyResult<RawProject> {
        let project = tyrosine::Project::named(name);
        project.map(RawProject).map_err(|e| error(py, e))
    }

    #[staticmethod]
    fn temporary(py: Python<'_>) -> PyResult<RawProject> {
        let project = tyrosine::Project::temporary();
        project.map(RawProject).map_err(|e| error(py, e))
    }

    fn path(&self) -> PathBuf {
        self.0.path().to_owned()
    }

    fn lineages<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let lineages = self.0.lineages().map_err(|e| error(py, e))?;
        Ok(pythonize(py, &lineages)?)
    }

    fn lineage_exists(&self, id: &str) -> bool {
        self.0.lineage_exists(id)
    }

    fn create_lineage(
        &self,
        py: Python<'_>,
        id: &str,
        settings: &Bound<'_, PyDict>,
    ) -> PyResult<RawLineage> {
        let config = changed(&LineageConfig::new(1, 1), settings)?;
        let lineage = py
            .detach(|| self.0.create_lineage(id, config))
            .map_err(|e| error(py, e))?;
        Ok(RawLineage(Source::Open(Box::new(lineage))))
    }

    fn lineage(&self, py: Python<'_>, id: &str) -> PyResult<RawLineage> {
        let lineage = py.detach(|| self.0.lineage(id)).map_err(|e| error(py, e))?;
        Ok(RawLineage(Source::Open(Box::new(lineage))))
    }

    fn inspect_lineage(&self, py: Python<'_>, id: &str) -> PyResult<RawLineage> {
        let history = self.0.inspect_lineage(id).map_err(|e| error(py, e))?;
        Ok(RawLineage(Source::History(Box::new(history))))
    }

    fn delete_lineage(&self, py: Python<'_>, id: &str) -> PyResult<()> {
        self.0.delete_lineage(id).map_err(|e| error(py, e))
    }
}

#[pymodule]
mod _tyrosine {
    #[pymodule_export]
    use super::{Network, RawProject, TyrosineError, default_config};
}

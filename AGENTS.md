# AGENTS.md

Instructions for AI coding agents working in this repository. Humans: see
[README.md](README.md) and [docs/implementation-plan.md](docs/implementation-plan.md).

## What this is

An open-source experiment, and a **learning project** for its owner, Bruno: can a rules
engine do better on a quantum computer than on a trie? The scope is a general engine: a
first-match decision table compiled to a reversible [CUDA-Q](https://github.com/NVIDIA/cuda-quantum)
circuit, searched in reverse (which inputs hit a rule?) with Grover's algorithm on
simulators and on IBM hardware, with the cost compared against classical approaches.
Today one small table is hand-written; generating circuits from any table is Phase 4.

- `src/qengine/encoding.py`: input values to qubits and back; detects invalid `11` encodings.
- `src/qengine/rules.py`: the rule circuit, the `apply_rules` kernel.
- `src/qengine/engine.py`: forward evaluation, `evaluate(input1, input2) -> rule` (runs the
  circuit), and `classical_rule`, the same rules in plain Python.
- `src/qengine/grover.py`: Phase 1, Grover's search: `grover_circuit` (no measurement),
  `grover_search` (measures the inputs, for hardware) and `find_inputs(rule)`.
- `src/qengine/statevector.py`: read a `cudaq.State` (state vector or density matrix), or a
  kernel's results, in `sample` bit order, for the plan's checkpoints.
- `examples/run_on_ibm.py`: one Grover job on IBM hardware, compared with the ideal result.
- `tests/`: the full decision table, the uncompute check, and `test_grover.py`, the Phase 1
  acceptance tests.

Status and next steps: [docs/implementation-plan.md](docs/implementation-plan.md).

## Division of work

- **Agents may write plumbing**: packaging, test infrastructure, encoding and decoding,
  classical verification and benchmarking harnesses, CI and docs.
- **Bruno owns the quantum side and design decisions**: the Grover oracle and diffusion,
  phase-flip and validity tricks, iteration strategy, changes to the rule circuit
  (`apply_rules`), noise experiments and real hardware runs. Do not implement these unless
  he asks in the task. Explain, give hints, point to the checkpoints in the plan and review
  instead.
- Any choice that is hard to reverse needs his decision.

## Commands

```bash
python3.14 -m venv .venv && source .venv/bin/activate
pip install -e ".[test]" && pytest -q
```

Works on Linux (x86_64, ARM64) and macOS on Apple silicon (CPU simulation). CUDA-Q 0.17 has
wheels for Python 3.11 to 3.14 only, so a newer default `python3` will not install it.

CI (`.github/workflows/tests.yml`) runs the same `pytest` on Linux with Python 3.11 and 3.14
for every pull request and every push to `main`.

## Rules

- **Facts.** Check CUDA-Q behaviour by running it in the `.venv`, not from memory. The
  project pins `cudaq>=0.17,<0.18`, the CUDA-Q minor version that
  `qasm3-qpu-bridge` (the optional `ibm` extra) is built for. Move both together.
- **Tests.** Any change to the rule circuit keeps the decision-table and adjoint tests
  passing. If the decision table changes, update the tables in the README and the plan in
  the same change.
- **Docs.** Keep the checklist in `docs/implementation-plan.md` current in the same change as
  the code it describes.
- **Licensing.** Apache-2.0. Keep `LICENSE` and `NOTICE`. Code adapted from elsewhere keeps
  its original header and says it was modified.
- **Writing.** Simple, direct English. Explain the quantum idea behind a step when it is not
  obvious; this is a learning project.
- **Git.** Work on a branch and open a PR; never push to `main` and never rewrite its
  history.
- **Authorship.** Bruno is the author of every commit. An agent commits with `--author` set
  to the identity on the commits of `main` (`git log -1 --format='%an <%ae>' main`) and
  names itself only in a `Co-Authored-By:` trailer. An agent cannot sign with Bruno's key,
  so its commits do not go to `main` as they are: Bruno merges each PR with **Squash and
  merge**, which makes one commit signed by GitHub.

## Gotchas

- **Three bit orders.** `cudaq.sample` bitstrings and `state.amplitude("0010...")` put
  qubit 0 first (only q2 set prints as `"0010"`). `numpy.array(state)` is little-endian
  (index = q0 + 2·q1 + 4·q2 + ...). `state[i]` is big-endian, the opposite. Use the helpers
  in `statevector.py`, which stay in the `sample` order.
- **`get_state` runs measurements.** On a kernel with `mz` it returns one collapsed basis
  state, a different one per call. Inspect a kernel without the measurement.
- **Density matrices.** On `density-matrix-cpu`, `numpy.array(state)` is a 2^n × 2^n matrix
  and `state.amplitude(...)` returns a diagonal entry (a probability, not an amplitude).
  The `statevector.py` helpers handle both; `input_amplitudes` refuses a density matrix.
- **`translate` needs fixed arguments.** For a kernel with arguments, OpenQASM export needs
  `cudaq.synthesize(kernel, *args)` first, and `synthesize` fails for a kernel that calls
  other kernels ("kernel expected 3 but was provided 2 arguments"): every qengine kernel
  does. `format="qir"` and `cudaq.estimate_resources` work without it.
- **`evaluate` runs on the current target.** It samples the rule circuit, so on hardware
  each call is a paid job. For classical checks use `classical_rule`.
- **Kernels need a source file.** `@cudaq.kernel` reads the function's source, so kernels
  piped through stdin or defined in a plain REPL fail. Put them in a `.py` file.
- **Invalid encodings still hit rules.** `11` inputs hit rules 1, 2 and 3 (4 of them hit
  rule 2). Anything that searches all 16 input states must exclude them.
- **Import warnings.** CUDA-Q 0.17 warns that `sample` and `observe` will change, and that
  `cudaq-logical` is in preview. pytest filters both in `pyproject.toml`.
- **IBM hardware** goes through Bruno's `qasm3-qpu-bridge` (until 2026-12-18 named
  `cudaq-ibm-backend`): `pip install -e ".[ibm]"`, then `cudaq.set_target("ibm", ...)`.
  Real hardware runs spend his QPU time, so they are his. Without spending any, the
  bridge repository's fake IBM server (`tests/fake_ibm_server.py`, any backend name
  but `ibm_fixed_samples`) checks a circuit against `ibm_fez`'s wiring and simulates
  it: pass `url="http://localhost:<port>/api"` and
  `iam_url="http://localhost:<port>/identity/token"` to `set_target`.
- **Measure on hardware.** The bridge's README says a kernel with no `mz` and gates with
  3 or more controls can return extra helper bits on the `ibm` target. It did not happen
  with cudaq 0.17 on the fake server, but sample `grover_search`, which measures the 4
  inputs, not `grover_circuit`. IBM takes 5 jobs per minute and the bridge does not retry.
- **Bruno's `cudaq-ibm` container** is a CUDA-Q source build for the bridge, and this
  repository is not mounted in it. Use the `.venv` for qengine.

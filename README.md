# qengine

A decision-table engine for quantum computers. qengine compiles a first-match
decision table into a reversible quantum circuit with
[CUDA-Q](https://github.com/NVIDIA/cuda-quantum). It then answers the reverse
question, *which inputs hit this rule?*, with Grover's algorithm, on simulators
and on real IBM quantum computers. Every answer is measured against what the
same work costs classically.

The question behind it: **can a rules engine do better on a quantum computer
than on a trie?** Evaluating a table forward gives no quantum advantage: on a
basis state the circuit computes exactly what a few boolean operations would.
The reverse question is a search, and search is where Grover's algorithm saves
work in theory (about √N steps instead of N). qengine tests whether that
survives real tables, real gate counts and real hardware.

This is an open-source experiment and a learning project. The code explains
the quantum idea behind each step.

## Status

| | Today | Goal |
|---|---|---|
| Decision tables | **one** hand-written 5-rule table ([below](#the-table-today)) | any small first-match table, declared as data, with the circuit generated from it |
| Reverse search | `find_inputs(rule)` with Grover, checked on the simulators | the same for every generated table |
| Hardware | runs on IBM through [qasm3-qpu-bridge](https://github.com/brunopacheco1/qasm3-qpu-bridge); first real-QPU run (2026-12-19, `ibm_fez`): no Grover signal, the output is noise ([details](docs/implementation-plan.md#first-real-qpu-result-2026-12-19)) | measured results on real devices |
| Cost | not measured yet | oracle calls, gate counts and run time against a classical lookup, as N grows |

Phases, steps and checkpoints: [docs/implementation-plan.md](docs/implementation-plan.md).

What makes the general engine hard: today the table is hard-coded in five
places (the circuit, a plain-Python copy, the input encoding, the qubit counts
and the Grover oracle and diffusion). Generating all of them from one table
definition is Phase 4 of the plan.

## The table today

Two inputs, each `"A"`, `"B"` or `None`. The first rule that matches wins:

| Rule | Condition |
|---|---|
| 1 | `input2 == "A"` and `input1` is `"A"` or `"B"` |
| 2 | `input1 == "A"` |
| 3 | `input2 == "A"` |
| 4 | `input2 == "B"` |
| 5 | otherwise |

| Qubits | Meaning |
|---|---|
| 0-1 | `input1`: q0 = `"A"`, q1 = `"B"` |
| 2-3 | `input2`: q2 = `"A"`, q3 = `"B"` |
| 4-8 | one flag per rule: q4 = rule 1 ... q8 = rule 5 |

`11` is not a valid input encoding, but the circuit still assigns it a rule
(e.g. `input1 = 11` hits rule 2), so the search excludes it. CUDA-Q bitstrings
list **qubit 0 first**.

## Setup

CUDA-Q 0.17 has wheels for Python 3.11 to 3.14, on Linux (x86_64, ARM64) and
macOS on Apple silicon (CPU simulation only).

```bash
python3.14 -m venv .venv
source .venv/bin/activate
pip install -e '.[test]'
pytest
```

```python
from qengine import evaluate, find_inputs

evaluate("A", None)  # 2: which rule does this input hit?
find_inputs(2)       # frozenset({('A', 'B'), ('A', None)}): which inputs hit rule 2?
```

## Run on IBM Quantum hardware

[qasm3-qpu-bridge](https://github.com/brunopacheco1/qasm3-qpu-bridge) adds an `ibm`
target to CUDA-Q. It installs on Linux only; on a Mac, use a Linux container.

```bash
pip install -e '.[ibm]'
export IBM_QUANTUM_API_KEY=...   # or a .env file; never in code or commits
export IBM_QUANTUM_CRN=crn:v1:...
python examples/run_on_ibm.py --rule 3 --iterations 1 --shots 1000
```

The script sends **one** job and prints, for each input, the ideal probability
next to the measured one. To try it for free first, run the bridge's fake IBM
server (`tests/fake_ibm_server.py` in the bridge repository) and add
`--fake http://localhost:62455`.

`find_inputs` also runs there (`cudaq.set_target("ibm", backend="ibm_fez")`). It
sends 3 jobs, one per iteration count, and checks candidates classically, with no
further jobs. IBM accepts 5 jobs per minute and the bridge does not retry.

**What to expect.** On `ibm_fez` the circuit for one Grover iteration becomes
about **650 two-qubit gates** on 11 qubits, 1,400 for two and 2,100 for three
(measured on the bridge's fake server, 2026-12-19). For scale, the bridge
reports that a 40-qubit GHZ chain, with 39 two-qubit gates, gave the right
answer in only 10% to 17% of shots. The first real run confirmed it: on
2026-12-19 the match for rule 3 got 0.077 against 0.0625 for pure chance and
0.473 ideal, which is not a signal. Numbers and interpretation:
[implementation plan, Phase 3](docs/implementation-plan.md#first-real-qpu-result-2026-12-19).

## Layout

| Path | Contents |
|---|---|
| `src/qengine/encoding.py` | input values to qubits and back |
| `src/qengine/rules.py` | the rule circuit (`apply_rules` kernel) |
| `src/qengine/engine.py` | forward evaluation: on the circuit (`evaluate`) or in plain Python (`classical_rule`) |
| `src/qengine/grover.py` | Grover's search for the inputs that hit a rule (`find_inputs`) |
| `src/qengine/statevector.py` | read a simulated state, or a kernel's results, in `sample` bit order |
| `examples/run_on_ibm.py` | one Grover run on IBM hardware, compared with the ideal result |
| `tests/` | the full decision table, the uncompute check, and the Grover tests |
| `docs/` | the [implementation plan](docs/implementation-plan.md) |
| `.github/workflows/tests.yml` | CI: the tests on every pull request and every push to `main` |
| `AGENTS.md` | instructions for AI coding agents |

## License

Apache License 2.0, see [LICENSE](LICENSE) and [NOTICE](NOTICE).

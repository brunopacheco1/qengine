# Implementation plan

The question behind qengine: *can a rules engine do better on a quantum
computer than on a trie?*

Evaluating rules forward has no quantum advantage: the rule circuit only uses
X and multi-controlled X gates on basis states, so it computes exactly what a
few boolean operations would. The plan therefore turns the problem around and
asks **which inputs hit a given rule?**, a search problem that Grover's
algorithm addresses, and then measures what that costs compared to classical
approaches.

The scope is a general engine: any small first-match decision table,
declared as data, compiled to a circuit, searched with Grover on simulators
and on real IBM hardware through
[qasm3-qpu-bridge](https://github.com/brunopacheco1/qasm3-qpu-bridge). Today
one table is hand-written; Phase 4 makes the engine general.

The algorithm steps below are written as guidance with checkpoints, not as
solutions.

## Where we are

- [x] Rule set as a CUDA-Q kernel, `apply_rules` (`src/qengine/rules.py`)
- [x] Input encoding and decoding, invalid `11` encodings detected (`encoding.py`)
- [x] Forward evaluation, `evaluate(input1, input2) -> rule` (`engine.py`),
      and `classical_rule`, the same rules in plain Python, checked against it
- [x] Tests: full decision table, and `cudaq.adjoint(apply_rules, q)` returns
      the flags to `|0>` for all 16 input states
- [x] Helpers to read a state or a kernel's results at the Phase 1
      checkpoints, on a state-vector or a density-matrix simulator
      (`statevector.py`)
- [x] Phase 1 acceptance tests (`tests/test_grover.py`)
- [x] Phase 1: Grover reverse search (`grover.py`): `grover_circuit`,
      `grover_search` and `find_inputs`, checked on the simulators and,
      through `qasm3-qpu-bridge`, on its fake IBM server
- [x] CUDA-Q 0.17, the version `qasm3-qpu-bridge` needs
- [x] `examples/run_on_ibm.py`: one Grover job on IBM, compared with the ideal
      result (tried on the bridge's fake server; one iteration is about 650
      two-qubit gates on `ibm_fez`)
- [x] First real-QPU result (2026-12-19, `ibm_fez`): no Grover signal, the
      output is noise biased towards 0 ([results](#first-real-qpu-result-2026-12-19))
- [ ] Phase 2: cost accounting against classical approaches
- [ ] Phase 3: noise and real hardware
- [ ] Phase 4: generated circuits for larger rule sets

## Conventions to keep in mind

| Topic | Convention |
|---|---|
| Qubit layout | q0-1 `input1` (A, B), q2-3 `input2` (A, B), q4-8 rule flags 1-5 |
| `cudaq.sample` bitstrings | **qubit 0 first**: only q2 set prints as `"0010"` |
| `numpy.array(state)` indices | **little-endian**: amplitude index = q0 + 2·q1 + 4·q2 + 8·q3 + ... |
| `state[i]` indices | **big-endian**, the opposite: with 9 qubits, only q2 set is `state[64]` |
| `state.amplitude("0010...")` | **qubit 0 first**, like `sample` |
| Kernels | must live in a `.py` file; CUDA-Q reads their source |
| Measuring a sub-register | `mz(q[0:4])` works and returns 4-character bitstrings |

The bit orders differ. Mixing them up is the most likely source of "Grover
amplified the wrong state" bugs. The index numbers in the checkpoints below
are `numpy.array(state)` indices.

To stay in one order, read a state with the helpers in
`src/qengine/statevector.py`. They use the `sample` order for everything:

```python
state = cudaq.get_state(my_kernel)
input_amplitudes(state)     # {"0000": (0.25+0j), "0001": ...}, the 16 input states
input_probabilities(state)  # probability of each input, summed over the other qubits
leaked_probability(state)   # probability that a flag or ancilla is not 0

input_distribution(my_kernel, *args)              # exact, from get_state
input_distribution(my_kernel, *args, shots=1000)  # estimated, from sample
```

"Nothing above index 15" in a checkpoint is `leaked_probability(state) == 0`.
Do not call `get_state` on a kernel that measures: the `mz` runs too, and you
get back one collapsed basis state, a different one on each call.

The helpers also read a density matrix (the `density-matrix-cpu` target, used
for noise). A density matrix has probabilities but no signed amplitudes, so
`input_amplitudes` refuses it. `input_distribution` with `shots` works on any
target, real hardware included, so the same call compares an ideal, a noisy
and a hardware run.

## Phase 1: Grover reverse search

**Goal:** `find_inputs(rule)`, returning the set of every
valid input pair that hits `rule`, found with Grover's algorithm and verified
classically. Suggested home: `src/qengine/grover.py`, tests in
`tests/test_grover.py`.

Search space: the 4 input qubits, so N = 16 basis states, of which 9 are
valid encodings.

### 1.1 State preparation

Allocate 9 qubits and put the 4 input qubits in an equal superposition with
Hadamards. The rule flags stay at `|0>`.

**Checkpoint:** `cudaq.get_state` shows 16 amplitudes of 0.25 at indices
0-15 and nothing above index 15.

### 1.2 Oracle: compute, phase flip, uncompute

1. `apply_rules(q)` writes the rule flags.
2. Flip the phase of the states whose flag for the target rule is 1
   (flag qubit = `3 + rule`).
3. `cudaq.adjoint(apply_rules, q)` clears the flags again. Without this the
   flags stay entangled with the inputs and the interference Grover relies on
   breaks.

**Checkpoint:** run the state preparation plus a single oracle (no diffusion)
and inspect `get_state`. The marked states have amplitude -0.25, all others
+0.25, and everything above index 15 is 0.

### 1.3 Exclude invalid encodings

`11` is not a valid value, but the circuit still assigns those states a rule:

| Rule | Valid matches (M) | Invalid states that also hit it |
|---|---|---|
| 1 | 2 | `1011`, `0111` |
| 2 | 2 | `1100`, `1101`, `1110`, `1111` |
| 3 | 1 | `0011` |
| 4 | 2 | none |
| 5 | 2 | none |

Without filtering, rule 2 has 6 matches instead of 2 and Grover would spend
most of its amplitude on inputs that can't occur. The oracle should flip the
phase only when *flag AND input1 valid AND input2 valid*. Two ways to do it:

- **With ancillas:** add two qubits that compute "input1 is valid" and
  "input2 is valid", use them as extra controls on the phase flip, then
  uncompute them. Simple to reason about, costs 2 qubits.
- **Without ancillas:** over GF(2),
  `f·¬a·¬b = f ⊕ f·a ⊕ f·b ⊕ f·a·b`, where `f` is the flag, `a` is
  "q0 and q1" and `b` is "q2 and q3". Each term is one multi-controlled Z,
  and phases multiply, so four phase flips give exactly the condition you
  want.

**Checkpoint:** repeat the 1.2 check for rule 2. Only `1000` and `1001`
(sample order) are negative.

### 1.4 Diffusion

Inversion about the mean on the 4 input qubits: H on all, X on all, a Z on
one input controlled by the other three, X on all, H on all. `z.ctrl` takes
several controls directly, so no Toffoli decomposition is needed.

**Checkpoint:** one full iteration (oracle + diffusion) for rule 3 puts about
0.473 probability on `0010`.

### 1.5 Number of iterations

With N = 16, success probability after k iterations is
`sin²((2k+1)·θ)` with `θ = asin(√(M/N))`:

| M | k=1 | k=2 | k=3 | k=4 |
|---|---|---|---|---|
| 1 (rule 3) | 0.473 | 0.908 | **0.961** | 0.582 |
| 2 (rules 1, 2, 4, 5) | 0.781 | **0.945** | 0.330 | 0.012 |

Too many iterations overshoots. M is part of the answer, so don't hard-code it
per rule. The standard approach when M is unknown is to try increasing k
(here k = 1, 2, 3, since `⌊π/4·√16⌋ = 3`), sample each run, and keep only
verified candidates.

### 1.6 Readout and verification

1. Sample `grover_search` with a modest number of shots per k. It is
   `grover_circuit` plus `mz(q[0:4])`, so each bitstring is the 4 inputs,
   qubit 0 first. On a simulator, sampling `grover_circuit` also works: with
   no `mz` every qubit is measured, and the first 4 characters are the inputs.
2. `decode` each bitstring and drop invalid ones (`None`).
3. Check each candidate with `classical_rule` and keep it only if it hits the
   target rule. Checking is cheap, which is the premise of Grover. Do not
   check with `evaluate`: it runs the rule circuit on the current target, so
   on hardware every check would be another paid job, and a noisy answer
   could not be trusted.
4. Return the distinct verified pairs.

### 1.7 Tests

Expected results (sample bitstring order, q0 first):

| Rule | Inputs | Bitstrings |
|---|---|---|
| 1 | (A, A), (B, A) | `1010`, `0110` |
| 2 | (A, None), (A, B) | `1000`, `1001` |
| 3 | (None, A) | `0010` |
| 4 | (None, B), (B, B) | `0001`, `0101` |
| 5 | (None, None), (B, None) | `0000`, `0100` |

The tests are in `tests/test_grover.py` and run against
`src/qengine/grover.py`. If `grover.py` fails to import, the whole test run
stops with the import error instead of skipping.

| Name | Contract |
|---|---|
| `grover_circuit(rule: int, iterations: int)` | a CUDA-Q kernel: the preparation, then `iterations` rounds of oracle + diffusion. No measurement. Inputs on q0-q3; every other qubit back at `\|0>` at the end |
| `grover_search(rule: int, iterations: int)` | the same circuit with `mz(q[0:4])`: the kernel to sample on hardware |
| `find_inputs(rule, *, shots=..., seed=None)` | the set of every valid input pair that hits `rule`; one `cudaq.sample` per k, candidates checked classically; `seed` makes the sampling reproducible on a simulator |

The interface is the circuit, not its state, because later phases need the
circuit: Phase 2 counts its gates, and Phase 3 runs it with noise and on
hardware, where there is no state to read.

- **Kernel:** `grover_circuit` is a CUDA-Q kernel, `cudaq.estimate_resources`
  can count it with at least 9 qubits, and it does not measure.
- **Always the same result** (`grover_circuit`, no sampling): with 0
  iterations every input has probability 1/16. For every rule and k = 1 to 4
  the probability on the valid matches is `sin²((2k+1)·θ)`, shared equally.
  So rule 3 with k = 3 has at least 0.96 on `0010`, and rule 1 with k = 2 has
  about 0.945 split between `1010` and `0110`.
- **Uncompute** (`grover_circuit`): for every rule and k, no probability above
  state-vector index 15. Any extra qubit counts, not only the rule flags.
- **Validity** (`grover_circuit`): after one iteration every invalid encoding
  has less than its starting probability of 1/16.
- **End to end** (`find_inputs`): returns a set equal to the table above for
  every rule, and every returned pair hits the rule when checked with
  `evaluate`. The tests pass `shots=20` and a fixed `seed`. They check the
  answer only, so they cannot tell whether Grover was used; the
  `grover_circuit` tests cover that part.

How many shots is enough: with the k = 1, 2, 3 schedule from 1.5 and S shots
per k, the chance of missing one of the 9 matches is about 1e-2 for S = 5,
2e-5 for S = 10 and 3e-11 for S = 20.

`grover_circuit` can be written as soon as step 1.4 works, so the state tests
give feedback before `find_inputs` exists.

## Phase 2: cost accounting

Answer the README question with numbers, not intuition.

- **Queries:** Grover needs about `π/4·√(N/M)` oracle calls. A classical
  brute force needs about `N/M` evaluations on average to find one match, and
  N to find all of them. A trie or a precomputed reverse index answers in
  roughly constant time after building it once.
- **Gates:** count what one oracle call costs once multi-controlled gates are
  decomposed for hardware. `cudaq.estimate_resources(grover_circuit, rule, k)`
  is the starting point. `cudaq.translate(grover_search, rule, k, format="qir")`
  works. OpenQASM export does not yet: it needs `cudaq.synthesize` first, and
  `synthesize` fails for kernels that call other kernels, which all of ours
  do (CUDA-Q 0.16 and 0.17).
- **Comparison:** at N = 16 the answer will clearly favour classical. The
  useful output is the crossover reasoning: how N, M, oracle depth and
  hardware speed would have to scale for Grover to win.

## Phase 3: noise and real hardware

- Add a CUDA-Q noise model (e.g. depolarizing noise on two-qubit gates) and
  measure how the success probabilities from 1.5 degrade.
  `input_distribution` reads the noisy runs the same way as the ideal ones:
  exactly on `density-matrix-cpu`, or from samples with `shots`.
- Run the same kernel on IBM hardware through
  [qasm3-qpu-bridge](https://github.com/brunopacheco1/qasm3-qpu-bridge)
  (`pip install -e ".[ibm]"`, then `cudaq.set_target("ibm", backend=...)`).
  Sample `grover_search`, which measures the inputs. Its fake IBM server
  already runs `find_inputs` correctly for every rule (no noise, no QPU time);
  a real device uses QPU minutes. Multi-controlled gates expand into many
  two-qubit gates, so expect the oracle depth to dominate the noise.

### First real-QPU result (2026-12-19)

`python examples/run_on_ibm.py --rule 3 --iterations 1 --shots 1000` on
`ibm_fez`: one job, rule 3, one Grover iteration. The circuit is about 650
two-qubit gates on 11 qubits (counted on the bridge's fake server).

| Input | Ideal | Measured | | Input | Ideal | Measured |
|---|---|---|---|---|---|---|
| `0000` | 0.035 | 0.088 | | `1000` | 0.035 | 0.087 |
| `0001` | 0.035 | 0.052 | | `1001` | 0.035 | 0.056 |
| **`0010`** (match) | **0.473** | **0.077** | | `1010` | 0.035 | 0.058 |
| `0011` | 0.035 | 0.063 | | `1011` | 0.035 | 0.050 |
| `0100` | 0.035 | 0.086 | | `1100` | 0.035 | 0.068 |
| `0101` | 0.035 | 0.050 | | `1101` | 0.035 | 0.038 |
| `0110` | 0.035 | 0.073 | | `1110` | 0.035 | 0.055 |
| `0111` | 0.035 | 0.054 | | `1111` | 0.035 | 0.045 |

**What the numbers show.**

- **No Grover signal.** The match got 0.077 against 0.0625 for pure chance
  (1/16), and it ranks only 4th of 16: `0000`, `1000` and `0100` scored
  higher, and none of them hits rule 3.
- **The output is biased towards 0.** The fewer 1-bits an input has, the more
  often it came out: on average 0.088 with no 1-bit, 0.075 with one, 0.061
  with two, 0.049 with three, 0.045 with four. `0010` has one 1-bit, and its
  0.077 is what that bias alone predicts. So even its small excess over
  chance (1.9 standard deviations) is not amplification.
- **Not uniform, but close to it.** A chi-square test against uniform gives
  58.8 (15 degrees of freedom, 5% threshold 25.0). The total variation
  distance is 0.10 from uniform and 0.40 from the ideal. Qubit 2 should read 1
  about 72% of the time; it read 1 48% of the time.

**Interpretation (not measured).** One Grover iteration is about 650
two-qubit gates on this chip, and the interference Grover needs does not
survive them. The bias towards 0 fits qubits decaying from |1> to |0> during
the long circuit, or a readout error that favours 0. This run cannot tell
those two apart.

**What it means for the project question.** At this size, on today's
hardware, the classical lookup wins outright: the quantum answer cannot be
read at all, at any cost.

**Possible next steps, not decided.** Whether any of them is worth doing is
open.

- **A shallower circuit.** The oracle computes all 5 rule flags, flips a
  phase, then uncomputes them, so the circuit is built twice. A phase oracle
  written directly for one rule may need far fewer gates. The fake server
  counts the two-qubit gates of any variant for free, so this can be judged
  before spending QPU time.
- **Readout calibration.** Two small jobs that prepare `0000` and `1111` and
  measure them at once. If they come back mostly right, the bias comes from
  the long circuit, not from readout.
- **Reproduce it on a simulator** with a noise model (depolarizing noise on
  two-qubit gates plus decay), for free.
- **Stop here on hardware.** The result already answers the question for
  N = 16. Phase 2 (cost on paper) and Phase 4 (larger tables) do not need
  hardware.

## Phase 4: larger rule sets

This is the goal of the project's scope: a general decision-table engine.
Hand-writing `apply_rules` doesn't scale. Generate the circuit from a
declarative rule definition (inputs, allowed values, ordered conditions)
so that N can grow and the Phase 2 comparison can be repeated at sizes where
it starts to mean something.

Today the table is hard-coded in five places, and all of them must come from
the one definition:

- the rule circuit (`rules.py`, `apply_rules`);
- the plain-Python rules (`engine.py`, `classical_rule`); a generated circuit
  and a generated `classical_rule` must agree on every input, which is the
  natural test;
- the input encoding (`encoding.py`: 2 inputs, 3 values, one-hot bits);
- the qubit counts (`qvector(9)`, `q[0:4]`, `INPUT_QUBITS`, `RULE_COUNT`);
- the Grover oracle's validity trick and the diffusion, both built for
  exactly 4 input qubits (`grover.py`).

Two ways to generate a circuit in CUDA-Q: the kernel builder
(`cudaq.make_kernel`), or one fixed kernel that loops over the table passed
as `list[int]` arguments. Either way, watch the hardware cost: the current
table already needs about 650 two-qubit gates per Grover iteration on
`ibm_fez`, and larger tables need more qubits and deeper circuits.

## Out of scope

- REST API and the Java stack (removed in the CUDA-Q migration)
- GPU simulation: at 9-11 qubits CPU simulation is instant

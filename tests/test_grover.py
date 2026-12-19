"""Acceptance tests for Phase 1 (docs/implementation-plan.md, step 1.7).

They test src/qengine/grover.py through this interface:

    grover_circuit(rule: int, iterations: int)
        A CUDA-Q kernel: the state preparation, then `iterations` rounds of
        oracle + diffusion. It does not measure. The input qubits are q0 to q3,
        and every other qubit (rule flags, ancillas) is back at |0> at the end.

    grover_search(rule: int, iterations: int)
        The same circuit, measuring only q0 to q3: the kernel for hardware.

    find_inputs(rule, *, shots=..., seed=None) -> a set of (Value, Value)
        Every valid input pair that hits `rule`. `shots` is the number of
        shots per sampled circuit and `seed`, if given, seeds the sampling
        (`cudaq.set_random_seed`). One `cudaq.sample` per iteration count;
        candidates are checked classically, never on the quantum target.

The state tests compare probabilities, not amplitudes, so a global phase
(for example a diffusion that is the negative of the textbook one) is fine.
"""

import importlib
import importlib.util
import math
from collections.abc import Set

import cudaq
import pytest

from qengine import (
    VALUES,
    apply_rules,
    decode,
    encode,
    evaluate,
    input_distribution,
    leaked_probability,
)
from qengine.statevector import INPUT_BITSTRINGS

# Skip only when grover.py does not exist. If it exists but fails to import
# (a typo, a missing dependency), the import below fails loudly.
if importlib.util.find_spec("qengine.grover") is None:
    pytest.skip("Phase 1 is not implemented yet", allow_module_level=True)
grover = importlib.import_module("qengine.grover")

# Every valid input pair per rule: the decision table, read in reverse. Built
# from `evaluate`, which test_engine.py checks against the full table.
EXPECTED_INPUTS = {
    rule: {(a, b) for a in VALUES for b in VALUES if evaluate(a, b) == rule}
    for rule in range(1, 6)
}
RULES = list(EXPECTED_INPUTS)
SEARCH_SPACE = len(INPUT_BITSTRINGS)  # N = 16
INVALID_BITSTRINGS = [bits for bits in INPUT_BITSTRINGS if decode(bits) is None]
MAX_ITERATIONS = 4  # one more than the useful maximum, to see the overshoot
SEED = 2026
SHOTS = 20  # per sampled circuit; see "How many shots is enough" in the plan


def matching_bitstrings(rule: int) -> list[str]:
    return ["".join(map(str, encode(*pair))) for pair in sorted(EXPECTED_INPUTS[rule], key=str)]


def success_probability(matches: int, iterations: int) -> float:
    """sin^2((2k+1)·theta) with theta = asin(sqrt(M/N)), from step 1.5."""
    theta = math.asin(math.sqrt(matches / SEARCH_SPACE))
    return math.sin((2 * iterations + 1) * theta) ** 2


def _require(name: str):
    if not hasattr(grover, name):
        public = sorted(n for n in dir(grover) if not n.startswith("_"))
        pytest.skip(f"qengine.grover.{name} does not exist yet (grover.py defines: {public})")
    return getattr(grover, name)


@pytest.fixture
def grover_circuit():
    return _require("grover_circuit")


@pytest.fixture
def find_inputs():
    return _require("find_inputs")


def probabilities(kernel, rule: int, iterations: int) -> dict[str, float]:
    return input_distribution(kernel, rule, iterations)


# --- The kernel itself -------------------------------------------------------


def test_grover_circuit_is_a_cudaq_kernel(grover_circuit):
    # A kernel, not a function that returns results, so that Phase 2 can count
    # its gates and Phase 3 can run it on a noisy target or on hardware.
    assert isinstance(grover_circuit, type(apply_rules))


@pytest.mark.parametrize("rule", RULES)
def test_grover_circuit_can_be_costed(grover_circuit, rule):
    # Phase 2 counts gates with cudaq.estimate_resources. The circuit needs at
    # least the 4 inputs and the 5 rule flags.
    resources = cudaq.estimate_resources(grover_circuit, rule, 1)
    assert resources.num_qubits >= 9


@pytest.mark.parametrize("rule", RULES)
def test_grover_circuit_does_not_measure(grover_circuit, rule):
    # With no `mz`, sample measures every qubit. A kernel that measures some
    # qubits returns shorter bitstrings, and `get_state` would run its
    # measurements too, so the exact tests would read a collapsed state.
    qubits = cudaq.estimate_resources(grover_circuit, rule, 1).num_qubits
    counts = cudaq.sample(grover_circuit, rule, 1, shots_count=10)
    assert all(len(bits) == qubits for bits in counts)


# --- State tests: exact, no sampling ---------------------------------------


@pytest.mark.parametrize("rule", RULES)
def test_zero_iterations_is_the_equal_superposition(grover_circuit, rule):
    # Step 1.1: every input state has probability 1/16 before any oracle call.
    assert probabilities(grover_circuit, rule, 0) == pytest.approx(
        dict.fromkeys(INPUT_BITSTRINGS, 1 / SEARCH_SPACE)
    )


@pytest.mark.parametrize("iterations", range(MAX_ITERATIONS + 1))
@pytest.mark.parametrize("rule", RULES)
def test_flags_are_uncomputed(grover_circuit, rule, iterations):
    # Step 1.2: if the flags are not cleared after each oracle call, they stay
    # entangled with the inputs and the diffusion step stops working. Any
    # extra qubit counts, not only the rule flags.
    state = cudaq.get_state(grover_circuit, rule, iterations)
    assert leaked_probability(state) == pytest.approx(0.0, abs=1e-6)


@pytest.mark.parametrize("iterations", range(1, MAX_ITERATIONS + 1))
@pytest.mark.parametrize("rule", RULES)
def test_matches_are_amplified_as_predicted(grover_circuit, rule, iterations):
    # Steps 1.4 and 1.5: the total probability on the valid matches follows
    # the sin^2 formula, and is shared equally between them. This also fails
    # if invalid encodings are marked (step 1.3), because M would be wrong.
    found = probabilities(grover_circuit, rule, iterations)
    matches = matching_bitstrings(rule)
    expected = success_probability(len(matches), iterations)
    assert sum(found[bits] for bits in matches) == pytest.approx(expected, abs=1e-6)
    for bits in matches:
        assert found[bits] == pytest.approx(expected / len(matches), abs=1e-6)


@pytest.mark.parametrize("rule", RULES)
def test_invalid_encodings_are_not_amplified(grover_circuit, rule):
    # Step 1.3: `11` inputs hit rules 1, 2 and 3 in the circuit, but the oracle
    # must not mark them. After one iteration an unmarked state has less than
    # its starting probability of 1/16; a marked one has much more.
    found = probabilities(grover_circuit, rule, 1)
    for bits in INVALID_BITSTRINGS:
        assert found[bits] < 1 / SEARCH_SPACE, f"invalid input {bits} was amplified"


def test_plan_reference_numbers(grover_circuit):
    # The two figures quoted in step 1.7 of the plan.
    rule_3 = probabilities(grover_circuit, 3, 3)
    assert rule_3["0010"] >= 0.96
    rule_1 = probabilities(grover_circuit, 1, 2)
    assert rule_1["1010"] + rule_1["0110"] == pytest.approx(0.945, abs=1e-3)


# --- End to end: samples, so results are only overwhelmingly likely --------


@pytest.mark.parametrize("rule", RULES)
def test_find_inputs_returns_every_match(find_inputs, rule):
    found = find_inputs(rule, shots=SHOTS, seed=SEED)
    assert isinstance(found, Set), "a set: the matches have no order and no duplicates"
    assert found == EXPECTED_INPUTS[rule]


@pytest.mark.parametrize("rule", RULES)
def test_find_inputs_returns_only_verified_valid_pairs(find_inputs, rule):
    # `evaluate` raises ValueError for anything that is not a valid input
    # pair, so this also checks that no `11` encoding slips through.
    for input1, input2 in find_inputs(rule, shots=SHOTS, seed=SEED):
        assert evaluate(input1, input2) == rule


@pytest.mark.parametrize(("rule", "iterations"), [(3, 3), (1, 2), (4, 1)])
def test_grover_search_measures_only_the_inputs(rule, iterations):
    # The kernel for hardware: it measures q0-q3 only, so every bitstring has
    # 4 characters, and its counts follow the exact distribution.
    search = _require("grover_search")
    circuit = _require("grover_circuit")
    cudaq.set_random_seed(SEED)
    counts = cudaq.sample(search, rule, iterations, shots_count=4000)
    assert all(len(bits) == 4 for bits in counts)
    exact = input_distribution(circuit, rule, iterations)
    for bits in INPUT_BITSTRINGS:
        # Standard error is at most 0.008 at 4000 shots; 0.04 is 5 of them.
        assert counts.count(bits) / 4000 == pytest.approx(exact[bits], abs=0.04)


def test_find_inputs_sends_one_job_per_iteration_count(find_inputs, monkeypatch):
    # On hardware each cudaq.sample is one paid job. Candidates must be
    # checked classically, never by running the rule circuit again.
    calls = []
    real_sample = cudaq.sample

    def spy(kernel, *args, **kwargs):
        calls.append(kernel)
        return real_sample(kernel, *args, **kwargs)

    monkeypatch.setattr(cudaq, "sample", spy)
    find_inputs(3, shots=SHOTS, seed=SEED)
    assert calls == [_require("grover_search")] * grover.MAX_ITERATIONS


def test_find_inputs_filters_every_wrong_candidate(find_inputs, monkeypatch):
    # Worse than any real noise: every sample returns all 16 bitstrings, so
    # every wrong and every invalid candidate shows up. The classical check
    # must drop them all, without crashing and without running a circuit.
    monkeypatch.setattr(cudaq, "sample", lambda *args, **kwargs: list(INPUT_BITSTRINGS))
    for rule in RULES:
        assert find_inputs(rule, shots=SHOTS, seed=SEED) == EXPECTED_INPUTS[rule]


@pytest.mark.parametrize(
    ("kwargs", "error"),
    [
        ({"rule": 0}, ValueError),
        ({"rule": 6}, ValueError),
        ({"rule": True}, TypeError),
        ({"rule": 2.0}, TypeError),
        ({"rule": 2, "shots": 0}, ValueError),
        ({"rule": 2, "shots": -1}, ValueError),
    ],
)
def test_find_inputs_rejects_bad_arguments(find_inputs, kwargs, error):
    rule = kwargs.pop("rule")
    with pytest.raises(error):
        find_inputs(rule, **kwargs)

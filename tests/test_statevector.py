import math

import cudaq
import pytest

from qengine import (
    apply_rules,
    decode,
    input_amplitudes,
    input_distribution,
    input_probabilities,
    leaked_probability,
)
from qengine.statevector import INPUT_BITSTRINGS

UNIFORM = dict.fromkeys(INPUT_BITSTRINGS, 1 / len(INPUT_BITSTRINGS))


@pytest.fixture(params=["qpp-cpu", "density-matrix-cpu"])
def target(request):
    """Run the test on a state-vector and on a density-matrix simulator."""
    cudaq.set_target(request.param)
    yield request.param
    cudaq.reset_target()


@cudaq.kernel
def only_q2():
    q = cudaq.qvector(9)
    x(q[2])


@cudaq.kernel
def minus_on_q0():
    q = cudaq.qvector(9)
    x(q[0])
    z(q[0])


@cudaq.kernel
def all_inputs(uncompute: bool):
    q = cudaq.qvector(9)
    h(q[0:4])
    apply_rules(q)
    if uncompute:
        cudaq.adjoint(apply_rules, q)


@cudaq.kernel
def all_inputs_with_two_spare_qubits():
    q = cudaq.qvector(11)
    h(q[0:4])


@cudaq.kernel
def all_inputs_with_partial_leak(theta: float):
    # Probability sin^2(theta/2) that the spare qubit q9 is 1.
    q = cudaq.qvector(10)
    h(q[0:4])
    ry(theta, q[9])


@cudaq.kernel
def flag_set_on_zero_input():
    q = cudaq.qvector(9)
    x(q[4])


@cudaq.kernel
def three_qubits():
    q = cudaq.qvector(3)
    x(q[0])


@cudaq.kernel
def q0_and_q3_biased():
    # q0 is 1 with probability 0.25, q3 is always 1, q5 is always 1.
    q = cudaq.qvector(9)
    ry(math.pi / 3, q[0])
    x(q[3])
    x(q[5])


def test_keys_match_sample_bitstrings_and_decode(target):
    probabilities = input_probabilities(cudaq.get_state(only_q2))
    sampled = cudaq.sample(only_q2, shots_count=1).most_probable()
    assert sampled[:4] == "0010"
    assert list(probabilities) == list(INPUT_BITSTRINGS)
    assert probabilities["0010"] == pytest.approx(1.0)
    assert decode("0010") == (None, "A")


def test_amplitudes_keep_the_sign():
    assert input_amplitudes(cudaq.get_state(minus_on_q0))["1000"] == pytest.approx(-1.0)


def test_density_matrix_has_no_amplitudes():
    cudaq.set_target("density-matrix-cpu")
    try:
        with pytest.raises(ValueError, match="density matrix"):
            input_amplitudes(cudaq.get_state(only_q2))
    finally:
        cudaq.reset_target()


@pytest.mark.parametrize("kernel_and_args", [(all_inputs, True), (all_inputs_with_two_spare_qubits,)])
def test_equal_superposition(target, kernel_and_args):
    state = cudaq.get_state(*kernel_and_args)
    assert input_probabilities(state) == pytest.approx(UNIFORM)
    assert leaked_probability(state) == pytest.approx(0.0, abs=1e-9)
    if target == "qpp-cpu":
        assert all(amp == pytest.approx(0.25) for amp in input_amplitudes(state).values())


def test_flags_left_computed_count_as_leak(target):
    # Every input sets exactly one rule flag, so without the uncompute all of
    # the probability sits in states where some flag is 1.
    state = cudaq.get_state(all_inputs, False)
    assert leaked_probability(state) == pytest.approx(1.0)
    # Summed over the flags, each input is still measured 1/16 of the time.
    assert input_probabilities(state) == pytest.approx(UNIFORM)


@pytest.mark.parametrize("theta", [0.3, 0.7, math.pi / 2, 2.5])
def test_partial_leak(target, theta):
    state = cudaq.get_state(all_inputs_with_partial_leak, theta)
    assert leaked_probability(state) == pytest.approx(math.sin(theta / 2) ** 2, abs=1e-9)
    assert input_probabilities(state) == pytest.approx(UNIFORM)


def test_probabilities_sum_over_other_qubits_but_amplitudes_do_not():
    # Input 0000 with flag q4 set: measuring the inputs always gives 0000, but
    # the amplitude of 0000 with every other qubit at 0 is 0.
    state = cudaq.get_state(flag_set_on_zero_input)
    assert input_probabilities(state)["0000"] == pytest.approx(1.0)
    assert input_amplitudes(state)["0000"] == pytest.approx(0.0)
    assert leaked_probability(state) == pytest.approx(1.0)


def test_input_bit_order_with_uneven_probabilities(target):
    # q0 = 1 with probability 0.25 and q3 = 1 always: "1001" and "0001".
    probabilities = input_probabilities(cudaq.get_state(q0_and_q3_biased))
    assert probabilities["1001"] == pytest.approx(0.25)
    assert probabilities["0001"] == pytest.approx(0.75)


def test_fewer_qubits_than_inputs_is_rejected():
    state = cudaq.get_state(three_qubits)
    for helper in (input_amplitudes, input_probabilities, leaked_probability):
        with pytest.raises(ValueError, match="at least 4 qubits"):
            helper(state)


def test_input_distribution_exact(target):
    distribution = input_distribution(q0_and_q3_biased)
    assert distribution["1001"] == pytest.approx(0.25)
    assert distribution["0001"] == pytest.approx(0.75)
    assert sum(distribution.values()) == pytest.approx(1.0)


def test_input_distribution_exact_passes_kernel_arguments(target):
    assert input_distribution(all_inputs, False) == pytest.approx(UNIFORM)


def test_input_distribution_sampled(target):
    cudaq.set_random_seed(13)
    distribution = input_distribution(q0_and_q3_biased, shots=4000)
    assert list(distribution) == list(INPUT_BITSTRINGS)
    assert sum(distribution.values()) == pytest.approx(1.0)
    # Standard error is about 0.007 at 4000 shots; 0.05 is a wide margin.
    assert distribution["1001"] == pytest.approx(0.25, abs=0.05)
    assert distribution["0001"] == pytest.approx(0.75, abs=0.05)


@cudaq.kernel
def measures_flags():
    q = cudaq.qvector(9)
    x(q[0])
    x(q[5])
    mz(q[4:9])


@cudaq.kernel
def measures_two_inputs():
    q = cudaq.qvector(9)
    x(q[0])
    mz(q[0])
    mz(q[1])


@pytest.mark.parametrize("kernel", [measures_flags, measures_two_inputs])
def test_input_distribution_sampled_rejects_a_kernel_that_measures(kernel):
    # Its bitstrings hold only the measured qubits, so their first 4
    # characters are not the inputs: reading them would be silently wrong.
    with pytest.raises(ValueError, match="remove its mz"):
        input_distribution(kernel, shots=10)

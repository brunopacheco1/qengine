"""Read a simulated state, or a kernel's results, in `cudaq.sample` bit order.

These helpers are for the checkpoints and tests in docs/implementation-plan.md.
A Grover step is correct when the 16 input states have the expected
probabilities *and* every other qubit (rule flags, ancillas) is back at |0>.
Both are easy to misread by hand, because CUDA-Q 0.17 exposes a state in three
different orders:

    state.amplitude("0010...")  qubit 0 first, like sample bitstrings
    numpy.array(state)[i]       little-endian: i = q0 + 2*q1 + 4*q2 + ...
    state[i]                    big-endian: qubit 0 is the highest bit of i

Every key returned here is a 4-character bitstring in the first order, so it
matches what `cudaq.sample` prints and what `qengine.decode` accepts.

The helpers read both kinds of simulated state: a state vector (the default
`qpp-cpu` target) and a density matrix (the `density-matrix-cpu` target, which
noise models need). A density matrix has probabilities but no signed
amplitudes, so `input_amplitudes` only accepts a state vector.

The input qubits must be q0 to q3. Every other qubit is "not an input".
"""

from collections.abc import Callable

import cudaq
import numpy as np

from qengine.rules import INPUT_QUBITS

INPUT_BITSTRINGS: tuple[str, ...] = tuple(
    format(i, f"0{INPUT_QUBITS}b") for i in range(2**INPUT_QUBITS)
)


def input_amplitudes(state: cudaq.State) -> dict[str, complex]:
    """Return the amplitude of each input state, with every other qubit at 0.

    Keys are 4-character bitstrings, qubit 0 first. The sign matters: after an
    oracle the marked states are negative, which probabilities would hide.
    Only a state vector has amplitudes; a density matrix raises ValueError.
    """
    _check_qubit_count(state)
    if _is_density_matrix(state):
        raise ValueError(
            "a density matrix has no amplitudes; use input_probabilities, "
            "or run on a state-vector target such as qpp-cpu"
        )
    padding = "0" * (state.num_qubits() - INPUT_QUBITS)
    amplitudes = state.amplitudes([bits + padding for bits in INPUT_BITSTRINGS])
    return dict(zip(INPUT_BITSTRINGS, amplitudes, strict=True))


def input_probabilities(state: cudaq.State) -> dict[str, float]:
    """Return the probability of each input state, summed over all other qubits.

    This is what you would see if you measured only the 4 input qubits. When
    nothing has leaked (see `leaked_probability`) it equals the probability of
    the input state with every other qubit at 0.
    """
    by_input = _probabilities_by_input(state)
    return dict(zip(INPUT_BITSTRINGS, by_input.sum(axis=0).tolist(), strict=True))


def leaked_probability(state: cudaq.State) -> float:
    """Return the probability that some qubit after the inputs is not 0.

    This should be 0 (up to rounding) after every complete oracle call. If it
    is not, the rule flags or ancillas were not uncomputed. They are then
    still entangled with the inputs, and the input states can no longer
    interfere with each other, which is what Grover's diffusion step needs.
    """
    by_input = _probabilities_by_input(state)
    return float(by_input.sum() - by_input[0].sum())


def input_distribution(
    kernel: Callable, *args, shots: int | None = None
) -> dict[str, float]:
    """Run `kernel(*args)` and return the probability of each input state.

    The kernel must not measure: with no `mz`, `cudaq.sample` measures every
    qubit and `cudaq.get_state` returns the whole state. With `shots`, a
    kernel that measures is rejected with ValueError, because its bitstrings
    would not start with the 4 input qubits.

    - `shots=None`: exact, from `cudaq.get_state`. Needs a simulator target.
    - `shots=n`: estimated from `cudaq.sample` with n shots. Works on any
      target, including noisy simulators and real hardware.

    Either way the probabilities are summed over every non-input qubit, so the
    same call compares an ideal run, a noisy run and a hardware run.
    """
    if shots is None:
        return input_probabilities(cudaq.get_state(kernel, *args))
    qubits = cudaq.estimate_resources(kernel, *args).num_qubits
    counts = cudaq.sample(kernel, *args, shots_count=shots)
    distribution = dict.fromkeys(INPUT_BITSTRINGS, 0.0)
    for bits, count in counts.items():
        if len(bits) != qubits:
            raise ValueError(
                f"the kernel measures {len(bits)} of its {qubits} qubits; "
                "remove its mz so that every qubit is measured"
            )
        distribution[bits[:INPUT_QUBITS]] += count / shots
    return distribution


def _probabilities_by_input(state: cudaq.State) -> np.ndarray:
    """Return basis-state probabilities as a 2-D array [rest, inputs].

    Row r holds the 16 input states (numpy order) with the other qubits in
    state r, so row 0 is "every other qubit at 0". Columns are reordered to
    INPUT_BITSTRINGS, qubit 0 first.
    """
    _check_qubit_count(state)
    data = np.array(state)
    probabilities = np.real(np.diag(data)) if data.ndim == 2 else np.abs(data) ** 2
    by_input = probabilities.reshape(-1, 2**INPUT_QUBITS)
    # numpy column c has q0 in bit 0 of c; INPUT_BITSTRINGS has q0 first.
    columns = [int(bits[::-1], 2) for bits in INPUT_BITSTRINGS]
    return by_input[:, columns]


def _is_density_matrix(state: cudaq.State) -> bool:
    return np.array(state).ndim == 2


def _check_qubit_count(state: cudaq.State) -> None:
    if state.num_qubits() < INPUT_QUBITS:
        raise ValueError(
            f"expected at least {INPUT_QUBITS} qubits (the inputs), "
            f"got {state.num_qubits()}"
        )

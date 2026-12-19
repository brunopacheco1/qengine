"""Phase 1: find every input that hits a rule, with Grover's algorithm.

The forward question, "which rule does this input hit?", is `evaluate`. This
module answers the reverse question, "which inputs hit this rule?", as a
search over the 16 states of the 4 input qubits (docs/implementation-plan.md,
Phase 1).

Grover's algorithm in one paragraph: start with every input equally likely
(step 1.1). The oracle flips the sign of the amplitude of every input that
hits the rule (1.2, 1.3). A sign alone changes no probability, but the
diffusion then reflects every amplitude around their mean (1.4). The flipped
amplitudes sit far below the mean, so they land far above it: the matches
grow and the rest shrink. Repeating oracle + diffusion keeps turning the
state towards the matches, for about pi/4 * sqrt(N/M) rounds; after that it
turns past them again (1.5). Sampling then gives a match most of the time,
and each candidate is checked classically (1.6).

Qubit layout: q0-q1 input1, q2-q3 input2, q4-q8 the flags of rules 1-5
(see rules.py). No extra ancillas.
"""

import math

import cudaq

from qengine.encoding import Value, decode
from qengine.engine import classical_rule
from qengine.rules import FIRST_RULE_QUBIT, INPUT_QUBITS, NUM_QUBITS, RULE_COUNT, apply_rules

SEARCH_SPACE = 2**INPUT_QUBITS  # N = 16, including the 7 invalid `11` encodings

# The largest useful number of iterations when M is unknown: M >= 1, so
# pi/4 * sqrt(N/M) is at most pi/4 * sqrt(16) = pi, and we round down to 3.
MAX_ITERATIONS = math.floor(math.pi / 4 * math.sqrt(SEARCH_SPACE))

# Shots per iteration count. On an ideal simulator, with 20 the chance that
# running find_inputs once per rule misses any of the 9 matches is ~3e-11.
DEFAULT_SHOTS = 100


@cudaq.kernel
def mark_valid_matches(q: cudaq.qview, rule: int):
    """Flip the sign of every valid input that hits `rule` (steps 1.2, 1.3).

    Compute, phase flip, uncompute:

    1. `apply_rules` writes the answer into the flags: flag f = 1 exactly for
       the inputs that hit `rule`.
    2. Flip the phase where f AND input1 is valid AND input2 is valid.
    3. `adjoint(apply_rules)` clears the flags again. If they stayed set, they
       would record which inputs were marked. The inputs would then be
       entangled with the flags, and the diffusion could no longer make the
       input amplitudes interfere.

    Step 2 without ancillas. An input is invalid when both its bits are 1:
    a = q0 AND q1, b = q2 AND q3. We want a sign of (-1)^(f * not a * not b).
    Over GF(2) (bits with XOR as addition):

        f * (1 + a) * (1 + b) = f + f*a + f*b + f*a*b

    Signs multiply, and (-1)^(x + y) = (-1)^x * (-1)^y. So four phase flips,
    one per term, give exactly the sign we want. A phase flip of a product of
    bits is a Z gate on one of them, controlled by the others:

        f        -> z on the flag
        f*a      -> z on the flag, controlled by q0 and q1
        f*b      -> z on the flag, controlled by q2 and q3
        f*a*b    -> z on the flag, controlled by q0, q1, q2 and q3

    Check with an invalid input that hits the rule, a = 1, b = 0: the terms
    are 1, 1, 0, 0, so two flips cancel and the sign stays +. With a valid
    match, a = b = 0, only the first term is 1: one flip, sign -.
    """
    flag = FIRST_RULE_QUBIT + rule - 1

    apply_rules(q)

    z(q[flag])
    z.ctrl(q[0], q[1], q[flag])
    z.ctrl(q[2], q[3], q[flag])
    z.ctrl(q[0], q[1], q[2], q[3], q[flag])

    cudaq.adjoint(apply_rules, q)


@cudaq.kernel
def diffuse(q: cudaq.qview):
    """Reflect the 4 input amplitudes around their mean (step 1.4).

    The reflection we want is around |s>, the equal superposition from step
    1.1. Reflecting around |0000> is easy: flip the sign of |0000> only. And
    H on every input turns |s> into |0000> and back (H is its own inverse).
    So: H, reflect around |0000>, H.

    Flipping the sign of |0000> only: X on every input turns |0000> into
    |1111>, a Z controlled by three inputs onto the fourth flips the sign of
    |1111> only, and X again turns it back. This flips |0000> instead of
    "everything except |0000>", so the whole diffusion is the textbook one
    times -1. A global sign changes no probability, so it does not matter.

    Only the input qubits take part: the flags are |0> here, and they must
    stay out of the reflection.
    """
    h(q[0:4])
    x(q[0:4])
    z.ctrl(q[0], q[1], q[2], q[3])
    x(q[0:4])
    h(q[0:4])


@cudaq.kernel
def grover_iterations(q: cudaq.qview, rule: int, iterations: int):
    """Prepare the inputs of `q`, then run `iterations` rounds of oracle + diffusion."""
    # Step 1.1: every input state with amplitude 1/4, the flags at |0>.
    h(q[0:4])

    for _ in range(iterations):
        mark_valid_matches(q, rule)
        diffuse(q)


@cudaq.kernel
def grover_circuit(rule: int, iterations: int):
    """The whole search circuit, with no measurement.

    The same kernel serves the exact tests (`cudaq.get_state`), sampling on a
    simulator (`cudaq.sample` measures every qubit when the kernel measures
    none) and gate counting (`cudaq.estimate_resources`).
    """
    q = cudaq.qvector(9)
    grover_iterations(q, rule, iterations)


@cudaq.kernel
def grover_search(rule: int, iterations: int):
    """The same circuit, measuring only the 4 input qubits.

    This is the kernel to sample on hardware. Only the inputs carry the
    answer. Also, the README of qasm3-qpu-bridge says its `ibm` target can
    return extra helper bits for a kernel without `mz` that has gates with 3
    or more controls (this one has 3 and 4). That did not happen with cudaq
    0.17 on the bridge's fake IBM server, but with `mz(q[0:4])` every
    bitstring has exactly 4 characters, qubit 0 first, either way.
    """
    q = cudaq.qvector(9)
    grover_iterations(q, rule, iterations)
    mz(q[0:4])


def find_inputs(
    rule: int, *, shots: int = DEFAULT_SHOTS, seed: int | None = None
) -> frozenset[tuple[Value, Value]]:
    """Return every valid input pair that hits `rule` (steps 1.5, 1.6).

    The number of matches M is part of the answer, so we cannot pick the best
    number of iterations in advance. Instead we run k = 1, 2, ..., up to
    MAX_ITERATIONS, sample each `shots` times, and keep every candidate that
    `classical_rule` confirms. Some k is close to the best one for any M, and
    checking a candidate classically is cheap. The check never runs on the
    quantum target, so on noisy hardware a wrong candidate is dropped, not
    sent as another job.

    `seed`, if given, is passed to `cudaq.set_random_seed`, which makes the
    sampling reproducible on a simulator. It changes CUDA-Q's global random
    state.

    It runs on whatever target is set. On real hardware each `cudaq.sample`
    is one job, so a call costs exactly MAX_ITERATIONS (3) jobs:

        cudaq.set_target("ibm", backend="ibm_fez")   # needs qasm3-qpu-bridge
        find_inputs(3, shots=100)
    """
    if not isinstance(rule, int) or isinstance(rule, bool):
        raise TypeError(f"rule must be an int, got {type(rule).__name__}")
    if not 1 <= rule <= RULE_COUNT:
        raise ValueError(f"rule must be between 1 and {RULE_COUNT}, got {rule}")
    if not isinstance(shots, int) or isinstance(shots, bool) or shots < 1:
        raise ValueError(f"shots must be a positive int, got {shots!r}")
    if seed is not None:
        cudaq.set_random_seed(seed)

    found: set[tuple[Value, Value]] = set()
    for iterations in range(1, MAX_ITERATIONS + 1):
        counts = cudaq.sample(grover_search, rule, iterations, shots_count=shots)
        for bits in counts:
            pair = decode(bits)
            if pair is not None and classical_rule(*pair) == rule:
                found.add(pair)
    return frozenset(found)


assert NUM_QUBITS == 9, "grover_circuit allocates 9 qubits: 4 inputs and 5 flags"

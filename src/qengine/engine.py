"""Forward evaluation: which rule does an input pair hit?

Two ways to answer it:

- `evaluate` runs the rule circuit (`apply_rules`) on the current CUDA-Q target.
- `classical_rule` is the same first-match logic in plain Python. It never
  touches a quantum target, so Grover's search uses it to check candidates
  cheaply, even while the target is real hardware. tests/test_engine.py checks
  that both agree on every valid input.
"""

import cudaq

from qengine.encoding import VALUES, Value, encode
from qengine.rules import FIRST_RULE_QUBIT, apply_rules


@cudaq.kernel
def evaluate_kernel(bits: list[int]):
    q = cudaq.qvector(9)
    for i in range(4):
        if bits[i] == 1:
            x(q[i])
    apply_rules(q)
    mz(q)


def evaluate(input1: Value, input2: Value) -> int:
    """Return the 1-based id of the rule that the input pair hits."""
    # The input is a basis state and the circuit is classical-reversible,
    # so the outcome is deterministic and one shot is enough.
    counts = cudaq.sample(evaluate_kernel, encode(input1, input2), shots_count=1)
    return fired_rule(counts.most_probable())


def classical_rule(input1: Value, input2: Value) -> int:
    """Return the rule the input pair hits, without any quantum circuit.

    The rules from rules.py, first match wins.
    """
    for value in (input1, input2):
        if value not in VALUES:
            raise ValueError(f"Unknown input value {value!r}, expected one of {VALUES}")
    if input2 == "A" and input1 in ("A", "B"):
        return 1
    if input1 == "A":
        return 2
    if input2 == "A":
        return 3
    if input2 == "B":
        return 4
    return 5


def fired_rule(bitstring: str) -> int:
    """Return the rule id from a full measurement bitstring.

    CUDA-Q bitstrings list qubit 0 first.
    """
    flags = bitstring[FIRST_RULE_QUBIT:]
    fired = [i + 1 for i, flag in enumerate(flags) if flag == "1"]
    if len(fired) != 1:
        raise RuntimeError(f"Expected exactly one rule flag, got {bitstring!r}")
    return fired[0]

"""qengine: can a rules engine benefit from quantum computing?"""

from qengine.encoding import VALUES, decode, encode
from qengine.engine import classical_rule, evaluate
from qengine.grover import find_inputs, grover_circuit, grover_search
from qengine.rules import FIRST_RULE_QUBIT, INPUT_QUBITS, NUM_QUBITS, RULE_COUNT, apply_rules
from qengine.statevector import (
    input_amplitudes,
    input_distribution,
    input_probabilities,
    leaked_probability,
)

__all__ = [
    "FIRST_RULE_QUBIT",
    "INPUT_QUBITS",
    "NUM_QUBITS",
    "RULE_COUNT",
    "VALUES",
    "apply_rules",
    "classical_rule",
    "decode",
    "encode",
    "evaluate",
    "find_inputs",
    "grover_circuit",
    "grover_search",
    "input_amplitudes",
    "input_distribution",
    "input_probabilities",
    "leaked_probability",
]

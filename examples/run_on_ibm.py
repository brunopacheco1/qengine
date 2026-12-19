"""Run one Grover search on IBM hardware and compare it with the ideal result.

Needs Linux (on a Mac, a Linux container: see the README),
`pip install -e ".[ibm]"` and the two variables qasm3-qpu-bridge reads, either
exported or in a `.env` file at the repository root (git-ignored; never put
them in code or commits):

    IBM_QUANTUM_API_KEY=...
    IBM_QUANTUM_CRN=crn:v1:...

    python examples/run_on_ibm.py --rule 3 --iterations 1 --shots 1000

This sends ONE job, which spends QPU time. To try the script for free first,
start the bridge's fake IBM server (tests/fake_ibm_server.py in the
qasm3-qpu-bridge repository) and pass --fake http://localhost:62455.

What to expect: on ibm_fez the circuit for k = 1 becomes about 650 two-qubit
gates (about 1400 for k = 2), measured on the fake server. Noise grows with
every gate, so the result may be close to pure chance (1/16 per input). The
interesting number is how far the matches rise above that.
"""

import argparse
import os
import sys
from pathlib import Path

import cudaq

from qengine import classical_rule, decode, input_distribution
from qengine.grover import grover_circuit, grover_search
from qengine.statevector import INPUT_BITSTRINGS


CREDENTIALS = ("IBM_QUANTUM_API_KEY", "IBM_QUANTUM_CRN")


def load_dotenv(path: Path) -> None:
    """Set the IBM variables from a `.env` file, unless they are already set.

    Accepts `KEY=value`, `export KEY=value` and quoted values. Only the two
    IBM variables are read, and their values are never printed.
    """
    if not path.is_file():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.removeprefix("export ").split("=", 1)
        key, value = key.strip(), value.strip().strip("\"'")
        if key in CREDENTIALS:
            os.environ.setdefault(key, value)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--rule", type=int, default=3)
    parser.add_argument("--iterations", type=int, default=1)
    parser.add_argument("--shots", type=int, default=1000)
    parser.add_argument("--backend", default="ibm_fez")
    parser.add_argument("--fake", metavar="URL", help="fake IBM server, e.g. http://localhost:62455")
    args = parser.parse_args()

    matches = [bits for bits in INPUT_BITSTRINGS
               if (pair := decode(bits)) is not None and classical_rule(*pair) == args.rule]

    # The ideal answer, exact, on the local simulator (no job).
    ideal = input_distribution(grover_circuit, args.rule, args.iterations)

    if not any(target.name == "ibm" for target in cudaq.get_targets()):
        sys.exit("The CUDA-Q target 'ibm' is missing. It comes from qasm3-qpu-bridge, which "
                 "installs on Linux only: on a Mac, run this in a Linux container (see the "
                 "README), after pip install -e '.[ibm]'.")

    target = {"backend": args.backend}
    if not args.fake:
        load_dotenv(Path(__file__).resolve().parent.parent / ".env")
        missing = [name for name in CREDENTIALS if not os.environ.get(name)]
        if missing:
            sys.exit(f"Missing {', '.join(missing)}: export them or put them in .env.")
    else:
        os.environ.setdefault("IBM_QUANTUM_API_KEY", "test-key")
        os.environ.setdefault("IBM_QUANTUM_CRN", "test-crn")
        target |= {"url": f"{args.fake}/api", "iam_url": f"{args.fake}/identity/token"}
    cudaq.set_target("ibm", **target)

    counts = cudaq.sample(grover_search, args.rule, args.iterations, shots_count=args.shots)
    measured = {bits: counts.count(bits) / args.shots for bits in INPUT_BITSTRINGS}

    print(f"rule {args.rule}, k = {args.iterations}, {args.shots} shots on {args.backend}"
          f"{' (fake server)' if args.fake else ''}")
    print(f"{'input':>6} {'pair':>14} {'ideal':>7} {'measured':>9}")
    for bits in INPUT_BITSTRINGS:
        mark = "  <- match" if bits in matches else ""
        print(f"{bits:>6} {str(decode(bits)):>14} {ideal[bits]:7.3f} {measured[bits]:9.3f}{mark}")
    chance = len(matches) / len(INPUT_BITSTRINGS)
    print(f"\nprobability on the matches: ideal {sum(ideal[b] for b in matches):.3f}, "
          f"measured {sum(measured[b] for b in matches):.3f}, pure chance {chance:.3f}")


if __name__ == "__main__":
    main()

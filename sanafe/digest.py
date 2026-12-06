"""A digest of everything a run of a chip produces, taken step by step.

A run is hashed one step at a time. For each step the spike trace, the potential trace, the
message trace, the perf trace, the simulated time and the energy are written as JSON with sorted
keys and hashed with SHA-256. The hashes of the steps are kept, and the same bytes, in order, feed
one running hash that is the digest of the run. The first step in which two runs differ is then
known without keeping any output.

The streamed digest is a digest of single-step calls. It is not comparable with the pinned
digests of the test modules, which hash the output of one call that runs all the steps.

``connectivity_digest`` hashes the connectivity of every core when the chip exposes it. Two
records are compared with ``compare`` or with ``python -m sanafe.digest A.json B.json``.
"""
import hashlib
import json
import sys

import numpy as np

CONNECTIVITY_KEYS = ("axon", "offset", "post", "unit", "address")


def payload(out, *, neuron_trace=False):
    """Return the part of one ``chip.sim`` output that a digest covers, as plain data."""
    result = {
        "spike_trace": [[[n.group_name, n.neuron_offset] for n in step]
                        for step in out["spike_trace"]],
        "potential_trace": out["potential_trace"],
        "message_trace": out["message_trace"],
        "perf_trace": out["perf_trace"],
        "sim_time": out["sim_time"],
        "energy": out["energy"],
    }
    if neuron_trace:
        result["neuron_trace"] = out["neuron_trace"]
    return result


def run_digest(chip, steps, *, timing_model="detailed", neuron_trace=False):
    """Run ``steps`` single steps on ``chip`` and return the digest of the run.

    The result holds ``digest`` (the running hash over the steps), ``step_digests`` (one hash per
    step) and ``steps``. No output is kept after its step is hashed.
    """
    running = hashlib.sha256()
    step_digests = []
    for _ in range(steps):
        out = chip.sim(1, timing_model=timing_model, spike_trace=True, potential_trace=True,
                       message_trace=True, perf_trace=True,
                       neuron_trace=True if neuron_trace else None)
        data = json.dumps(payload(out, neuron_trace=neuron_trace), sort_keys=True).encode()
        step_digests.append(hashlib.sha256(data).hexdigest())
        running.update(data)
        del out, data
    return {"digest": running.hexdigest(), "step_digests": step_digests, "steps": steps}


def connectivity_digest(chip):
    """Return the SHA-256 of the connectivity of every core, or None when the chip has none.

    Each core contributes the ``int64`` bytes of its arrays in the order of ``CONNECTIVITY_KEYS``.
    """
    reader = getattr(chip, "core_connectivity", None)
    if reader is None:
        return None
    running = hashlib.sha256()
    for core in range(chip.core_count):
        arrays = reader(core)
        for key in CONNECTIVITY_KEYS:
            running.update(np.asarray(arrays[key], dtype=np.int64).tobytes())
    return running.hexdigest()


def compare(a, b):
    """Compare two records of ``run_digest``, with an optional ``connectivity_digest`` each.

    Returns ``equal`` (the run digests are equal), ``first_differing_step`` (the index of the
    first step whose digests differ, or None) and ``connectivity_equal`` (None when either record
    has no ``connectivity_digest``).
    """
    first = None
    for index, (x, y) in enumerate(zip(a["step_digests"], b["step_digests"])):
        if x != y:
            first = index
            break
    if first is None and len(a["step_digests"]) != len(b["step_digests"]):
        first = min(len(a["step_digests"]), len(b["step_digests"]))
    ca, cb = a.get("connectivity_digest"), b.get("connectivity_digest")
    return {
        "equal": a["digest"] == b["digest"],
        "first_differing_step": first,
        "connectivity_equal": None if ca is None or cb is None else ca == cb,
    }


def main(argv=None):
    """Compare two record files. Exit 0 when they agree, 1 when they do not."""
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 2:
        print("usage: python -m sanafe.digest A.json B.json", file=sys.stderr)
        return 2
    records = []
    for path in argv:
        with open(path) as handle:
            records.append(json.load(handle))
    result = compare(*records)
    if result["equal"] and result["connectivity_equal"] is not False:
        print("equal True")
        return 0
    print(f"equal False first step {result['first_differing_step']} "
          f"connectivity {result['connectivity_equal']}")
    return 1


if __name__ == "__main__":
    sys.exit(main())

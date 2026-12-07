"""A digest of everything a run of a chip produces, taken step by step.

A run is hashed one step at a time. For each step the spike trace, the potential trace, the
message trace, the perf trace, the simulated time and the energy are written as JSON with sorted
keys and hashed with SHA-256. The hashes of the steps are kept, and the same bytes, in order, feed
one running hash that is the digest of the run. The first step in which two runs differ is then
known without keeping any output.

The streamed digest is a digest of single-step calls. It is not comparable with the pinned
digests of the test modules, which hash the output of one call that runs all the steps.

Beside the run digest, ``run_digest`` gives a thread-invariant digest, taken the same way from
``thread_invariant_payload``. With more than one processing thread the id of each message and the
order of the messages of a step in the message trace depend on the schedule of the threads. The
thread-invariant digest drops the id and orders the messages of each step by their content, and
hashes every other output as the run digest hashes it. It is the digest to compare between runs on
different numbers of threads.

``connectivity_digest`` hashes the connectivity of every core when the chip exposes it. Two
records are compared with ``compare`` or with ``python -m sanafe.digest A.json B.json``.
"""
import hashlib
import json
import sys

import numpy as np

CONNECTIVITY_KEYS = ("axon", "offset", "post", "unit", "address")
THREAD_INVARIANT_SWITCH = "--thread-invariant"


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


def canonical_messages(step_messages):
    """Return the messages of one step without their ids, in an order the threads cannot change.

    The chip draws the id of a message from one atomic counter in the thread that processes the
    sending core, and the message trace lists the messages of a step sorted by id, so with more
    than one processing thread both the ids and that order depend on the schedule of the threads.
    Each message is kept without ``mid``, and the messages are sorted by the JSON text of their
    other fields with sorted keys, a total order over their content. Messages equal in every other
    field cannot be told apart, so their order does not matter.
    """
    kept = [{key: value for key, value in message.items() if key != "mid"}
            for message in step_messages]
    return sorted(kept, key=lambda message: json.dumps(message, sort_keys=True))


def thread_invariant_payload(out, *, neuron_trace=False):
    """Return ``payload(out)`` with the messages of each step in ``canonical_messages`` form.

    The message trace is the only output whose content or order depends on the number of
    processing threads. The spike, potential and neuron traces walk the groups in name order and
    their neurons in offset order, and the perf trace, the simulated time and the energy are
    summed over the tiles and cores in order after the parallel loops, so they are kept as the run
    digest keeps them.
    """
    result = payload(out, neuron_trace=neuron_trace)
    result["message_trace"] = [canonical_messages(step) for step in out["message_trace"]]
    return result


def run_digest(chip, steps, *, timing_model="detailed", neuron_trace=False,
               processing_threads=1):
    """Run ``steps`` single steps on ``chip`` and return the digest of the run.

    The result holds ``digest`` (the running hash over the steps), ``step_digests`` (one hash per
    step), ``steps``, ``processing_threads``, and ``thread_invariant_digest`` and
    ``thread_invariant_step_digests``, taken the same way from ``thread_invariant_payload``. No
    output is kept after its step is hashed.

    ``processing_threads`` is passed to ``chip.sim``, and the record holds it as requested. The
    chip runs ``min(omp_get_num_procs(), processing_threads)`` OpenMP threads, and a build without
    OpenMP runs one thread and prints a warning. A count below one is refused, since
    ``omp_set_num_threads`` of libgomp and of LLVM libomp then gives one thread, the default of
    ``chip.sim`` included, whatever ``OMP_NUM_THREADS`` says.
    """
    if (isinstance(processing_threads, bool) or not isinstance(processing_threads, int)
            or processing_threads < 1):
        raise ValueError(f"processing_threads must be an integer of at least 1, not "
                         f"{processing_threads!r}")
    running = hashlib.sha256()
    invariant = hashlib.sha256()
    step_digests = []
    invariant_step_digests = []
    for _ in range(steps):
        out = chip.sim(1, timing_model=timing_model, processing_threads=processing_threads,
                       spike_trace=True, potential_trace=True, message_trace=True,
                       perf_trace=True, neuron_trace=True if neuron_trace else None)
        data = json.dumps(payload(out, neuron_trace=neuron_trace), sort_keys=True).encode()
        step_digests.append(hashlib.sha256(data).hexdigest())
        running.update(data)
        data = json.dumps(thread_invariant_payload(out, neuron_trace=neuron_trace),
                          sort_keys=True).encode()
        invariant_step_digests.append(hashlib.sha256(data).hexdigest())
        invariant.update(data)
        del out, data
    return {"digest": running.hexdigest(), "step_digests": step_digests, "steps": steps,
            "processing_threads": processing_threads,
            "thread_invariant_digest": invariant.hexdigest(),
            "thread_invariant_step_digests": invariant_step_digests}


def connectivity_digest(chip):
    """Return the SHA-256 of the connectivity of every core, or None when the chip has none.

    Each core contributes the ``int64`` bytes of its arrays in the order of ``CONNECTIVITY_KEYS``.
    ``post`` is the chip's running neuron id, which ``clear_hw`` does not reset, so a chip that
    loads a second network, or loads again after a failed load, numbers its neurons on from where
    it stopped. Connectivity digests are therefore comparable only between fresh chips, each
    loaded once.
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


def first_differing(a, b):
    """Return the index of the first entry where two lists of step digests differ, or None."""
    for index, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return index
    if len(a) != len(b):
        return min(len(a), len(b))
    return None


def compare(a, b):
    """Compare two records of ``run_digest``, with an optional ``connectivity_digest`` each.

    Returns ``equal`` (the run digests are equal), ``first_differing_step`` (the index of the
    first step whose digests differ, or None) and ``connectivity_equal`` (None when either record
    has no ``connectivity_digest``). When both records hold ``thread_invariant_digest``, it also
    returns ``thread_invariant_equal`` and ``first_differing_thread_invariant_step``.
    """
    ca, cb = a.get("connectivity_digest"), b.get("connectivity_digest")
    result = {
        "equal": a["digest"] == b["digest"],
        "first_differing_step": first_differing(a["step_digests"], b["step_digests"]),
        "connectivity_equal": None if ca is None or cb is None else ca == cb,
    }
    if "thread_invariant_digest" in a and "thread_invariant_digest" in b:
        result["thread_invariant_equal"] = (a["thread_invariant_digest"]
                                            == b["thread_invariant_digest"])
        result["first_differing_thread_invariant_step"] = first_differing(
            a["thread_invariant_step_digests"], b["thread_invariant_step_digests"])
    return result


def main(argv=None):
    """Compare two record files. Exit 0 when they agree, 1 when they do not, 2 on a usage error.

    By default the records agree when their run digests are equal and neither the connectivity
    digests nor the thread-invariant digests, where both records hold them, differ. With
    ``--thread-invariant`` they agree when their thread-invariant digests are equal and their
    connectivity digests do not differ, which compares runs on different numbers of threads. The
    switch needs the thread-invariant digest in both records.
    """
    argv = sys.argv[1:] if argv is None else argv
    by_invariant = THREAD_INVARIANT_SWITCH in argv
    paths = [argument for argument in argv if argument != THREAD_INVARIANT_SWITCH]
    if len(paths) != 2 or any(path.startswith("--") for path in paths):
        print(f"usage: python -m sanafe.digest [{THREAD_INVARIANT_SWITCH}] A.json B.json",
              file=sys.stderr)
        return 2
    records = []
    for path in paths:
        with open(path) as handle:
            records.append(json.load(handle))
    result = compare(*records)
    invariant = result.get("thread_invariant_equal")
    if by_invariant and invariant is None:
        print(f"{THREAD_INVARIANT_SWITCH} needs a thread_invariant_digest in both records",
              file=sys.stderr)
        return 2
    if result["equal"] and result["connectivity_equal"] is not False:
        print("equal True")
    else:
        print(f"equal False first step {result['first_differing_step']} "
              f"connectivity {result['connectivity_equal']}")
    if invariant is True:
        print("thread invariant equal True")
    elif invariant is False:
        print(f"thread invariant equal False first step "
              f"{result['first_differing_thread_invariant_step']}")
    if result["connectivity_equal"] is False:
        return 1
    if by_invariant:
        return 0 if invariant else 1
    return 0 if result["equal"] and invariant is not False else 1


if __name__ == "__main__":
    sys.exit(main())

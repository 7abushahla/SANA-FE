"""The step-by-step digest of a run and the comparison of two records."""
import json

import numpy as np
import pytest

from sanafe import digest
from test_graded_messages import (BINARY_DIGEST, binary_network, digest_of, full_payload,
                                  make_chip)


def groups_and_edges(bump=None):
    """The groups and edges of a small network, with one weight raised by one at ``bump``."""
    driven = dict(threshold=2, initial_voltage=0, window_start=0, window_stop=1, currents=[2])
    output = dict(threshold=4, initial_voltage=0)
    weights = np.random.default_rng(0).integers(1, 6, (2, 2))
    if bump is not None:
        weights[bump] += 1
    groups = [
        ("input", "loihi_if_gated", [dict(driven), dict(driven)], [(0, 0)] * 2),
        ("layer_0", "loihi_lif", [dict(output), dict(output)], [(0, 1)] * 2),
    ]
    edges = [("input", i, "layer_0", j, weights[i, j]) for i in range(2) for j in range(2)]
    return groups, edges


def test_payload_equals_full_payload():
    out = binary_network((0, 2))
    assert digest.payload(out) == full_payload(out)
    assert digest_of(digest.payload(out)) == BINARY_DIGEST


def test_run_digest_repeats_between_constructions():
    first = digest.run_digest(make_chip(*groups_and_edges())[0], 6)
    second = digest.run_digest(make_chip(*groups_and_edges())[0], 6)
    assert first == second
    assert first["steps"] == 6 and len(first["step_digests"]) == 6


def test_run_digest_sees_one_weight():
    base = digest.run_digest(make_chip(*groups_and_edges())[0], 6)
    bumped = digest.run_digest(make_chip(*groups_and_edges((0, 0)))[0], 6)
    assert base["digest"] != bumped["digest"]
    assert digest.compare(base, bumped)["first_differing_step"] >= 1


def test_connectivity_digest_is_none_before_the_binding():
    class Chip:
        core_count = 2

    assert digest.connectivity_digest(Chip()) is None


def test_compare_and_cli(tmp_path, capsys):
    steps = [str(i) for i in range(6)]
    a = {"digest": "d", "step_digests": steps, "steps": 6}
    b = {"digest": "d", "step_digests": list(steps), "steps": 6}
    c = {"digest": "e", "step_digests": steps[:3] + ["x"] + steps[4:], "steps": 6}
    d = {**a, "connectivity_digest": "p"}
    e = {**b, "connectivity_digest": "q"}

    def cli(x, y):
        paths = []
        for name, record in (("x", x), ("y", y)):
            path = tmp_path / f"{name}.json"
            path.write_text(json.dumps(record))
            paths.append(str(path))
        return digest.main(paths)

    assert digest.compare(a, b) == {"equal": True, "first_differing_step": None,
                                    "connectivity_equal": None}
    assert cli(a, b) == 0
    assert capsys.readouterr().out == "equal True\n"
    assert digest.compare(a, c)["first_differing_step"] == 3
    assert cli(a, c) == 1
    assert capsys.readouterr().out == "equal False first step 3 connectivity None\n"
    assert digest.compare(d, e)["connectivity_equal"] is False
    assert cli(d, e) == 1


def test_compare_reads_the_connectivity_digest_of_an_identity_record(tmp_path):
    steps = ["a", "b", "c"]
    x = {"digest": "d", "step_digests": steps, "steps": 3, "connectivity_digest": "p"}
    y = {"digest": "d", "step_digests": list(steps), "steps": 3, "connectivity_digest": "q"}
    assert digest.compare(x, y)["connectivity_equal"] is False
    paths = []
    for name, record in (("x", x), ("y", y)):
        path = tmp_path / f"{name}.json"
        path.write_text(json.dumps(record))
        paths.append(str(path))
    assert digest.main(paths) == 1


# The run digests of the network of ``groups_and_edges`` over 6 steps, without and with the neuron
# traces, recorded at fork commit 110add8 before the thread-invariant digest was added. The run
# digest must stay the same function of a run, so that every earlier record still compares.
RUN_DIGEST = "fe0a55bc27b22b5eaf3accd06f6b546d4db4b908f0986f5d181c335133bda802"
RUN_DIGEST_NEURON_TRACE = "a248839d8c30a7e43e41c8e1ee863fbb94e30efa9835e26ba780edb1e34f38e3"


def test_the_run_digest_is_the_function_it_was():
    plain = digest.run_digest(make_chip(*groups_and_edges())[0], 6)
    traced = digest.run_digest(make_chip(*groups_and_edges())[0], 6, neuron_trace=True)
    assert plain["digest"] == RUN_DIGEST
    assert traced["digest"] == RUN_DIGEST_NEURON_TRACE


class ReplayChip:
    """A chip whose ``sim`` returns the given outputs in turn and records its keyword arguments."""

    def __init__(self, outputs):
        self.outputs = list(outputs)
        self.calls = []

    def sim(self, timesteps, **options):
        self.calls.append(dict(options, timesteps=timesteps))
        return self.outputs.pop(0)


def test_run_digest_passes_the_thread_count_and_records_it():
    out = binary_network((0, 2))
    chip = ReplayChip([out, out])
    record = digest.run_digest(chip, 2)
    assert [call["processing_threads"] for call in chip.calls] == [1, 1]
    assert record["processing_threads"] == 1
    chip = ReplayChip([out, out])
    record = digest.run_digest(chip, 2, processing_threads=3)
    assert [call["processing_threads"] for call in chip.calls] == [3, 3]
    assert record["processing_threads"] == 3
    # A count below one gives a team of one thread under libgomp and libomp, so a record of it
    # would misstate the run. It is refused before any step.
    for refused in (0, -2, 1.5, True):
        chip = ReplayChip([out])
        with pytest.raises(ValueError, match="processing_threads"):
            digest.run_digest(chip, 1, processing_threads=refused)
        assert chip.calls == []


def reordered(out):
    """A copy of ``out`` whose messages of each step are listed in reverse, with their ids."""
    return {**out, "message_trace": [[dict(m) for m in step[::-1]] for step in out["message_trace"]]}


def renumbered(out, seed=0):
    """A copy of ``out`` whose messages of each step are listed in another order and carry other
    ids, as another schedule of the processing threads could give them. Each step stays sorted by
    id, with the placeholders, whose id is -1, first."""
    rng = np.random.default_rng(seed)
    next_id = 1000
    steps = []
    for step in out["message_trace"]:
        placeholders = [dict(m) for m in step if m["placeholder"]]
        sent = [dict(m) for m in step if not m["placeholder"]]
        placeholders = [placeholders[i] for i in rng.permutation(len(placeholders))]
        sent = [sent[i] for i in rng.permutation(len(sent))]
        for message in sent:
            message["mid"] = next_id
            next_id += 1
        steps.append(placeholders + sent)
    return {**out, "message_trace": steps}


def changed(out):
    """A copy of ``out`` with one more hop on the first message sent in the first step."""
    steps = [[dict(m) for m in step] for step in out["message_trace"]]
    first = next(m for m in steps[0] if not m["placeholder"])
    first["hops"] += 1
    return {**out, "message_trace": steps}


def test_the_thread_invariant_payload_drops_the_ids_and_the_order_of_messages():
    out = binary_network((0, 2))
    assert max(len(step) for step in out["message_trace"]) >= 2
    invariant = digest.thread_invariant_payload(out)
    plain = digest.payload(out)
    # Everything but the message trace is the payload of the run digest.
    assert {k: v for k, v in invariant.items() if k != "message_trace"} == \
        {k: v for k, v in plain.items() if k != "message_trace"}
    assert all("mid" not in m for step in invariant["message_trace"] for m in step)
    assert [len(step) for step in invariant["message_trace"]] == \
        [len(step) for step in out["message_trace"]]
    for other in (reordered(out), renumbered(out)):
        assert digest_of(digest.payload(other)) != digest_of(plain)
        assert digest_of(digest.thread_invariant_payload(other)) == digest_of(invariant)
    assert digest_of(digest.thread_invariant_payload(changed(out))) != digest_of(invariant)
    # The neuron traces are kept as the run digest keeps them.
    out = binary_network((0, 2))
    out["neuron_trace"] = {"v": [[1.0]]}
    assert digest.thread_invariant_payload(out, neuron_trace=True)["neuron_trace"] == {"v": [[1.0]]}


def test_run_digest_gives_a_thread_invariant_digest_step_by_step():
    out = binary_network((0, 2))
    one = digest.run_digest(ReplayChip([out] * 3), 3)
    other = digest.run_digest(ReplayChip([out, renumbered(out), reordered(out)]), 3)
    moved = digest.run_digest(ReplayChip([out, changed(out), out]), 3)
    assert len(one["thread_invariant_step_digests"]) == 3
    assert one["digest"] != other["digest"]
    assert one["thread_invariant_digest"] == other["thread_invariant_digest"]
    assert one["thread_invariant_step_digests"] == other["thread_invariant_step_digests"]
    assert digest.compare(one, other) == {
        "equal": False, "first_differing_step": 1, "connectivity_equal": None,
        "thread_invariant_equal": True, "first_differing_thread_invariant_step": None}
    result = digest.compare(one, moved)
    assert result["thread_invariant_equal"] is False
    assert result["first_differing_thread_invariant_step"] == 1


def test_the_thread_invariant_digest_of_a_run_sees_one_weight():
    base = digest.run_digest(make_chip(*groups_and_edges())[0], 6)
    again = digest.run_digest(make_chip(*groups_and_edges())[0], 6)
    bumped = digest.run_digest(make_chip(*groups_and_edges((0, 0)))[0], 6)
    assert base["thread_invariant_digest"] == again["thread_invariant_digest"]
    assert base["thread_invariant_digest"] != base["digest"]
    assert base["thread_invariant_digest"] != bumped["thread_invariant_digest"]
    assert digest.compare(base, bumped)["first_differing_thread_invariant_step"] >= 1


def test_compare_and_cli_with_the_thread_invariant_digest(tmp_path, capsys):
    steps = ["a", "b", "c"]
    fixed = ["p", "q", "r"]
    one = {"digest": "d", "step_digests": steps, "steps": 3,
           "thread_invariant_digest": "i", "thread_invariant_step_digests": fixed}
    threaded = {"digest": "e", "step_digests": ["a", "x", "y"], "steps": 3,
                "thread_invariant_digest": "i", "thread_invariant_step_digests": list(fixed)}
    moved = {**threaded, "thread_invariant_digest": "j",
             "thread_invariant_step_digests": ["p", "q", "z"]}
    earlier = {"digest": "d", "step_digests": list(steps), "steps": 3}
    unlinked = {**one, "connectivity_digest": "u"}
    relinked = {**threaded, "connectivity_digest": "v"}

    def cli(*arguments):
        paths = []
        for index, item in enumerate(arguments):
            if isinstance(item, str):
                paths.append(item)
                continue
            path = tmp_path / f"r{index}.json"
            path.write_text(json.dumps(item))
            paths.append(str(path))
        return digest.main(paths)

    # A record without the thread-invariant digest is compared as before.
    assert digest.compare(one, earlier) == {"equal": True, "first_differing_step": None,
                                            "connectivity_equal": None}
    assert cli(one, earlier) == 0
    assert capsys.readouterr().out == "equal True\n"
    assert cli(one, dict(one)) == 0
    assert capsys.readouterr().out == "equal True\nthread invariant equal True\n"
    # By default the run digest decides.
    assert cli(one, threaded) == 1
    assert capsys.readouterr().out == ("equal False first step 1 connectivity None\n"
                                       "thread invariant equal True\n")
    # With --thread-invariant the thread-invariant digest decides, with the connectivity.
    assert cli("--thread-invariant", one, threaded) == 0
    assert capsys.readouterr().out == ("equal False first step 1 connectivity None\n"
                                       "thread invariant equal True\n")
    assert cli("--thread-invariant", one, moved) == 1
    assert capsys.readouterr().out == ("equal False first step 1 connectivity None\n"
                                       "thread invariant equal False first step 2\n")
    assert cli(threaded, "--thread-invariant", one) == 0
    capsys.readouterr()
    assert cli("--thread-invariant", unlinked, relinked) == 1
    capsys.readouterr()
    # The switch needs the thread-invariant digest in both records.
    assert cli("--thread-invariant", one, earlier) == 2
    captured = capsys.readouterr()
    assert captured.out == "" and "thread_invariant_digest" in captured.err
    assert cli("--threads", one, threaded) == 2
    assert cli(one) == 2

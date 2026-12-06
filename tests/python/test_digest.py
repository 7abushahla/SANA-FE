"""The step-by-step digest of a run and the comparison of two records."""
import json

import numpy as np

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

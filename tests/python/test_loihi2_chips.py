"""Architectures of several Loihi 2 chips in a row, the barrier of a step over several chips, the
refusal of the cycle-accurate model over several chips, the boundary links between chips, and
the fill of chips in layer order.

Tile 28 is router (7, 0) of chip 0 and tile 32 is router (8, 0) of chip 1, so a message between
them makes one hop over boundary 0.
"""
import math
from pathlib import Path
import subprocess
import sys

import pytest

import sanafecpp
from sanafe.lava_sdnn import sdnn_candidate_yaml
from sanafe.loihi2 import architecture_fingerprint, load_loihi2_candidate
from sanafe.loihi2_chips import (CROSSING_FACTOR_BAND, CROSSING_FACTOR_SOURCES,
                                 barrier_seconds, boundary_crossings, candidate_text,
                                 chip_layout, chip_order, chips_needed, crossing_seconds,
                                 fill_chips, load_loihi2_multichip, multichip_fingerprint,
                                 multichip_yaml)
from test_graded_messages import DST, digest_of, full_payload, make_chip, run

DRIVEN = dict(threshold=2, initial_voltage=0, window_start=0, window_stop=1, currents=[2])

# Two driven sources on cores 0 and 1 of tile 28 (chip 0), each reaching one ``DST`` neuron on
# the same core of tile 32 (chip 1), so that both messages reach boundary 0 at one instant.
TWO_TOGETHER_GROUPS = [("input", "loihi_if_gated", [DRIVEN, DRIVEN], [(28, 0), (28, 1)]),
                       ("layer_0", "loihi_if_gated", [dict(DST), dict(DST)], [(32, 0), (32, 1)])]
TWO_TOGETHER_EDGES = [("input", 0, "layer_0", 0, 1), ("input", 1, "layer_0", 1, 1)]


def sync(arch):
    """The sync table of an architecture, number of mapped tiles to barrier in seconds."""
    return arch.configuration()["sync_table"]


def c(factor):
    """The crossing latency of ``factor`` in seconds."""
    return crossing_seconds(factor)


def real(out):
    """The messages of the first step that are not placeholders."""
    return [m for m in out["message_trace"][0] if not m["placeholder"]]


def msg(out, src_tile, dst_tile):
    """The one message of ``real(out)`` from tile ``src_tile`` to tile ``dst_tile``."""
    found = [m for m in real(out) if (m["src_tile_id"], m["dest_tile_id"]) == (src_tile, dst_tile)]
    assert len(found) == 1
    return found[0]


def pairs(link, flat):
    """The messages of ``real(link)`` and ``real(flat)`` matched by their source and destination
    cores."""
    def key(m):
        return (m["src_tile_id"], m["src_core_offset"], m["dest_tile_id"], m["dest_core_offset"])
    by_key = {key(m): m for m in real(flat)}
    assert len(by_key) == len(real(flat)) == len(real(link))
    return [(m, by_key[key(m)]) for m in real(link)]


def fixture_b(factor, arch=None):
    """Three driven gated neurons on core 0 of tile 28 (chip 0), each reaching one ``DST`` neuron
    on each of (29, 0) on chip 0 and (32, 0) and (33, 1) on chip 1, run for two steps on ``arch``,
    by default two chips with the crossing latency of ``factor``."""
    arch = load_loihi2_multichip(2, factor) if arch is None else arch
    groups = [("input", "loihi_if_gated", [DRIVEN] * 3, [(28, 0)] * 3),
              ("layer_0", "loihi_if_gated", [dict(DST)] * 3, [(29, 0), (32, 0), (33, 1)])]
    edges = [("input", i, "layer_0", j, 1) for i in range(3) for j in range(3)]
    return run(make_chip(groups, edges, arch=arch)[0], 2)


def test_one_chip_is_the_candidate():
    assert multichip_yaml(1) == candidate_text()
    assert architecture_fingerprint(load_loihi2_multichip(1)) == \
        architecture_fingerprint(load_loihi2_candidate())


def test_two_chips_are_the_candidate_twice_with_a_chip_width():
    one, two = load_loihi2_candidate().configuration(), load_loihi2_multichip(2).configuration()
    assert (two["width"], two["height"], two["chip_width"], len(two["tiles"])) == (16, 4, 8, 64)
    assert [(t["x"], t["y"]) for t in two["tiles"][32:36]] == [(8, 0), (8, 1), (8, 2), (8, 3)]

    def unit(u):  # the address of a unit is (tile id, offset, core id), pymodule.cpp
        return {k: v for k, v in u.items() if k != "address"}

    def core(c):
        return {k: v for k, v in c.items() if k not in ("name", "address", "pipeline")} | \
            {"pipeline": [unit(u) for u in c["pipeline"]]}

    def strip(t):
        return {k: v for k, v in t.items() if k not in ("name", "id", "x", "y", "cores")} | \
            {"cores": [core(c) for c in t["cores"]]}

    assert all(strip(t) == strip(one["tiles"][t["id"] % 32]) for t in two["tiles"])
    assert {k: v for k, v in two.items()
            if k not in ("name", "width", "chip_width", "core_count", "tiles", "booksim")} == \
        {k: v for k, v in one.items() if k not in ("name", "width", "core_count", "tiles", "booksim")}


def test_the_flat_mesh_has_no_chip_width_and_the_fingerprints_differ_and_repeat():
    flat = load_loihi2_multichip(2, chips=False).configuration()
    assert "chip_width" not in flat and flat["width"] == 16
    fps = {multichip_fingerprint(2), multichip_fingerprint(2, chips=False),
           architecture_fingerprint(load_loihi2_candidate())}
    assert len(fps) == 3 and architecture_fingerprint(load_loihi2_multichip(2)) == \
        multichip_fingerprint(2)


def test_the_fingerprints_of_three_factors_differ_and_repeat():
    factors = (None, 7.5, 30)
    fps = [multichip_fingerprint(2, f) for f in factors]
    assert len(set(fps)) == 3
    assert fps == [multichip_fingerprint(2, f) for f in factors]
    assert fps == [architecture_fingerprint(load_loihi2_multichip(2, f)) for f in factors]


def test_the_generated_names_and_tile_ranges():
    text, flat = multichip_yaml(3), multichip_yaml(3, chips=False)
    assert "  name: loihi2_candidate_chips3\n" in text and "loihi_tile[0..95]" in text
    assert "    height: 4\n    chip_width: 8\n" in text and "    width: 24\n" in text
    assert "  name: loihi2_candidate_flat3\n" in flat and "chip_width" not in flat


def test_the_text_of_several_chips_states_that_its_comments_describe_one_chip():
    note = ("# This architecture is 2 copies of one chip in a row. The counts in the comments "
            "below describe one chip.\n")
    assert multichip_yaml(2).startswith(note) and multichip_yaml(2, chips=False).startswith(note)
    assert multichip_yaml(2)[len(note):].startswith(candidate_text().splitlines()[0])
    assert "copies of one chip" not in multichip_yaml(1) and multichip_yaml(1) == candidate_text()


def test_a_factor_names_the_architecture_and_follows_the_chip_width():
    text = multichip_yaml(2, 7.5)
    assert "  name: loihi2_candidate_chips2_x7.5\n" in text
    assert "  name: loihi2_candidate_chips2_x30\n" in multichip_yaml(2, 30.0)
    assert f"    chip_width: 8\n    latency_chip_crossing: {crossing_seconds(7.5)!r}\n" in text
    assert text.count("latency_chip_crossing") == 1 and "latency_chip_crossing" not in \
        multichip_yaml(2)


def test_chip_width_must_divide_the_width(tmp_path):
    path = tmp_path / "bad.yaml"
    path.write_text(multichip_yaml(2).replace("chip_width: 8", "chip_width: 3"))
    with pytest.raises(ValueError, match="chip_width"):
        sanafecpp.load_arch(str(path))
    path.write_text(multichip_yaml(2).replace("chip_width: 8", "chip_width: 0"))
    with pytest.raises(ValueError, match="positive divisor of width"):
        sanafecpp.load_arch(str(path))


@pytest.mark.parametrize("n_chips", [0, -1, 2.0, True, "2"])
def test_the_number_of_chips_is_an_integer_of_at_least_one(n_chips):
    with pytest.raises(ValueError, match="n_chips"):
        multichip_yaml(n_chips)


def test_a_text_without_one_of_the_four_lines_is_refused():
    text = candidate_text()
    with pytest.raises(ValueError, match="tile range"):
        multichip_yaml(2, text=text.replace("loihi_tile[0..31]", "loihi_tile[0..30]"))
    with pytest.raises(ValueError, match="architecture name"):
        multichip_yaml(2, text=text.replace("  name: loihi2_candidate\n", ""))
    with pytest.raises(ValueError, match="width"):
        multichip_yaml(2, text=text.replace("    width: 8\n", "    width: 8\n    width: 8\n"))
    with pytest.raises(ValueError, match="height"):
        multichip_yaml(2, text=text.replace("    height: 4\n", ""))


def test_a_text_that_already_has_a_chip_width_is_refused():
    for n in (1, 2):
        with pytest.raises(ValueError, match="chip_width"):
            multichip_yaml(n, text=multichip_yaml(2))


def test_a_text_that_already_has_the_comment_of_several_chips_is_refused():
    # The flat mesh holds no chip width, so without the refusal it would be widened twice.
    flat = multichip_yaml(2, chips=False)
    for n in (1, 2):
        with pytest.raises(ValueError, match="several chips"):
            multichip_yaml(n, text=flat)
        with pytest.raises(ValueError, match="several chips"):
            multichip_yaml(n, chips=False, text=flat)


def test_the_layout_of_three_chips():
    assert chip_layout(load_loihi2_multichip(3)) == dict(
        width=24, height=4, chip_width=8, chips=3, tiles_per_chip=32, cores_per_tile=4,
        latency_chip_crossing=0.0)
    assert chip_layout(load_loihi2_multichip(3, chips=False)) == dict(
        width=24, height=4, chip_width=None, chips=1, tiles_per_chip=96, cores_per_tile=4,
        latency_chip_crossing=0.0)


def test_core_ids_ascend_with_chip_tile_and_offset():
    """A neuron's destination cores are ordered by core id, so the order of its messages over
    several chips rests on core ids that ascend with (chip, tile, offset)."""
    for n in (2, 3):
        arch = load_loihi2_multichip(n)
        conf, layout = arch.configuration(), chip_layout(arch)
        listed = [(t["id"], t["x"] // conf["chip_width"], c["address"])
                  for t in conf["tiles"] for c in t["cores"]]
        # Core ids count the cores in creation order, which is the order listed here.
        assert [address[2] for _, _, address in listed] == list(range(conf["core_count"]))
        assert all(address[0] == tile for tile, _, address in listed)
        keys = [(chip, tile, address[1]) for tile, chip, address in listed]
        assert keys == sorted(keys) and len(set(keys)) == len(keys)
        per_chip = layout["tiles_per_chip"] * layout["cores_per_tile"]
        assert [address[2] for _, chip, address in listed if chip == n - 1] == \
            list(range(per_chip * (n - 1), per_chip * n))


def boundary_fanout():
    """Three driven gated neurons on core 0 of tile 28 (chip 0), each reaching eight ``DST``
    neurons on core 1 of tiles 33, 7, 40, 29, 63, 2, 32 and 31, listed in that order, on both
    sides of the boundary of two chips."""
    tiles = [33, 7, 40, 29, 63, 2, 32, 31]
    groups = [("input", "loihi_if_gated", [dict(DRIVEN)] * 3, [(28, 0)] * 3),
              ("layer_0", "loihi_if_gated", [dict(DST)] * len(tiles), [(t, 1) for t in tiles])]
    edges = [("input", i, "layer_0", j, 1 + (i + 2 * j) % 7) for i in range(3)
             for j in range(len(tiles))]
    chip, _ = make_chip(groups, edges, arch=load_loihi2_multichip(2))
    return run(chip, 3)


def test_five_constructions_across_the_chip_boundary_give_the_same_run():
    runs = [boundary_fanout() for _ in range(5)]
    assert len({digest_of(full_payload(r)) for r in runs}) == 1
    assert len({r["sim_time"] for r in runs}) == 1
    sent = [m for m in runs[0]["message_trace"][0] if not m["placeholder"]]
    assert any(m["dest_x"] >= 8 for m in sent) and all(m["src_x"] == 7 for m in sent)
    for src in range(3):
        mine = [m for m in sent if m["src_neuron_offset"] == src]
        keys = [(m["dest_x"] // 8, m["dest_tile_id"], m["dest_core_offset"]) for m in mine]
        assert len(mine) == 8 and keys == sorted(keys)
        assert [m["dest_core_id"] for m in mine] == sorted(m["dest_core_id"] for m in mine)


def test_the_barrier_over_two_chips_is_the_largest_entry():
    def one_step(arch):
        chip, _ = make_chip([("layer_0", "loihi_if_gated", [dict(DST), dict(DST)],
                              [(0, 0), (32, 0)])], [], arch=arch)
        return run(chip, 1)
    two, flat = load_loihi2_multichip(2), load_loihi2_multichip(2, chips=False)
    a, b = one_step(two), one_step(flat)
    table = sync(two)
    assert a["message_trace"] == b["message_trace"] and a["energy"] == b["energy"]
    assert a["sim_time"] - b["sim_time"] == pytest.approx(table[max(table)] - table[2], rel=1e-12)
    assert barrier_seconds(two, 2, 2) == table[max(table)] and barrier_seconds(flat, 2, 1) == table[2]


def test_the_barrier_inside_one_chip_follows_the_table():
    two, table = load_loihi2_multichip(2), sync(load_loihi2_candidate())
    assert barrier_seconds(two, 0, 0) == table[min(table)]
    assert barrier_seconds(two, 3, 1) == table[2] and barrier_seconds(two, 40, 1) == table[29]
    assert barrier_seconds(load_loihi2_multichip(2, chips=False), 40, 2) == table[29]


def test_a_network_inside_the_first_chip_runs_as_on_the_candidate():
    groups = [("input", "loihi_if_gated",
               [dict(threshold=2, initial_voltage=0, window_start=0, window_stop=1,
                     currents=[2])] * 2, [(28, 0), (28, 1)]),
              ("layer_0", "loihi_if_gated", [dict(DST)] * 3, [(29, 0), (31, 2), (4, 1)])]
    edges = [("input", i, "layer_0", j, 1 + i + j) for i in range(2) for j in range(3)]
    runs = [run(make_chip(groups, edges, arch=arch)[0], 3)
            for arch in (load_loihi2_candidate(), load_loihi2_multichip(2))]
    assert digest_of(full_payload(runs[0])) == digest_of(full_payload(runs[1]))


def test_the_cycle_model_is_refused_over_several_chips():
    chip, _ = make_chip([("layer_0", "loihi_if_gated", [dict(DST)], [(0, 0)])], [],
                        arch=load_loihi2_multichip(2))
    with pytest.raises(ValueError, match="several chips"):
        chip.sim(1, timing_model="cycle")
    # The refusal leaves the chip as it was, so the detailed model still runs it.
    assert run(chip, 1)["potential_trace"] == [[0]]


def test_the_cycle_model_is_not_refused_on_the_flat_mesh():
    # An assertion in BookSim terminates the process, so the run is isolated.
    script = (
        "from sanafe.loihi2_chips import load_loihi2_multichip\n"
        "from test_graded_messages import DST, make_chip\n"
        "chip, _ = make_chip([('layer_0', 'loihi_if_gated', [dict(DST)], [(0, 0)])], [],\n"
        "                    arch=load_loihi2_multichip(2, chips=False))\n"
        "assert chip.sim(1, timing_model='cycle')['timesteps_executed'] == 1\n"
    )
    done = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True,
                          timeout=60, cwd=str(Path(__file__).parent))
    assert done.returncode == 0, done.stderr[-2000:]


def test_boundary_crossings_follow_the_route():
    assert boundary_crossings(7, 8, 8) == [(0, "east")] and boundary_crossings(9, 15, 8) == []
    assert boundary_crossings(3, 20, 8) == [(0, "east"), (1, "east")]
    assert boundary_crossings(20, 3, 8) == [(1, "west"), (0, "west")]


@pytest.mark.parametrize("chip_width", [0, -8])
def test_boundary_crossings_refuse_a_chip_width_below_one(chip_width):
    with pytest.raises(ValueError, match="chip_width"):
        boundary_crossings(7, 8, chip_width)


def test_the_band_names_a_source_for_each_end():
    assert sorted(CROSSING_FACTOR_SOURCES) == sorted(CROSSING_FACTOR_BAND)
    assert CROSSING_FACTOR_BAND[0] < CROSSING_FACTOR_BAND[1]


def test_the_crossing_latency_is_the_factor_times_the_receive_cost():
    receive = load_loihi2_candidate().configuration()["tiles"][0]["cores"][0]["axon_in"][0][2]
    assert crossing_seconds(7.5) == pytest.approx(7.5 * receive, rel=1e-15)
    assert load_loihi2_multichip(2, 7.5).configuration()["latency_chip_crossing"] == \
        pytest.approx(crossing_seconds(7.5), rel=1e-15)
    assert "latency_chip_crossing" not in load_loihi2_multichip(2).configuration()


def test_a_factor_of_one_delays_an_uncontended_crossing_by_one_receive_cost():
    outs = {f: run(make_chip([("input", "loihi_if_gated", [DRIVEN], [(28, 0)]),
                              ("layer_0", "loihi_if_gated", [dict(DST)], [(32, 0)])],
                             [("input", 0, "layer_0", 0, 1)],
                             arch=load_loihi2_multichip(2, f))[0], 2)
            for f in (None, 1.0, 7.5, 30.0)}
    for f in (1.0, 7.5, 30.0):
        d = msg(outs[f], 28, 32)["received_timestamp"] - \
            msg(outs[None], 28, 32)["received_timestamp"]
        assert d == pytest.approx(c(f), rel=1e-9) and outs[f]["energy"] == outs[None]["energy"]


def test_two_messages_reaching_a_free_link_together_leave_one_crossing_apart():
    flat, link = (run(make_chip(TWO_TOGETHER_GROUPS, TWO_TOGETHER_EDGES,
                                arch=load_loihi2_multichip(2, f))[0], 1) for f in (None, 30.0))
    sends = [m["send_timestamp"] for m in real(flat)]
    assert len(sends) == 2 and sends[0] == sends[1]
    delays = sorted(a["received_timestamp"] - b["received_timestamp"] for a, b in pairs(link, flat))
    assert delays == pytest.approx([c(30.0), 2 * c(30.0)], rel=1e-9)


def test_a_route_over_two_boundaries_pays_two_crossings_and_the_opposite_link_is_free():
    groups = [("input", "loihi_if_gated", [DRIVEN, DRIVEN], [(28, 0), (36, 0)]),
              ("layer_0", "loihi_if_gated", [dict(DST), dict(DST)], [(64, 0), (28, 1)])]
    # East over boundaries 0 and 1, west over boundary 0
    edges = [("input", 0, "layer_0", 0, 1), ("input", 1, "layer_0", 1, 1)]
    flat, link = (run(make_chip(groups, edges, arch=load_loihi2_multichip(3, f))[0], 1)
                  for f in (None, 30.0))
    # Both messages hold their links over the same interval only if they are sent together.
    sends = [m["send_timestamp"] for m in real(link)]
    assert len(sends) == 2 and sends[0] == sends[1]
    east = msg(link, 28, 64)["received_timestamp"] - msg(flat, 28, 64)["received_timestamp"]
    west = msg(link, 36, 28)["received_timestamp"] - msg(flat, 36, 28)["received_timestamp"]
    assert east == pytest.approx(2 * c(30.0), rel=1e-9) and west == pytest.approx(c(30.0), rel=1e-9)


def test_a_contended_westward_link_serves_messages_in_handling_order():
    """Sources on chip 1 (tile 36) and chip 2 (tile 64) of three chips send with equal send times
    to two cores of tile 28 on chip 0. The scheduler's queue orders messages by send time alone,
    so it takes these two in an unspecified order. If the message from chip 2 is handled first, it
    holds boundary 1 west and then boundary 0 west. The message from chip 1 then waits behind it
    at boundary 0 west and leaves that link one crossing after it, although the link is idle
    during the first crossing. The delays are 2 and 3 crossings. If the message from chip 1 is
    handled first, neither waits and the delays are 2 crossings and 1. A link serves messages in
    handling order and does not use idle gaps."""
    groups = [("input", "loihi_if_gated", [DRIVEN, DRIVEN], [(36, 0), (64, 0)]),
              ("layer_0", "loihi_if_gated", [dict(DST), dict(DST)], [(28, 0), (28, 1)])]
    edges = [("input", 0, "layer_0", 0, 1), ("input", 1, "layer_0", 1, 1)]
    flat, link = (run(make_chip(groups, edges, arch=load_loihi2_multichip(3, f))[0], 1)
                  for f in (None, 30.0))
    for out in (flat, link):
        sends = [m["send_timestamp"] for m in real(out)]
        assert len(sends) == 2 and sends[0] == sends[1]
    from_2 = msg(link, 64, 28)["received_timestamp"] - msg(flat, 64, 28)["received_timestamp"]
    from_1 = msg(link, 36, 28)["received_timestamp"] - msg(flat, 36, 28)["received_timestamp"]
    chip_2_first = pytest.approx((2 * c(30.0), 3 * c(30.0)), rel=1e-9)
    chip_1_first = pytest.approx((2 * c(30.0), c(30.0)), rel=1e-9)
    assert (from_2, from_1) == chip_2_first or (from_2, from_1) == chip_1_first


def test_a_network_inside_one_chip_runs_as_on_the_flat_mesh_at_a_factor_of_30():
    groups = [("input", "loihi_if_gated", [DRIVEN] * 2, [(32, 0), (32, 1)]),
              ("layer_0", "loihi_if_gated", [dict(DST)] * 3, [(33, 0), (36, 2), (60, 1)])]
    edges = [("input", i, "layer_0", j, 1 + i + j) for i in range(2) for j in range(3)]
    a, b = (run(make_chip(groups, edges, arch=arch)[0], 3)
            for arch in (load_loihi2_multichip(2, 30.0), load_loihi2_multichip(2, chips=False)))
    assert digest_of(full_payload(a)) == digest_of(full_payload(b))


def test_messages_over_the_boundary_equal_the_hand_count():
    # Fixture B, three sources times two destination cores on chip 1
    out = fixture_b(30.0)
    crossings = [x for m in real(out) for x in boundary_crossings(m["src_x"], m["dest_x"], 8)]
    assert crossings.count((0, "east")) == 6 and len(crossings) == 6


def test_the_time_rises_with_the_factor_and_the_energy_does_not():
    runs = [fixture_b(f) for f in (None, 1.0, 7.5, 30.0)]
    times = [r["sim_time"] for r in runs]
    assert times == sorted(times) and len(set(times)) == 4
    assert all(r["energy"] == runs[0]["energy"] for r in runs)


def test_no_crossing_latency_reproduces_the_flat_mesh_but_its_barrier():
    a, b = fixture_b(None), fixture_b(None, arch=load_loihi2_multichip(2, chips=False))
    table = sync(load_loihi2_multichip(2))
    assert a["message_trace"] == b["message_trace"] and a["energy"] == b["energy"]
    assert a["sim_time"] - b["sim_time"] == pytest.approx(2 * (table[max(table)] - table[4]),
                                                          rel=1e-12)


def test_the_simple_model_adds_the_busiest_link():
    chip, arch = make_chip(TWO_TOGETHER_GROUPS, TWO_TOGETHER_EDGES,
                           arch=load_loihi2_multichip(2, 30.0))
    out = chip.sim(1, timing_model="simple", message_trace=True)
    table = sync(arch)
    assert out["sim_time"] == pytest.approx(2 * c(30.0) + table[max(table)], rel=1e-12)


def test_the_simple_model_holds_each_link_and_direction_apart():
    """One message east and one west over boundary 0 of two chips. Each link carries one message,
    so the busiest link holds one crossing, not two. Without a crossing latency the simple model's
    network delay of a message is its minimum hop delay."""
    groups = [("input", "loihi_if_gated", [DRIVEN, DRIVEN], [(28, 0), (32, 1)]),
              ("layer_0", "loihi_if_gated", [dict(DST), dict(DST)], [(32, 0), (28, 1)])]
    edges = [("input", 0, "layer_0", 0, 1), ("input", 1, "layer_0", 1, 1)]
    outs = {}
    for f in (None, 30.0):
        chip, arch = make_chip(groups, edges, arch=load_loihi2_multichip(2, f))
        outs[f] = chip.sim(1, timing_model="simple", message_trace=True)
    assert sorted((m["src_x"] // 8, m["dest_x"] // 8) for m in real(outs[30.0])) == [(0, 1), (1, 0)]
    table = sync(arch)
    assert outs[30.0]["sim_time"] == pytest.approx(c(30.0) + table[max(table)], rel=1e-12)
    for a, b in pairs(outs[30.0], outs[None]):
        assert a["network_delay"] == pytest.approx(b["network_delay"] + c(30.0), rel=1e-12)


def test_bad_crossing_latencies_are_refused(tmp_path):
    for text, match in ((multichip_yaml(2, 7.5).replace("    chip_width: 8\n", ""),
                         "needs chip_width"),
                        (multichip_yaml(2, 7.5).replace(repr(crossing_seconds(7.5)), "-1.0e-9"),
                         "zero or more")):
        (tmp_path / "a.yaml").write_text(text)
        with pytest.raises(ValueError, match=match):
            sanafecpp.load_arch(str(tmp_path / "a.yaml"))
    with pytest.raises(ValueError, match="boundary"):
        multichip_yaml(1, 7.5)
    with pytest.raises(ValueError, match="boundary"):
        multichip_yaml(2, 7.5, chips=False)
    for bad in (0.0, math.inf, math.nan):
        with pytest.raises(ValueError):
            multichip_yaml(2, bad)


def test_a_sigma_delta_text_widens_the_same_way():
    arch = load_loihi2_multichip(2, text=sdnn_candidate_yaml())
    names = {u["name"] for t in arch.configuration()["tiles"] for c in t["cores"]
             for u in c["pipeline"]}
    assert "loihi_sigma_delta" in names and len(arch.tiles) == 64


def test_chips_needed():
    assert (chips_needed(298, 120), chips_needed(374, 120), chips_needed(374, 127),
            chips_needed(120, 120)) == (3, 4, 3, 1)


def test_chip_order_skips_the_reserved_core_of_every_chip():
    two = chip_order(2, 127)
    assert [len(c) for c in two] == [127, 127] and (31, 3) not in two[0] and (63, 3) not in two[1]
    assert chip_order(2, 120)[1][0] == (32, 0) and chip_order(2, 120)[1][-1] == (61, 3)
    with pytest.raises(ValueError):
        chip_order(1, 128)


def test_the_spread_order_takes_one_core_of_every_tile_first():
    one = chip_order(1, 127, mode="spread")[0]
    assert one[:3] == [(0, 0), (1, 0), (2, 0)] and one[32] == (0, 1) and one[-1] == (30, 3)
    assert chip_order(2, 33, mode="spread")[1][-1] == (32, 1)
    with pytest.raises(ValueError, match="packed"):
        chip_order(1, 4, mode="diagonal")


def test_fill_places_groups_in_layer_order_and_a_layer_straddles():
    assert fill_chips([3, 2, 1, 1, 1], 4, 2) == [[(0, 0), (0, 1), (0, 2)], [(0, 3), (32, 0)],
                                                  [(32, 1)], [(32, 2)], [(32, 3)]]
    assert fill_chips([2, 2], 4, 1) == [[(0, 0), (0, 1)], [(0, 2), (0, 3)]]  # exactly one chip
    with pytest.raises(ValueError, match="needs 8 cores, 1 chips of 4 cores hold 4"):
        fill_chips([3, 2, 1, 1, 1], 4, 1)

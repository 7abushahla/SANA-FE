"""Architectures of several Loihi 2 chips in a row, the barrier of a step over several chips, the
refusal of the cycle-accurate model over several chips, and the fill of chips in layer order.

Tile 28 is router (7, 0) of chip 0 and tile 32 is router (8, 0) of chip 1, so a message between
them makes one hop over boundary 0.
"""
from pathlib import Path
import subprocess
import sys

import pytest

import sanafecpp
from sanafe.lava_sdnn import sdnn_candidate_yaml
from sanafe.loihi2 import architecture_fingerprint, load_loihi2_candidate
from sanafe.loihi2_chips import (barrier_seconds, boundary_crossings, candidate_text,
                                 chip_layout, chip_order, chips_needed, fill_chips,
                                 load_loihi2_multichip, multichip_fingerprint, multichip_yaml)
from test_graded_messages import DST, digest_of, full_payload, make_chip, run

DRIVEN = dict(threshold=2, initial_voltage=0, window_start=0, window_stop=1, currents=[2])


def sync(arch):
    """The sync table of an architecture, number of mapped tiles to barrier in seconds."""
    return arch.configuration()["sync_table"]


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


def test_the_generated_names_and_tile_ranges():
    text, flat = multichip_yaml(3), multichip_yaml(3, chips=False)
    assert "  name: loihi2_candidate_chips3\n" in text and "loihi_tile[0..95]" in text
    assert "    height: 4\n    chip_width: 8\n" in text and "    width: 24\n" in text
    assert "  name: loihi2_candidate_flat3\n" in flat and "chip_width" not in flat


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


def test_two_constructions_across_the_chip_boundary_give_the_same_run():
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

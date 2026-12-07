"""The bulk load of a chip, which loads connections from integer arrays straight into the mapped
chip and keeps no connection in the network description.

``load_neurons`` maps the neurons of a network that holds no connection. ``connect_bulk`` appends
the rows of one pair of groups to their source neurons. ``finish_load`` assigns the synapse
addresses and builds the axons in the walk of ``chip.load``. Every pinned run of the existing
load is reproduced through the bulk load, and the connectivity of every core equals that of the
existing load whatever the order of the calls.
"""
import gc
import weakref
from collections import Counter

import numpy as np
import pytest

import sanafe
import sanafe.bulk
from sanafe.digest import connectivity_digest, run_digest
from sanafe.loihi2 import load_loihi2_candidate

import test_graded_messages as graded
import test_scheduler_inflight as inflight
from test_graded_messages import (BINARY_ACROSS_TILES_DIGEST, BINARY_DIGEST, DST, digest_of,
                                  full_payload, make_chip, run)
from test_scheduler_inflight import SPREAD_DETAILED_DIGEST, candidate_with, spread_network


def build_network(groups, arch, edges=()):
    """The network of ``make_chip`` for ``groups`` mapped onto ``arch``, with the connections of
    ``edges`` made through ``connect_to_neuron`` in list order. Returns the network and its
    groups by name."""
    network = sanafe.Network()
    made = {}
    for name, unit, attrs_per_neuron, places in groups:
        assert len(attrs_per_neuron) == len(places), name
        logged = name != "input"
        group = network.create_neuron_group(name, len(attrs_per_neuron),
                                            log_spikes=logged, log_potential=logged)
        for neuron, attrs, (tile, core) in zip(group, attrs_per_neuron, places):
            neuron.set_attributes(soma_hw_name=unit, model_attributes=attrs)
            neuron.map_to_core(arch.tiles[tile].cores[core])
        made[name] = group
    for src_group, src_index, dst_group, dst_index, weight in edges:
        made[src_group][src_index].connect_to_neuron(made[dst_group][dst_index],
                                                     {"weight": int(weight)})
    return network, made


def runs_of(edges):
    """``edges`` split into maximal runs of consecutive rows with equal source and destination
    groups, each as ``(src_group, dst_group, src, dst, weight)`` with contiguous ``int64``
    arrays."""
    runs = []
    for src_group, src_index, dst_group, dst_index, weight in edges:
        if not runs or runs[-1][:2] != (src_group, dst_group):
            runs.append((src_group, dst_group, [], [], []))
        runs[-1][2].append(int(src_index))
        runs[-1][3].append(int(dst_index))
        runs[-1][4].append(int(weight))
    return [(s, d, np.array(a, dtype=np.int64), np.array(b, dtype=np.int64),
             np.array(w, dtype=np.int64)) for s, d, a, b, w in runs]


def calls_of(made, runs):
    """The items of ``sanafe.bulk.load`` for ``runs`` on the groups ``made``."""
    return [(made[s], made[d], src, dst, weight) for s, d, src, dst, weight in runs]


def chip_from_runs(groups, runs, *, arch=None):
    """``(chip, arch)`` with the groups of ``make_chip`` and the rows of ``runs`` loaded in bulk,
    one ``connect_bulk`` call per run in list order."""
    arch = load_loihi2_candidate() if arch is None else arch
    network, made = build_network(groups, arch)
    chip = sanafe.SpikingChip(arch)
    rows = sanafe.bulk.load(chip, network, calls_of(made, runs))
    assert rows == sum(len(item[2]) for item in runs)
    return chip, arch


def make_chip_bulk(groups, edges, *, arch=None):
    """``make_chip`` through the bulk load, one call per maximal run of ``edges`` in list
    order."""
    return chip_from_runs(groups, runs_of(edges), arch=arch)


def make_chip_bulk_reversed(groups, edges, *, arch=None):
    """``make_chip_bulk`` with the runs issued in reverse order. No source neuron may appear in
    two runs, so that the order of each neuron's connections is that of ``edges``."""
    runs = runs_of(edges)
    seen = set()
    for src_group, _, src, _, _ in runs:
        neurons = {(src_group, int(index)) for index in src}
        assert not neurons & seen, "a source neuron appears in two runs"
        seen |= neurons
    return chip_from_runs(groups, runs[::-1], arch=arch)


class _Captured(Exception):
    """Carries the groups and edges that a network function passes to ``make_chip``."""


def binary_parts(third=(0, 2)):
    """The groups and edges that ``binary_network(third)`` of ``test_graded_messages`` passes
    to ``make_chip``, taken without loading or running anything."""
    def capture(groups, edges, *, arch=None):
        raise _Captured(groups, edges)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(graded, "make_chip", capture)
        with pytest.raises(_Captured) as captured:
            graded.binary_network(third)
    return captured.value.args


def payload_digest(chip, steps=6):
    """The digest of the whole output of a run of ``steps`` updates."""
    return digest_of(full_payload(run(chip, steps)))


# Every test of the two modules that asserts a pinned digest. Each one builds its chips through
# the ``make_chip`` of its own module.
PINNED = [
    (graded, "test_a_binary_network_is_unchanged_bit_for_bit"),
    (graded, "test_a_binary_network_across_tiles_is_unchanged_bit_for_bit"),
    (graded, "test_strict_inside_24_bits_changes_nothing"),
    (inflight, "test_a_network_spread_over_all_tiles_is_unchanged_bit_for_bit"),
    (inflight, "test_scheduler_threads_give_the_pinned_run_of_the_spread_network"),
    (inflight, "test_the_spread_network_under_the_simple_timing_model_is_unchanged_bit_for_bit"),
    (inflight, "test_messages_arriving_together_and_a_burst_after_silence_are_unchanged_bit_for_bit"),
    (inflight, "test_messages_received_at_the_same_instant_are_unchanged_bit_for_bit"),
    (inflight, "test_messages_blocked_on_links_that_buffer_nothing_are_unchanged_bit_for_bit"),
    (inflight, "test_blocked_messages_with_unequal_receive_delays_are_unchanged_bit_for_bit"),
    (inflight, "test_a_core_whose_messages_are_received_out_of_order_is_unchanged_bit_for_bit"),
]


@pytest.mark.parametrize("module, name", PINNED, ids=[name for _, name in PINNED])
def test_the_pins_hold_through_the_bulk_load(monkeypatch, module, name):
    calls = []

    def counted(groups, edges, *, arch=None):
        calls.append(len(edges))
        return make_chip_bulk(groups, edges, arch=arch)

    monkeypatch.setattr(module, "make_chip", counted)
    getattr(module, name)()
    # Every chip of the test was loaded in bulk, each with connections.
    assert calls and all(calls)


def test_the_order_of_calls_does_not_move_axons_or_addresses():
    groups, edges, steps = spread_network()
    chip, _ = make_chip_bulk_reversed(groups, edges)
    reversed_connectivity = connectivity_digest(chip)
    assert digest_of(full_payload(run(chip, steps))) == SPREAD_DETAILED_DIGEST
    chip, _ = make_chip(groups, edges)
    existing_connectivity = connectivity_digest(chip)
    assert reversed_connectivity is not None and existing_connectivity is not None
    assert reversed_connectivity == existing_connectivity

    # The two calls of the spread network reach disjoint cores. In the crossed network the
    # calls from a_in and from z_mid reach the same cores of b_out, and the call from z_mid,
    # issued first here, still takes its synapse addresses after those of a_in.
    groups, edges, steps = crossed_network()
    runs = runs_of(edges)
    core_of = cores_of(groups)
    from_a_in, from_z_mid = ({core_of[(item[1], int(j))] for j in item[3]}
                             for item in (runs[1], runs[3]))
    assert (runs[1][0], runs[3][0]) == ("a_in", "z_mid")
    assert len(from_a_in & from_z_mid) == 4
    chip, _ = chip_from_runs(groups, [runs[3]] + runs[:3])
    permuted = (connectivity_digest(chip), digest_of(full_payload(run(chip, steps))))
    chip, _ = make_chip(groups, edges)
    existing = (connectivity_digest(chip), digest_of(full_payload(run(chip, steps))))
    assert existing[0] is not None
    assert permuted == existing


Z_TILES = (2, 3, 4, 5)
B_TILES = (3, 4, 5, 6)


def crossed_network():
    """Groups whose name order (``a_in``, ``b_out``, ``z_mid``) differs from the order of their
    calls. ``a_in``: six graded sources, three on core 0 of tile 0 and three on core 0 of tile 1,
    sending values in [1, 3] at each of six steps. ``z_mid``: eight gated IF neurons checked at
    every update, two on core 1 of each of tiles 2 to 5. ``b_out``: eight ``DST`` neurons, two on
    core 1 of each of tiles 3 to 6, so that three cores hold neurons of both.

    The rows come in four calls, ``a_in`` to ``z_mid``, ``a_in`` to ``b_out``, ``a_in`` to
    ``z_mid`` again and ``z_mid`` to ``b_out``. The rows of the sources interleave within each
    call. The pair (``a_in`` 1, ``z_mid`` 2) appears twice in the first call, and the pair
    (``a_in`` 0, ``z_mid`` 0) appears in the first and the third. The two rows of each pair
    carry two weights. ``a_in`` 0 reaches core 1 of tile 3 from each of its three calls, through
    ``z_mid`` 3, ``b_out`` 1 and ``z_mid`` 2, so the order of its calls shows in the order within
    its axon to that core. A load that merged the two calls from ``a_in`` to ``z_mid`` would
    put ``z_mid`` 2 before ``b_out`` 1 there."""
    steps = 6
    rng = np.random.default_rng(20261207)
    values = rng.integers(1, 4, (6, steps))
    hidden = dict(threshold=8, initial_voltage=0, window_start=0, stride=1)
    groups = [
        ("a_in", "loihi_if_gated", [dict(graded_values=list(map(int, v))) for v in values],
         [(0, 0)] * 3 + [(1, 0)] * 3),
        ("z_mid", "loihi_if_gated", [dict(hidden) for _ in range(8)],
         [(t, 1) for t in Z_TILES for _ in range(2)]),
        ("b_out", "loihi_if_gated", [dict(DST) for _ in range(8)],
         [(t, 1) for t in B_TILES for _ in range(2)]),
    ]
    rows = [("a_in", i, "z_mid", (2 * i) % 8) for i in range(6)]
    rows += [("a_in", i, "z_mid", (2 * i + 3) % 8) for i in range(6)]
    rows += [("a_in", 1, "z_mid", 2)]
    rows += [("a_in", i, "b_out", (2 * i + 1) % 8) for i in range(6)]
    rows += [("a_in", 0, "z_mid", 0), ("a_in", 0, "z_mid", 2)]
    rows += [("a_in", i, "z_mid", (2 * i + 5) % 8) for i in range(6)]
    rows += [("z_mid", j, "b_out", (j + k) % 8) for j in range(8) for k in (0, 2, 4)]
    edges = []
    first_weight = {}
    for row, weight in zip(rows, rng.integers(-3, 8, len(rows))):
        # The second row of a pair takes a weight other than the first.
        weight = first_weight[row] + 1 if row in first_weight else int(weight)
        first_weight.setdefault(row, weight)
        edges.append(row + (weight,))
    return groups, edges, steps


def cores_of(groups):
    """The (tile, core offset) of every neuron, by (group, index)."""
    return {(name, k): place for name, _, _, places in groups for k, place in enumerate(places)}


def test_the_crossed_network_equals_the_existing_path():
    groups, edges, steps = crossed_network()
    core_of = cores_of(groups)
    runs = runs_of(edges)
    assert [(s, d) for s, d, *_ in runs] == [("a_in", "z_mid"), ("a_in", "b_out"),
                                            ("a_in", "z_mid"), ("z_mid", "b_out")]
    # Source a_in 0 has rows in each of its three calls, and reaches one core from all three.
    assert all(0 in run_rows[2] for run_rows in runs[:3])
    calls_to_core = {}
    for index, (s, d, src, dst, _) in enumerate(runs):
        for i, j in zip(src, dst):
            calls_to_core.setdefault((s, int(i), core_of[(d, int(j))]), set()).add(index)
    assert calls_to_core[("a_in", 0, (3, 1))] == {0, 1, 2}
    assert core_of[("z_mid", 3)] == core_of[("b_out", 1)] == core_of[("z_mid", 2)] == (3, 1)
    pairs = Counter(edge[:4] for edge in edges)
    duplicated = {pair for pair, count in pairs.items() if count > 1}
    assert duplicated == {("a_in", 0, "z_mid", 0), ("a_in", 1, "z_mid", 2)}
    for pair in duplicated:
        assert len({edge[4] for edge in edges if edge[:4] == pair}) == 2
    rows_to_core = Counter((e[0], e[1], core_of[(e[2], e[3])]) for e in edges)
    for source in {edge[:2] for edge in edges}:
        assert sum(key[:2] == source for key in rows_to_core) >= 3, source
    # Both rows of each pair reach the core of their destination.
    assert rows_to_core[("a_in", 0, core_of[("z_mid", 0)])] == 2
    assert rows_to_core[("a_in", 1, core_of[("z_mid", 2)])] == 2

    outputs = []
    connectivity = []
    for maker in (make_chip, make_chip_bulk):
        chip, _ = maker(groups, edges)
        connectivity.append(connectivity_digest(chip))
        outputs.append(run(chip, steps))
    assert None not in connectivity
    assert connectivity[0] == connectivity[1]
    assert digest_of(full_payload(outputs[0])) == digest_of(full_payload(outputs[1]))

    for out in outputs:
        sent = [m for step in out["message_trace"] for m in step if not m["placeholder"]]
        assert any(m["src_neuron_group_id"] == "z_mid" for m in sent)
        for source in (("a_in", 0), ("a_in", 1)):
            mine = [m for m in sent
                    if (m["src_neuron_group_id"], m["src_neuron_offset"]) == source]
            assert mine, source
            for m in mine:
                place = (m["dest_tile_id"], m["dest_core_offset"])
                assert m["spikes"] == rows_to_core[source + (place,)], (source, place)


def test_the_connectivity_digest_sees_order_within_an_axon():
    groups, edges = binary_parts()
    core_of = cores_of(groups)
    # The first two rows leave input 0 for layer_0 0 and layer_0 1, which share core (0, 1).
    assert edges[0][:2] == edges[1][:2] == ("input", 0)
    assert core_of[edges[0][2:4]] == core_of[edges[1][2:4]]
    assert edges[0][3] != edges[1][3]
    swapped = [edges[1], edges[0]] + list(edges[2:])
    digests = []
    connectivity = []
    for rows in (edges, swapped):
        chip, _ = make_chip_bulk(groups, rows)
        connectivity.append(connectivity_digest(chip))
        digests.append(payload_digest(chip))
    assert digests == [BINARY_DIGEST, BINARY_DIGEST]
    assert None not in connectivity
    assert connectivity[0] != connectivity[1]


EMPTY = np.zeros(0, dtype=np.int64)


def test_empty_calls_and_unconnected_groups_change_nothing():
    groups, edges = binary_parts()
    first, second = runs_of(edges)
    # A call with no row between the two calls of the binary network.
    chip, _ = chip_from_runs(groups, [first, ("input", "layer_1", EMPTY, EMPTY, EMPTY), second])
    assert payload_digest(chip) == BINARY_DIGEST

    # A group of two neurons with no connection, first in name order and first mapped, on the
    # core of two layer_0 neurons, and a call with no row from it.
    spare = ("a_spare", "loihi_if_gated", [dict(DST), dict(DST)], [(0, 1), (0, 1)])
    with_spare = [spare] + list(groups)
    chip, _ = make_chip(with_spare, edges)
    existing = (payload_digest(chip), connectivity_digest(chip))
    chip, _ = chip_from_runs(with_spare,
                             [first, ("a_spare", "layer_0", EMPTY, EMPTY, EMPTY), second])
    bulk = (payload_digest(chip), connectivity_digest(chip))
    assert existing[1] is not None
    assert bulk == existing
    assert existing[0] != BINARY_DIGEST


def fitted(values, dtype):
    """``values`` as ``dtype`` when every value fits, else unchanged."""
    info = np.iinfo(dtype)
    if values.min() >= info.min and values.max() <= info.max:
        return values.astype(dtype)
    return values


def test_integer_widths_and_views_load_alike():
    groups, edges, steps = crossed_network()
    runs = runs_of(edges)

    def digests(variant):
        chip, _ = chip_from_runs(groups, variant)
        return connectivity_digest(chip), digest_of(full_payload(run(chip, steps)))

    expected = digests(runs)
    assert expected[0] is not None
    for dtype in (np.int32, np.int16, np.uint8):
        variant = [(s, d) + tuple(fitted(a, dtype) for a in arrays) for s, d, *arrays in runs]
        converted = [a.dtype == dtype for _, _, *arrays in variant for a in arrays]
        # The indices fit every width. The weights hold negative values, which uint8 cannot.
        assert sum(converted) >= 2 * len(runs)
        assert digests(variant) == expected, dtype
    columns = []
    for s, d, src, dst, weight in runs:
        table = np.stack([src, dst, weight], axis=1)
        assert table.dtype == np.int64 and table.shape == (len(src), 3)
        assert not table[:, 2].flags["C_CONTIGUOUS"]
        columns.append((s, d, table[:, 0], table[:, 1], table[:, 2]))
    assert digests(columns) == expected

    # Floating, boolean and 64-bit unsigned arrays are refused in each position, and a refused
    # call adds nothing.
    groups, edges = binary_parts()
    arch = load_loihi2_candidate()
    network, made = build_network(groups, arch)
    chip = sanafe.SpikingChip(arch)
    chip.load_neurons(network)
    good = np.zeros(1, dtype=np.int64)
    for bad in (np.zeros(1, dtype=np.float64), np.zeros(1, dtype=bool),
                np.zeros(1, dtype=np.uint64)):
        for position in range(3):
            arrays = [good, good, good]
            arrays[position] = bad
            with pytest.raises(TypeError, match=("src", "dst", "weight")[position]):
                chip.connect_bulk(made["input"], made["layer_0"], *arrays)
    for item in calls_of(made, runs_of(edges)):
        chip.connect_bulk(*item)
    chip.finish_load()
    assert payload_digest(chip) == BINARY_DIGEST


def with_value(values, index, value):
    """A copy of ``values`` with ``value`` at ``index``."""
    changed = values.copy()
    changed[index] = value
    return changed


def test_refusals():
    groups, edges = binary_parts()
    arch = load_loihi2_candidate()
    network, made = build_network(groups, arch)
    connected, _ = build_network(groups, arch, edges)
    first, second = calls_of(made, runs_of(edges))

    # No open bulk load.
    chip = sanafe.SpikingChip(arch)
    with pytest.raises(RuntimeError, match="load_neurons"):
        chip.connect_bulk(*first)
    with pytest.raises(RuntimeError, match="load_neurons"):
        chip.finish_load()

    # After finish_load, which also refuses a second call. Neither refusal changes the run.
    chip.load_neurons(network)
    assert chip.connect_bulk(*first) == 12
    assert chip.connect_bulk(*second) == 6
    chip.finish_load()
    with pytest.raises(RuntimeError, match="load_neurons"):
        chip.connect_bulk(*first)
    with pytest.raises(RuntimeError, match="load_neurons"):
        chip.finish_load()
    # load(net, overwrite=False) would build axons a second time over the bulk connections.
    with pytest.raises(RuntimeError, match="bulk"):
        chip.load(connected, overwrite=False)
    assert payload_digest(chip) == BINARY_DIGEST

    # A network that holds a connection.
    with pytest.raises(ValueError, match=r"input\[0\]"):
        sanafe.SpikingChip(arch).load_neurons(connected)

    # Refused rows and groups. Each refused call comes between the two valid calls and adds
    # nothing, so the load then gives the pinned run.
    other = sanafe.Network()
    bigger = other.create_neuron_group("layer_0", 5)
    absent = other.create_neuron_group("absent", 3)
    src_group, dst_group, src, dst, weight = first
    refused = [
        ((src_group, dst_group, src, dst[:-1], weight), "length"),
        ((src_group, dst_group, src.reshape(3, 4), dst, weight), "one-dimensional"),
        ((src_group, dst_group, src, with_value(dst, 5, 3), weight),
         r"index 3 at row 5 is outside group 'layer_0'"),
        ((src_group, dst_group, with_value(src, 7, -1), dst, weight),
         r"index -1 at row 7 is outside group 'input'"),
        ((src_group, bigger, src, dst, weight), r"'layer_0' has 5 neurons"),
        ((src_group, absent, src, dst, weight), r"'absent' is not loaded"),
        ((src_group, dst_group, src, dst, with_value(weight, 4, 2**31)),
         r"2147483648 at row 4 from input\[1\] to layer_0\[1\]"),
    ]
    for arguments, message in refused:
        chip = sanafe.SpikingChip(arch)
        chip.load_neurons(network)
        chip.connect_bulk(*first)
        with pytest.raises(ValueError, match=message):
            chip.connect_bulk(*arguments)
        chip.connect_bulk(*second)
        chip.finish_load()
        assert payload_digest(chip) == BINARY_DIGEST, message

    # A run while the bulk load is open is refused before any step.
    chip = sanafe.SpikingChip(arch)
    chip.load_neurons(network)
    chip.connect_bulk(*first)
    with pytest.raises(RuntimeError, match="finish_load"):
        run(chip, 1)
    with pytest.raises(RuntimeError, match="finish_load"):
        chip.sim(1)
    chip.connect_bulk(*second)
    chip.finish_load()
    assert payload_digest(chip) == BINARY_DIGEST

    # A destination whose synapse unit its core lacks is refused as chip.load refuses it.
    def lacking(chip_arch, with_connection):
        net = sanafe.Network()
        source = net.create_neuron_group("input", 1)
        target = net.create_neuron_group("layer_0", 1, default_synapse_hw_name="absent_synapse")
        for group, (tile, core) in ((source, (0, 0)), (target, (0, 1))):
            group[0].set_attributes(soma_hw_name="loihi_if_gated", model_attributes=dict(DST))
            group[0].map_to_core(chip_arch.tiles[tile].cores[core])
        if with_connection:
            source[0].connect_to_neuron(target[0], {"weight": 1})
        return net, source, target

    net, _, _ = lacking(arch, True)
    with pytest.raises(sanafe.HardwareMappingError, match="absent_synapse"):
        sanafe.SpikingChip(arch).load(net)
    net, source, target = lacking(arch, False)
    chip = sanafe.SpikingChip(arch)
    chip.load_neurons(net)
    one = np.zeros(1, dtype=np.int64)
    with pytest.raises(sanafe.HardwareMappingError, match=r"layer_0\[0\].*row 0.*absent_synapse"):
        chip.connect_bulk(source, target, one, one, one + 1)
    chip.finish_load()
    assert [len(chip.core_connectivity(c)["post"]) for c in range(chip.core_count)] == \
        [0] * chip.core_count


def test_a_weight_outside_16_bits_is_refused_as_load_refuses_it():
    groups, edges = binary_parts()
    heavy = [edges[0][:4] + (40000,)] + list(edges[1:])
    with pytest.raises(ValueError, match="signed 16-bit") as by_load:
        make_chip(groups, heavy)
    arch = load_loihi2_candidate()
    network, made = build_network(groups, arch)
    chip = sanafe.SpikingChip(arch)
    chip.load_neurons(network)
    for item in calls_of(made, runs_of(heavy)):
        chip.connect_bulk(*item)
    with pytest.raises(ValueError) as by_finish:
        chip.finish_load()
    assert type(by_finish.value) is type(by_load.value)
    assert str(by_finish.value) == str(by_load.value)

    # The chip is now in a failed state, which only load_neurons or load clears.
    valid = calls_of(made, runs_of(edges))
    with pytest.raises(RuntimeError, match="load_neurons"):
        run(chip, 1)
    with pytest.raises(RuntimeError, match="load_neurons"):
        chip.finish_load()
    with pytest.raises(RuntimeError, match="load_neurons"):
        chip.connect_bulk(*valid[0])
    assert sanafe.bulk.load(chip, network, valid) == len(edges)
    assert payload_digest(chip) == BINARY_DIGEST


SYNAPSE_MODEL = "                model: current_based_int"


def forced_update_flags(chip):
    """The flag of forced synapse updates of every mapped neuron, by (group, offset)."""
    return {(name, neuron.offset): neuron.check_for_synapse_updates_every_timestep
            for name, neurons in chip.mapped_neuron_groups.items() for neuron in neurons}


def test_forced_synapse_updates_equal_on_both_paths():
    forced_arch = candidate_with([(SYNAPSE_MODEL,
                                   SYNAPSE_MODEL + "\n                update_every_timestep: true")])
    # Only the synapse unit is forced. Its update reports no energy and no latency, so the run
    # cannot show whether the flag reached the neurons of a bulk load. The flag of every neuron
    # is compared instead, on the forced architecture and on the candidate.
    units = {unit.name: unit.model_info.update_every_timestep
             for unit in forced_arch.tiles[0].cores[0].pipeline_hw}
    assert units["loihi_dense_synapse"]
    assert sum(units.values()) == 1
    groups, edges = binary_parts()
    # The flag is set on the post neuron of each connection through the forced unit.
    post_neurons = {("layer_0", i) for i in range(3)} | {("layer_1", i) for i in range(2)}
    for arch, forced in ((forced_arch, True), (load_loihi2_candidate(), False)):
        flags = []
        digests = []
        for maker in (make_chip, make_chip_bulk):
            chip, _ = maker(groups, edges, arch=arch)
            flags.append(forced_update_flags(chip))
            digests.append(payload_digest(chip))
        assert len(flags[0]) == 9
        assert flags[0] == flags[1]
        assert {key for key, flag in flags[0].items() if flag} == (post_neurons if forced
                                                                    else set())
        assert digests[0] == digests[1]


def bulk_chip_and_description(groups, edges):
    """A chip loaded in bulk and a weak reference to its network, the only remaining reference
    to which this function drops on return."""
    arch = load_loihi2_candidate()
    network, made = build_network(groups, arch)
    chip = sanafe.SpikingChip(arch)
    sanafe.bulk.load(chip, network, calls_of(made, runs_of(edges)))
    return chip, weakref.ref(network)


def test_a_bulk_loaded_network_runs_the_same_after_its_description_is_deleted():
    chip, description = bulk_chip_and_description(*binary_parts((1, 0)))
    gc.collect()
    assert description() is None
    assert payload_digest(chip) == BINARY_ACROSS_TILES_DIGEST


def test_reset_repeats_on_both_paths():
    groups, edges = binary_parts()
    first = []
    second = []
    for maker in (make_chip, make_chip_bulk):
        chip, _ = maker(groups, edges)
        first.append(payload_digest(chip))
        chip.reset()
        second.append(payload_digest(chip))
    assert first == [BINARY_DIGEST, BINARY_DIGEST]
    assert second[0] == second[1]


def test_load_after_a_bulk_load_gives_the_existing_run():
    groups, edges = binary_parts()
    arch = load_loihi2_candidate()
    network, made = build_network(groups, arch)
    connected, _ = build_network(groups, arch, edges)
    chip = sanafe.SpikingChip(arch)
    sanafe.bulk.load(chip, network, calls_of(made, runs_of(edges)))
    chip.load(connected)
    assert payload_digest(chip) == BINARY_DIGEST


def spoiled_networks(groups, arch):
    """Networks of ``groups`` with one more neuron that ``map_neurons`` cannot map, by name. In
    ``unplaced`` the neuron has no core and is the first in the order of mapping. In ``late`` it is
    mapped last, to a core that lacks its soma unit, so the chip has mapped every other neuron
    when the error comes."""
    unplaced, _ = build_network(groups, arch)
    unplaced.create_neuron_group("unplaced", 1)
    late, _ = build_network(groups, arch)
    neuron = late.create_neuron_group("late", 1)[0]
    neuron.set_attributes(soma_hw_name="absent_soma")
    neuron.map_to_core(arch.tiles[0].cores[0])
    return {"unplaced": (unplaced, r"unplaced\.0 not mapped"), "late": (late, "absent_soma")}


def test_a_neuron_that_cannot_be_mapped_leaves_the_chip_failed_until_a_valid_load():
    groups, edges = binary_parts()
    arch = load_loihi2_candidate()
    network, made = build_network(groups, arch)
    valid = calls_of(made, runs_of(edges))
    for name, (spoiled, message) in spoiled_networks(groups, arch).items():
        chip = sanafe.SpikingChip(arch)
        with pytest.raises(sanafe.HardwareMappingError, match=message):
            chip.load_neurons(spoiled)
        with pytest.raises(RuntimeError, match="load_neurons or load"):
            run(chip, 1)
        with pytest.raises(RuntimeError, match="load_neurons or load"):
            chip.sim(1)
        with pytest.raises(RuntimeError, match="load_neurons or load"):
            chip.connect_bulk(*valid[0])
        with pytest.raises(RuntimeError, match="load_neurons or load"):
            chip.finish_load()
        assert sanafe.bulk.load(chip, network, valid) == len(edges), name
        assert payload_digest(chip) == BINARY_DIGEST, name


def test_load_clears_an_open_or_failed_bulk_load_and_runs():
    groups, edges = binary_parts()
    arch = load_loihi2_candidate()
    network, made = build_network(groups, arch)
    connected, _ = build_network(groups, arch, edges)
    first, second = calls_of(made, runs_of(edges))
    heavy = [edges[0][:4] + (40000,)] + list(edges[1:])

    def open_load(chip):
        chip.load_neurons(network)
        chip.connect_bulk(*first)

    def failed_in_finish_load(chip):
        chip.load_neurons(network)
        for item in calls_of(made, runs_of(heavy)):
            chip.connect_bulk(*item)
        with pytest.raises(ValueError, match="signed 16-bit"):
            chip.finish_load()

    def failed_in_load_neurons(chip):
        spoiled, message = spoiled_networks(groups, arch)["late"]
        with pytest.raises(sanafe.HardwareMappingError, match=message):
            chip.load_neurons(spoiled)

    for state in (open_load, failed_in_finish_load, failed_in_load_neurons):
        chip = sanafe.SpikingChip(arch)
        state(chip)
        with pytest.raises(RuntimeError):
            chip.sim(1)
        chip.load(connected)
        assert payload_digest(chip) == BINARY_DIGEST, state.__name__
        # The bulk load is closed, so its calls are refused as on a chip that never opened one.
        with pytest.raises(RuntimeError, match="needs an open bulk load"):
            chip.connect_bulk(*second)
        with pytest.raises(RuntimeError, match="needs an open bulk load"):
            chip.finish_load()


# Rows of a network with delayed connections, one item per call in order:
# (src_group, dst_group, rows of (src, dst, weight), delays or None). The source input[0] has rows
# from a call without delays followed by one with delays, and from one with delays followed by
# one without, so the delays must stay aligned with the rows of each source across calls.
DELAYED_CALLS = [
    ("input", "layer_0", [(0, 0, 2), (1, 1, 3)], None),
    ("input", "layer_0", [(0, 1, 4), (1, 2, 5), (0, 2, 1)], [2, 1, 0]),
    ("input", "layer_1", [(0, 0, 3), (1, 1, -2)], [3, 1]),
    ("input", "layer_1", [(0, 1, 6), (1, 0, 7)], None),
]


def delayed_groups():
    return [
        ("input", "loihi_if_gated",
         [dict(graded_values=[3, 1, 2]), dict(graded_values=[2, 0, 4])], [(0, 0)] * 2),
        ("layer_0", "loihi_if_gated", [dict(DST) for _ in range(3)], [(0, 1)] * 3),
        ("layer_1", "loihi_if_gated", [dict(DST) for _ in range(2)], [(1, 0)] * 2),
    ]


def delayed_items(made, calls):
    """The items of ``sanafe.bulk.load`` for ``calls``, with a sixth entry where a call has
    delays."""
    items = []
    for s, d, rows, delays in calls:
        src, dst, weight = (np.array(column, dtype=np.int64) for column in zip(*rows))
        item = (made[s], made[d], src, dst, weight)
        if delays is not None:
            item += (np.array(delays, dtype=np.int64),)
        items.append(item)
    return items


def delayed_chip_existing(calls):
    """The network of ``calls`` connected by ``connect_neurons_sparse`` and loaded by load."""
    arch = load_loihi2_candidate()
    network, made = build_network(delayed_groups(), arch)
    for s, d, rows, delays in calls:
        attributes = {"weight": [w for _, _, w in rows]}
        if delays is not None:
            attributes["delay"] = list(delays)
        made[s].connect_neurons_sparse(made[d], attributes, [(a, b) for a, b, _ in rows])
    chip = sanafe.SpikingChip(arch)
    chip.load(network)
    return chip


def test_delayed_connections_load_alike_on_both_paths():
    steps = 8
    existing = delayed_chip_existing(DELAYED_CALLS)
    existing_connectivity = connectivity_digest(existing)
    existing_run = run_digest(existing, steps)

    arch = load_loihi2_candidate()
    network, made = build_network(delayed_groups(), arch)
    chip = sanafe.SpikingChip(arch)
    assert sanafe.bulk.load(chip, network, delayed_items(made, DELAYED_CALLS)) == 9
    assert connectivity_digest(chip) == existing_connectivity
    assert run_digest(chip, steps)["digest"] == existing_run["digest"]

    # The delays move the run, so the equal digests show that the bulk load applied them.
    undelayed = [(s, d, rows, None) for s, d, rows, _ in DELAYED_CALLS]
    assert run_digest(delayed_chip_existing(undelayed), steps)["digest"] != \
        existing_run["digest"]


def test_a_bulk_delay_outside_its_range_is_refused_before_any_row_is_appended():
    steps = 8
    expected = run_digest(delayed_chip_existing(DELAYED_CALLS), steps)["digest"]
    arch = load_loihi2_candidate()
    network, made = build_network(delayed_groups(), arch)
    items = delayed_items(made, DELAYED_CALLS)
    src_group, dst_group, src, dst, weight, delay = items[1]
    refused = [
        (with_value(delay, 1, 64), r"Delay 64 at row 1 from input\[1\] to layer_0\[2\]"),
        (with_value(delay, 2, -1), r"Delay -1 at row 2 from input\[0\] to layer_0\[2\]"),
        (delay[:-1], "length"),
    ]
    for bad, message in refused:
        chip = sanafe.SpikingChip(arch)
        chip.load_neurons(network)
        chip.connect_bulk(*items[0])
        with pytest.raises(ValueError, match=message):
            chip.connect_bulk(src_group, dst_group, src, dst, weight, delay=bad)
        for item in items[1:]:
            chip.connect_bulk(*item[:5], **({"delay": item[5]} if len(item) == 6 else {}))
        chip.finish_load()
        assert run_digest(chip, steps)["digest"] == expected, message
    # The delay is a keyword-only argument.
    chip = sanafe.SpikingChip(arch)
    chip.load_neurons(network)
    with pytest.raises(TypeError):
        chip.connect_bulk(src_group, dst_group, src, dst, weight, delay)

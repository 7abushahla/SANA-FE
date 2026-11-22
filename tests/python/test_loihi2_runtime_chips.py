"""The boundary term of the max-affine runtime bound over several Loihi 2 chips.

A chain of 32 neurons on core 0 of tile 28 (chip 0) sends one message per neuron in the first
step to one neuron on core 0 of a tile on the last chip, so every message crosses each boundary
on its way.
"""
from dataclasses import replace
import math

import numpy as np
import pytest

import sanafe
from sanafe.lava_integer import _build_network
from sanafe.loihi2_chips import barrier_seconds, crossing_seconds, load_loihi2_multichip
from sanafe.loihi2_runtime import RuntimeRates, analyze_binary_chain, max_affine_runtime
from test_loihi2_runtime import event, manifest, message, result

TINY = RuntimeRates(dendop_seconds=1e-15, synop_seconds=1e-15, synmem_read_seconds=1e-15,
                    link_bits_per_second=1e18, barrier_seconds=1e-15, dense_entries_per_read=1)


def chain(n_chips, dst_tile, factor):
    """Run the chain of sizes ``[32, 1]`` for 2 updates on ``n_chips`` chips with the crossing
    latency of ``factor``, the second layer on core 0 of ``dst_tile``, and return
    ``(result, manifest)``."""
    arch = load_loihi2_multichip(n_chips, factor)
    source = dict(threshold=2, bias=0, initial_voltage=0, valid_start=0, valid_stop=2**31 - 1)
    target = source | dict(threshold=(1 << 23) - 2)
    states = [{name: [value] * size for name, value in attrs.items()}
              for size, attrs in ((32, source), (1, target))]
    cores = [arch.tiles[28].cores[0], arch.tiles[dst_tile].cores[0]]
    network = _build_network([32, 1], states, cores, [[[1] * 32]], np.array([[2, 0]] * 32))
    chip = sanafe.SpikingChip(arch)
    chip.load(network)
    out = chip.sim(2, spike_trace=True, message_trace=True, perf_trace=True)
    man = {"schema_version": 1, "execution_profile": "qcfs-if-int24-binary-v1",
           "architecture_profile": {"topology": {"width": 8 * n_chips, "height": 4,
                                                 "chip_width": 8}},
           "layer_sizes": [32, 1], "placements": [[28, 0], [dst_tile, 0]],
           "effective_weights": [[[1] * 32]], "updates": 2}
    return out, man


def test_a_one_chip_workload_and_estimate_keep_their_keys():
    # The manifest and trace of test_loihi2_runtime
    work = analyze_binary_chain(manifest(), result([[message(0, 0, 0, 4, 2)], []],
                                                   [[event(0)], []]), packet_bits=32)
    assert "boundaries" not in work["steps"][0] and set(work["steps"][0]["maxima"]) == {
        "dendops", "synops", "dense_synmem_entries", "interrouter_link_bits", "link_bits"}
    est = max_affine_runtime(work, TINY)
    assert "boundary_crossing_seconds" not in est["rates"] and \
        set(est["steps"][0]["terms_seconds"]) == {"dendop", "synop", "synmem", "link", "barrier"}


def test_boundary_messages_are_counted_per_link_and_direction():
    m = manifest(sizes=(1, 1, 1), places=((28, 0), (32, 0), (28, 1)),
                 weights=(((1,),), ((1,),)))
    m["architecture_profile"]["topology"] = {"width": 16, "height": 4, "chip_width": 8}
    m["updates"] = 1
    trace = result([[message(0, 0, 28, 32, 1), message(1, 0, 32, 28, 1, dst_core=1)]],
                   [[event(0), event(1)]], updated=[3])
    step = analyze_binary_chain(m, trace, packet_bits=32)["steps"][0]
    assert step["boundaries"] == [{"boundary": 0, "direction": "east", "messages": 1},
                                  {"boundary": 0, "direction": "west", "messages": 1}]
    assert step["maxima"]["boundary_messages"] == 1


@pytest.mark.parametrize("chip_width", [0, True, 3])
def test_a_chip_width_that_does_not_divide_the_width_is_refused(chip_width):
    m = manifest(sizes=(1, 1), places=((28, 0), (32, 0)), weights=(((1,),),))
    m["architecture_profile"]["topology"] = {"width": 16, "height": 4, "chip_width": chip_width}
    m["updates"] = 1
    trace = result([[message(0, 0, 28, 32, 1)]], [[event(0)]], updated=[2])
    with pytest.raises(ValueError, match="chip_width"):
        analyze_binary_chain(m, trace, packet_bits=32)


def test_the_boundary_term_is_the_busiest_link_times_the_crossing_time():
    result_, man = chain(2, 32, 30.0)
    est = max_affine_runtime(analyze_binary_chain(man, result_, packet_bits=32),
                             replace(TINY, boundary_crossing_seconds=crossing_seconds(30.0)))
    assert est["steps"][0]["bottleneck"] == "boundary"
    assert est["steps"][0]["lower_bound_seconds"] == pytest.approx(32 * crossing_seconds(30.0),
                                                                   rel=1e-12)


@pytest.mark.parametrize("n_chips,dst_tile", [(2, 32), (3, 64)])
@pytest.mark.parametrize("factor", [7.5, 30.0])
def test_the_bound_is_below_the_simulated_step_and_close_where_the_boundary_binds(
        n_chips, dst_tile, factor):
    result_, man = chain(n_chips, dst_tile, factor)
    arch = load_loihi2_multichip(n_chips, factor)
    work = analyze_binary_chain(man, result_, packet_bits=32)
    # Every message crosses every boundary of its route, so each boundary carries all 32.
    assert work["steps"][0]["boundaries"] == [
        {"boundary": b, "direction": "east", "messages": 32} for b in range(n_chips - 1)]
    step = max_affine_runtime(work, replace(TINY, boundary_crossing_seconds=crossing_seconds(
        factor)))["steps"][0]
    bound = step["lower_bound_seconds"]
    simulated = result_["perf_trace"]["sim_time"][0] - barrier_seconds(arch, 2, 2)
    assert bound <= simulated * (1 + 1e-12)  # the estimate is a lower bound
    assert step["bottleneck"] == "boundary" and simulated <= 1.10 * bound


def test_the_crossing_coefficient_must_be_positive_and_finite():
    for bad in (0, -1e-9, math.inf, math.nan, True):
        with pytest.raises(ValueError):
            replace(TINY, boundary_crossing_seconds=bad)

"""The delay of a connection in the integer path: the edge attribute ``delay`` of the dendrite
model ``accumulator_int``, an integer from 0 to 63 with Lava's meaning.

A message processed in step ``s`` on a synapse of delay ``d`` reaches the soma at step
``s + 1 + d``, whether or not any message arrives in step ``s + d``. Delay 0, or no attribute, is
the path the accumulator took before delays existed.
"""
import numpy as np
import pytest

import sanafe
from sanafe.loihi2 import load_loihi2_candidate

from test_graded_messages import DST, run, sent_per_step
from test_scheduler_inflight import candidate_with


def delayed_chip(values, count, edges, *, arch=None, load=True):
    """Return ``(chip, network, arch)`` for graded sources and ``DST`` destinations.

    ``values`` holds the graded values of each source of the ``input`` group on (0, 0), and
    ``count`` destinations of ``layer_0`` sit on (0, 1). ``edges`` is a list of
    ``(src, dst, weight, delay)``, made by one ``connect_neurons_sparse`` call in list order, with
    no delay attribute where ``delay`` is None for every edge.
    """
    arch = load_loihi2_candidate() if arch is None else arch
    network = sanafe.Network()
    source = network.create_neuron_group("input", len(values), log_spikes=False,
                                         log_potential=False)
    for neuron, v in zip(source, values):
        neuron.set_attributes(soma_hw_name="loihi_if_gated",
                              model_attributes=dict(graded_values=list(v)))
        neuron.map_to_core(arch.tiles[0].cores[0])
    target = network.create_neuron_group("layer_0", count, log_spikes=True, log_potential=True)
    for neuron in target:
        neuron.set_attributes(soma_hw_name="loihi_if_gated", model_attributes=dict(DST))
        neuron.map_to_core(arch.tiles[0].cores[1])
    if edges:
        attributes = {"weight": [int(e[2]) for e in edges]}
        if any(e[3] is not None for e in edges):
            attributes["delay"] = [e[3] for e in edges]
        source.connect_neurons_sparse(target, attributes, [(e[0], e[1]) for e in edges])
    chip = sanafe.SpikingChip(arch)
    if load:
        chip.load(network)
    return chip, network, arch


def test_a_delay_postpones_delivery():
    chip, _, _ = delayed_chip([[3]], 2, [(0, 0, 5, 0), (0, 1, 5, 2)])
    out = run(chip, 5)
    assert out["potential_trace"] == [[0, 0], [15, 0], [15, 0], [15, 15], [15, 15]]
    # No message is sent in updates 2 to 4, so the second charge arrives on its own.
    assert sent_per_step(out) == [1, 0, 0, 0, 0]


def test_delayed_and_direct_charges_add():
    chip, _, _ = delayed_chip([[1, 1]], 1, [(0, 0, 5, 0), (0, 0, 7, 1)])
    out = run(chip, 5)
    potentials = [row[0] for row in out["potential_trace"]]
    assert potentials == [0, 5, 17, 24, 24]


def test_no_delay_attribute_and_delay_zero_are_the_present_path():
    without, _, _ = delayed_chip([[2, 3]], 2, [(0, 0, 4, None), (0, 1, -6, None)])
    with_zero, _, _ = delayed_chip([[2, 3]], 2, [(0, 0, 4, 0), (0, 1, -6, 0)])
    first, second = run(without, 4), run(with_zero, 4)
    assert first["potential_trace"] == second["potential_trace"] == \
        [[0, 0], [8, -12], [20, -30], [20, -30]]
    assert first["message_trace"] == second["message_trace"]
    assert first["energy"] == second["energy"]


def test_delay_bounds():
    chip, _, _ = delayed_chip([[3]], 1, [(0, 0, 5, 63)])
    potentials = [row[0] for row in run(chip, 66)["potential_trace"]]
    # Sent at update 1, the charge reaches the soma at update 1 + 1 + 63 = 65.
    assert potentials[63] == 0
    assert potentials[64] == 15
    for delay in (64, -1, 1.5):
        with pytest.raises(ValueError, match="delay"):
            delayed_chip([[3]], 1, [(0, 0, 5, delay)])


def test_reset_clears_pending_charges():
    fresh, _, _ = delayed_chip([[3]], 1, [(0, 0, 5, 2)])
    expected = run(fresh, 5)["potential_trace"]
    assert [row[0] for row in expected] == [0, 0, 0, 15, 15]

    chip, _, _ = delayed_chip([[3]], 1, [(0, 0, 5, 2)])
    # Stopped one step before the delayed charge is due.
    assert [row[0] for row in run(chip, 3)["potential_trace"]] == [0, 0, 0]
    chip.reset()
    assert run(chip, 5)["potential_trace"] == expected


def test_a_charge_due_across_calls_of_sim_arrives():
    chip, _, _ = delayed_chip([[3]], 1, [(0, 0, 5, 2)])
    potentials = [run(chip, 1)["potential_trace"][0][0] for _ in range(5)]
    assert potentials == [0, 0, 0, 15, 15]


def test_a_load_replaces_the_delays_of_the_previous_network():
    arch = load_loihi2_candidate()
    chip, _, _ = delayed_chip([[3]], 2, [(0, 0, 5, 3), (0, 1, 2, 1)], arch=arch)
    run(chip, 2)
    _, undelayed, _ = delayed_chip([[3]], 2, [(0, 0, 5, None), (0, 1, 2, None)], arch=arch,
                                   load=False)
    chip.load(undelayed)
    assert run(chip, 5)["potential_trace"] == [[0, 0], [15, 6], [15, 6], [15, 6], [15, 6]]


def test_the_registry_lists_delay():
    attributes = sanafe.model_attributes["accumulator_int"]
    assert "delay" in attributes
    # The names the model registered before the delay keep their place.
    for name in ("weight", "w", "threshold", "bias", "reset", "latency"):
        assert name in attributes


def test_a_delayed_sum_beyond_32_bits_is_refused():
    big = 2 ** 30
    chip, _, _ = delayed_chip([[big], [big]], 1, [(0, 0, 1, 1), (1, 0, 1, 1)])
    with pytest.raises(OverflowError, match="32-bit"):
        run(chip, 3)


def test_a_delayed_and_a_direct_charge_beyond_32_bits_together_are_refused():
    big = 2 ** 30
    # The delayed charge of update 1 and the direct charge of update 2 both reach update 3.
    chip, _, _ = delayed_chip([[big], [0, big]], 1, [(0, 0, 1, 1), (1, 0, 1, 0)])
    with pytest.raises(OverflowError, match="32-bit"):
        run(chip, 3)


def test_a_delay_requires_the_buffer_before_the_soma():
    arch = candidate_with([("buffer_position: soma", "buffer_position: dendrite")])
    chip, _, _ = delayed_chip([[3]], 1, [(0, 0, 5, 2)], arch=arch)
    with pytest.raises(ValueError, match=r"layer_0\[0\].*delay"):
        run(chip, 2)


@pytest.mark.parametrize("load_mode", ["sparse", "bulk"])
@pytest.mark.parametrize("delay, second_unit", [(2, True), (0, True), (2, False)])
def test_delay_requires_one_synapse_unit_per_accumulator(load_mode, delay, second_unit):
    arch = candidate_with([("          axon_out:\n", """            - name: another_synapse
              attributes:
                model: current_based_int
                energy_process_spike: 35.5e-12
                latency_process_spike: 0.76e-9
          axon_out:
""")])
    chip, net, _ = delayed_chip([[3], [3]], 1, [], arch=arch, load=False)
    source, first = net.groups["input"], net.groups["layer_0"]
    second = net.create_neuron_group(
        "layer_1", 1, log_potential=True, soma_hw_name="loihi_if_gated",
        default_synapse_hw_name="another_synapse" if second_unit else "loihi_dense_synapse",
        model_attributes=DST,
    )
    second[0].map_to_core(arch.tiles[0].cores[1])

    def load():
        if load_mode == "bulk":
            chip.load_neurons(net)
            at_zero = np.array([0])
            chip.connect_bulk(source, first, at_zero, at_zero, np.array([5]),
                              delay=np.array([delay]))
            chip.connect_bulk(source, second, np.array([1]), at_zero, np.array([7]))
            chip.finish_load()
        else:
            source.connect_neurons_sparse(first, {"weight": [5], "delay": [delay]}, [(0, 0)])
            source.connect_neurons_sparse(second, {"weight": [7]}, [(1, 0)])
            chip.load(net)

    if delay and second_unit:
        with pytest.raises(ValueError, match="delay.*synapse unit"):
            load()
    else:
        load()
        assert run(chip, 4)["potential_trace"] == [
            [0, 0], [0 if delay else 15, 21], [0 if delay else 15, 21], [15, 21],
        ]

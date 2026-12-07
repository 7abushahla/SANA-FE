"""The list of check ticks of the gated IF neuron (``integrate_fire_int24_gated``).

``check_ticks`` lists the zero-based updates at which the neuron compares its threshold, and
``check_biases`` the signed 24-bit bias that it adds at each of them, before the comparison. The
neuron integrates on every update as before. The list replaces the window (``window_start``,
``window_stop``, ``stride``) and its two biases, so it is refused beside any of them and beside
``hold_input``. A neuron without the list takes the window path unchanged, which the pinned
digests of the other test modules show.
"""
import numpy as np
import pytest

import sanafe
from test_graded_messages import digest_of, full_payload, make_chip, run, sources

GATED = "integrate_fire_int24_gated"
TICKS = [2, 3, 7]
BIASES = [5, -1, 2**22]
# The source sends 1 at updates 0 to 9, which reaches the neuron one update later, at updates
# 1 to 10. The neuron checks at updates 2, 3 and 7 only.
LISTED = dict(threshold=4, initial_voltage=0, check_ticks=TICKS, check_biases=BIASES)
# Update 2: 2 + 5 = 7 fires and leaves 3. Update 3: 4 - 1 = 3 does not fire. Updates 4 to 6
# reach 4, 5 and 6, at or above the threshold, and do not fire, since they are not listed.
# Update 7: 7 + 2^22 = 4194311 fires once and leaves 4194307.
LISTED_POTENTIALS = [[0], [1], [3], [3], [4], [5], [6], [4194307], [4194308], [4194309],
                     [4194310], [4194310]]
LISTED_SPIKES = [0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0]
WINDOW_FIELDS = dict(window_start=2, window_stop=9, stride=3, bias_at_start=1, bias_per_check=1)


def one_neuron(attrs):
    return ("layer_0", "loihi_if_gated", [attrs], [(0, 1)])


def listed_chip(attrs=LISTED):
    """The chip of one source that sends 1 at updates 0 to 9 to one neuron, on a weight of 1."""
    return make_chip([sources([[1] * 10]), one_neuron(attrs)], [("input", 0, "layer_0", 0, 1)])


def spike_counts(out):
    return [len(step) for step in out["spike_trace"]]


def mapped(chip):
    return chip.mapped_neuron_groups["layer_0"][0]


def rebased(payload, steps, messages):
    """The payload with the two counters of the chip that a reset does not restart moved back,
    the time step by ``steps`` in the message trace and the perf trace, and the id of every
    message that is not a placeholder by ``messages``."""
    def moved(m):
        out = dict(m, timestep=m["timestep"] - steps)
        if not m["placeholder"]:
            out["mid"] = m["mid"] - messages
        return out

    out = dict(payload)
    out["message_trace"] = [[moved(m) for m in row] for row in payload["message_trace"]]
    out["perf_trace"] = dict(payload["perf_trace"],
                             timestep=[t - steps for t in payload["perf_trace"]["timestep"]])
    return out


def test_checks_only_on_the_listed_updates():
    chip, _ = listed_chip()
    out = run(chip, 12)
    assert out["potential_trace"] == LISTED_POTENTIALS
    assert spike_counts(out) == LISTED_SPIKES


def test_the_list_counts_the_updates_of_the_neuron_across_calls():
    # The list is read by the neuron's own update index, which persists from one call of sim to
    # the next, and not by the time step of the call, which restarts.
    chip, _ = listed_chip()
    first, second = run(chip, 5), run(chip, 7)
    assert first["potential_trace"] + second["potential_trace"] == LISTED_POTENTIALS
    assert spike_counts(first) + spike_counts(second) == LISTED_SPIKES


# Eight destinations of two graded sources, one value of bias_at_start (a) and bias_per_check (b)
# each, with b at both edges of signed 16 bits and a + b near both edges of signed 24 bits.
SOURCE_VALUES = [[3, 0, 5, 1, 0, 2, 4, 0, 1, 3], [0, 2, 0, 0, 6, 1, 0, 3, 0, 0]]
A = [5, -7, 0, 300000, -40, 12, 8000000, -8000000]
B = [1, 2, -3, 32767, -32768, 0, -1, 7]
THRESHOLDS = [10, 20, 6, 1000000, 40, 8, 100, 30]
PLACES = [(0, 1)] * 4 + [(1, 0)] * 4


def window_or_list(form):
    """A run of 12 updates of the eight destinations in the window form (window_start 2,
    window_stop 9, stride 3, bias_at_start a, bias_per_check b) or in the list form (check_ticks
    [2, 5, 8], check_biases [a + b, b, b]). Every even destination is strict."""
    attrs = []
    for n, (a, b, threshold) in enumerate(zip(A, B, THRESHOLDS)):
        common = dict(threshold=threshold, initial_voltage=0, strict=n % 2 == 0)
        if form == "window":
            common.update(window_start=2, window_stop=9, stride=3, bias_at_start=a,
                          bias_per_check=b)
        else:
            common.update(check_ticks=[2, 5, 8], check_biases=[a + b, b, b])
        attrs.append(common)
    weights = np.random.default_rng(6).integers(-4, 9, (2, 8))
    edges = [("input", i, "layer_0", j, weights[i, j]) for i in range(2) for j in range(8)]
    chip, _ = make_chip([sources(SOURCE_VALUES), ("layer_0", "loihi_if_gated", attrs, PLACES)],
                        edges)
    return run(chip, 12, neuron_trace=True)


def test_the_list_equals_the_window():
    window, listed = window_or_list("window"), window_or_list("list")
    assert digest_of(full_payload(listed)) == digest_of(full_payload(window))
    assert listed["neuron_trace"] == window["neuron_trace"]
    # The comparison bites. Some destinations fire and some never do, only at the checks, and
    # some potential reaches its threshold off a check without firing.
    fired = {n.neuron_offset for step in listed["spike_trace"] for n in step}
    assert 0 < len(fired) < 8
    assert [u for u, step in enumerate(listed["spike_trace"]) if step] == [2, 5, 8]
    potentials = np.array(listed["potential_trace"])
    off_check = [u for u in range(12) if u not in (2, 5, 8)]
    assert (potentials[off_check] >= np.array(THRESHOLDS)).any()


def test_strict_applies_to_the_list():
    # At update 2 the membrane is 2^22 + 2 before the first bias of 2^22.
    attrs = dict(LISTED, initial_voltage=2**22, check_biases=[2**22, -1, 1], strict=True)
    chip, _ = listed_chip(attrs)
    with pytest.raises(OverflowError, match=r"^layer_0\[0\]: strict mode: membrane 8388610 "):
        run(chip, 3)
    # Inside 24 bits a strict neuron records its extremes on the list path too.
    chip, _ = listed_chip(dict(LISTED, strict=True))
    out = run(chip, 12, neuron_trace=True)
    assert out["potential_trace"] == LISTED_POTENTIALS
    assert out["neuron_trace"]["voltage_max"][-1] == [4194311]
    assert out["neuron_trace"]["input_max"][-1] == [1]


def test_an_empty_list_never_checks():
    chip, _ = listed_chip(dict(LISTED, check_ticks=[], check_biases=[]))
    out = run(chip, 12)
    assert out["potential_trace"] == [[min(u, 10)] for u in range(12)]
    assert spike_counts(out) == [0] * 12


def test_reset_restarts_the_list():
    chip, _ = listed_chip()
    first = full_payload(run(chip, 12))
    chip.reset()
    second = full_payload(run(chip, 12))
    assert first["potential_trace"] == second["potential_trace"] == LISTED_POTENTIALS
    # Every other output is equal once the step counter and the message ids of the chip, which
    # continue across a reset on either path, are moved back by the first run.
    sent = sum(not m["placeholder"] for row in first["message_trace"] for m in row)
    assert digest_of(rebased(second, 12, sent)) == digest_of(first)


@pytest.mark.parametrize("ticks", [[2, 2, 7], [3, 2, 7], [2, 7, 3]])
def test_a_tick_list_that_is_not_strictly_increasing_is_refused(ticks):
    with pytest.raises(ValueError, match="check_ticks must be strictly increasing"):
        listed_chip(dict(LISTED, check_ticks=ticks))


def test_a_negative_tick_is_refused():
    with pytest.raises(ValueError, match=r"check_ticks entry must be a finite integer in \[0, "):
        listed_chip(dict(LISTED, check_ticks=[-1, 3, 7]))


@pytest.mark.parametrize("bias", [2**23, -(2**23) - 1])
def test_a_bias_beyond_24_bits_is_refused_when_set(bias):
    network = sanafe.Network()
    neuron = network.create_neuron_group("layer_0", 1)[0]
    # The attribute is accepted by the network, and refused when the soma receives it.
    neuron.set_attributes(model_attributes=dict(LISTED, check_biases=[5, bias, 1]))
    with pytest.raises(ValueError, match="signed 24-bit check_biases entry"):
        listed_chip(dict(LISTED, check_biases=[5, bias, 1]))
    # Both edges of signed 24 bits are accepted.
    listed_chip(dict(LISTED, check_biases=[2**23 - 1, -(2**23), 0]))


@pytest.mark.parametrize("attribute", ["check_ticks", "check_biases"])
def test_a_list_attribute_that_is_not_a_list_is_refused(attribute):
    with pytest.raises(ValueError, match=f"{attribute} must be a list of integers"):
        listed_chip(dict(LISTED, **{attribute: 3}))


@pytest.mark.parametrize("field", list(WINDOW_FIELDS))
def test_a_window_attribute_is_refused_beside_the_list(field):
    message = f"check_ticks does not take {field}"
    # Set in one call. The attributes reach the soma in the order of their names.
    with pytest.raises(ValueError, match=message):
        listed_chip(dict(LISTED, **{field: WINDOW_FIELDS[field]}))
    # The window attribute set second, on the mapped neuron.
    chip, _ = listed_chip()
    with pytest.raises(ValueError, match=message):
        mapped(chip).set_attributes(model_attributes={field: WINDOW_FIELDS[field]})
    # The list set second, on the mapped neuron.
    chip, _ = listed_chip({"threshold": 4, field: WINDOW_FIELDS[field]})
    with pytest.raises(ValueError, match=message):
        mapped(chip).set_attributes(model_attributes=dict(check_ticks=TICKS, check_biases=BIASES))


def test_a_window_attribute_set_to_its_default_is_refused_beside_the_list():
    with pytest.raises(ValueError, match="check_ticks does not take window_start"):
        listed_chip(dict(LISTED, window_start=0))


def test_hold_input_is_refused_beside_the_list():
    with pytest.raises(ValueError, match="check_ticks does not take hold_input"):
        listed_chip(dict(LISTED, hold_input=1))
    chip, _ = listed_chip()
    with pytest.raises(ValueError, match="check_ticks does not take hold_input"):
        mapped(chip).set_attributes(model_attributes={"hold_input": True})
    chip, _ = listed_chip({"threshold": 4, "hold_input": 1})
    with pytest.raises(ValueError, match="check_ticks does not take hold_input"):
        mapped(chip).set_attributes(model_attributes=dict(check_ticks=TICKS, check_biases=BIASES))
    # Set to 0 it changes nothing.
    chip, _ = listed_chip(dict(LISTED, hold_input=0))
    assert run(chip, 12)["potential_trace"] == LISTED_POTENTIALS


def test_lists_of_unequal_length_are_refused_at_the_first_update():
    # The two lists may reach the soma in separate calls, so their lengths are compared when the
    # neuron first updates, and the load succeeds.
    chip, _ = listed_chip(dict(LISTED, check_biases=[5, -1]))
    with pytest.raises(ValueError, match="check_ticks has 3 entries and check_biases has 2"):
        run(chip, 1)
    chip, _ = listed_chip({k: v for k, v in LISTED.items() if k != "check_biases"})
    with pytest.raises(ValueError, match="check_ticks has 3 entries and check_biases has 0"):
        run(chip, 1)


def test_biases_without_ticks_are_refused_at_the_first_update():
    chip, _ = listed_chip(dict(threshold=4, check_biases=[5]))
    with pytest.raises(ValueError, match="check_biases requires check_ticks"):
        run(chip, 1)


def test_the_registry_lists_the_attributes():
    attributes = sanafe.model_attributes[GATED]
    assert "check_ticks" in attributes and "check_biases" in attributes
    for field in (*WINDOW_FIELDS, "hold_input"):
        assert field in attributes

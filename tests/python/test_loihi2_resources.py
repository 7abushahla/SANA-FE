"""The compiler's resource account of Loihi 2 in ``sanafe.loihi2_resources``.

These tests need no file of the Thesis repository. The YOLO-KP shapes are those of the notes of
ledger record ``lavadl2023yolokp-642e6ab`` (paragraph "Network"), and its weight bits are those of
the table "Weight bits per layer" of the note ``2026-11-18-loihi2-compiler-accounting.md``
(lines 42 to 53). Every printed value stated here carries the locator of its source. The tests
that parse the printed tables of the pinned notebooks are in ``test_loihi2_resources_printed.py``.
"""
import json

import numpy as np
import pytest

from sanafe.loihi2_resources import (
    TOOLCHAINS, Choices, ConvLayer, DenseLayer, InputLayer, account_layer, account_network,
    conv_words, core_range, dense_words, list_words, weight_bits)

YOLO = [ConvLayer(3, 16, 3, 224, 224, 6), ConvLayer(16, 32, 3, 112, 112, 6), ConvLayer(32, 64, 3, 56, 56, 5),
        ConvLayer(64, 128, 3, 28, 28, 5), ConvLayer(128, 256, 3, 28, 28, 5), ConvLayer(256, 256, 3, 14, 14, 4),
        ConvLayer(256, 512, 3, 14, 14, 5), ConvLayer(512, 256, 1, 14, 14, 5), ConvLayer(256, 512, 3, 14, 14, 5),
        ConvLayer(512, 48, 1, 14, 14, 6)]
# Printed in run.ipynb at 642e6ab, cell index 23, readout first. Read here from the notes of ledger record
# lavadl2023yolokp-642e6ab, paragraph "What the cell outputs hold", and reversed to input order.
YOLO_PRINTED_CORES = [224, 112, 56, 28, 56, 16, 32, 14, 32, 4]
YOLO_PRINTED_LABELS = [(8, 28, 16), (8, 14, 32), (4, 14, 64), (4, 7, 128), (4, 7, 128), (8, 7, 64), (8, 7, 64),
                       (2, 7, 256), (8, 7, 64), (4, 14, 48)]


def test_list_and_store_words():
    assert (list_words(64, 4), list_words(24, 6), list_words(1, 8)) == (5, 3, 1)
    assert conv_words(64, 3, 64, 4) == 2880 and conv_words(64, 3, 64, 4, extra_list_words=1) == 3456
    assert conv_words(64, 3, 64, 8, shortcut="identity") == 5248 and conv_words(128, 3, 128, 8, shortcut=64) == 20672
    assert dense_words(2560, 100, 3) == 61440 and dense_words(2560, 100, 4) == 66560


def test_weight_bits_follow_netx():
    assert [weight_bits(np.array(w)) for w in ([-20, 18], [-128, 127], [1, 3], [-3, -1])] == [5, 8, 2, 2]
    with pytest.raises(ValueError):
        weight_bits(np.zeros(4, dtype=int))


def test_the_detector_reproduces_every_printed_core_count():
    acc = [account_layer(layer, "2024") for layer in YOLO]
    assert [a.cores for a in acc] == YOLO_PRINTED_CORES and sum(a.cores for a in acc) == 574


def test_the_detector_slices_tie_with_the_printed_labels():
    for a, (w, h, c) in zip([account_layer(layer, "2024") for layer in YOLO], YOLO_PRINTED_LABELS):
        assert a.slice[2] == c and a.slice[0] * a.slice[1] == w * h
    assert account_layer(YOLO[0], "2024").slice == (1, 224, 16)          # the first tile found wins the tie


def test_the_detector_neuron_and_synapse_percentages():
    acc = [account_layer(layer, "2024") for layer in YOLO]
    assert [round(100 * a.slice_neurons() / 4095, 2) for a in acc] == [87.52] * 9 + [65.64]   # note line 154
    pct = [round(100 * a.words[0] / 16000, 2) for a in acc]
    assert (pct[4], pct[5], pct[7], pct[8]) == (79.2, 72.0, 67.2, 86.4)                       # note Q3, lines 113-115
    assert pct[9] == 16.0 and acc[9].words[0] + 512 * 1 * 1 == 3072      # printed 19.20 %, one word per list more, a miss


def test_the_dense_violation_lines_of_both_pilotnets():
    # pilotnet_snn and pilotnet_sdnn benchmark.ipynb at b9e3691, cells 15 and 13, print Violation ... allocation=61440
    # (66560 for the sigma-delta network), then allocation=12800, register 12000, Final max_ratio=6 then 1.
    # The second ratio, 2 against the printed Final max_ratio=1, is a known miss and stays pinned as one.
    lif, sdnn = account_layer(DenseLayer(2560, 100, 3), "2023"), account_layer(DenseLayer(2560, 100, 4), "2023")
    assert lif.ratio_steps == ((1, 61440, 6), (6, 12800, 2)) and sdnn.ratio_steps == ((1, 66560, 6), (6, 12800, 2))
    for a in (lif, sdnn):
        assert a.cores == 12 and a.neurons == (9,) * 11 + (1,) and a.words == (7680,) * 11 + (2560,)
        assert (a.mean_neurons(), a.mean_words()) == (8, 7253)
    assert TOOLCHAINS["2023"].capacity_words == 12000


def test_the_column_rule_refuses_a_column_over_the_ceiling_and_reports_a_kernel_over_the_capacity():
    a = account_layer(ConvLayer(16, 256, 3, 16, 16, 4), "2023")
    assert a.feasible is False and a.cores is None and "neuron ceiling" in a.reason
    b = account_layer(ConvLayer(512, 512, 3, 4, 4, 8), "2023")
    assert b.feasible is False and b.cores == 4 and b.words[0] == 299520 and "capacity" in b.reason


def test_the_tile_rule_halves_or_takes_any_channel_slice():
    a = account_layer(ConvLayer(512, 512, 3, 4, 4, 8), "2024")
    assert (a.slice, a.cores, a.words[0], a.slice_neurons()) == ((4, 4, 16), 32, 13824, 256)       # note line 171
    b = account_layer(ConvLayer(512, 512, 3, 4, 4, 8), "2024", Choices(channel_slices="any"))
    assert (b.slice, b.cores, b.neurons[-1], b.words[-1]) == ((4, 4, 22), 24, 96, 4608)
    c = account_layer(ConvLayer(512, 513, 3, 4, 4, 8), "2024")
    assert c.feasible is False and c.cores is None and "channel slice" in c.reason


def test_dense_rules_split_minimally_or_stop_at_one_neuron():
    assert account_layer(DenseLayer(8192, 10, 8), "2024").cores == 5                                # note line 167
    a = account_layer(DenseLayer(20000, 10, 8), "2023")
    assert a.feasible is False and "one neuron" in a.reason


def test_the_core_range_of_the_detector_matches_the_analysis_script():
    # Regression against nets2.py's algorithm, computed on 21 November. Not evidence.
    r = core_range(YOLO, "2024")
    assert [g["cores"] for g in r["grid"]] == [574, 621, 574, 655, 574, 622, 574, 586]
    assert (r["primary"], r["minimum"], r["maximum"], r["at_8191"], r["extra_list_word"]) == (574, 574, 655, 287, 574)


def test_unknown_names_are_refused():
    with pytest.raises(ValueError, match="2023"):
        account_layer(YOLO[0], "2025")
    with pytest.raises(ValueError, match="channel_slices"):
        Choices(channel_slices="third")
    with pytest.raises(ValueError, match="shortcut"):
        account_layer(ConvLayer(64, 64, 3, 32, 32, 8, shortcut="identity"), "2023")


def test_the_network_account_sums_feasible_layers_and_is_json_ready():
    layers = [InputLayer(3, 32, 32), ConvLayer(3, 64, 3, 32, 32, 8), DenseLayer(8192, 10, 8)]
    r = account_network(layers, "2024")
    assert (r["toolchain"], r["capacity_words"], r["feasible"]) == ("2024", 16000, True)
    assert r["cores"] == sum(layer["cores"] for layer in r["layers"]) == 1 + 32 + 5
    assert r["choices"] == {"capacity_words": None, "header_bits": 16, "channel_slices": "halve",
                            "extra_list_words": 0, "neurons_per_core": 4095}
    assert r["layers"][0]["words"] == [0] and r["layers"][1]["slice"] == [1, 32, 64]
    assert r["layers"][1]["slice_neurons"] == 2048 and r["layers"][2]["mean_words"] == 8192
    assert json.loads(json.dumps(r)) == r
    infeasible = account_network(layers + [ConvLayer(512, 513, 3, 4, 4, 8)], "2024")
    assert infeasible["feasible"] is False and infeasible["cores"] is None
    assert infeasible["layers"][-1]["mean_neurons"] is None
    over = account_network([ConvLayer(512, 512, 3, 4, 4, 8)], "2023")
    assert over["feasible"] is False and over["cores"] is None and over["layers"][0]["cores"] == 4
    assert account_network(layers, "2024", Choices(capacity_words=12000))["capacity_words"] == 12000

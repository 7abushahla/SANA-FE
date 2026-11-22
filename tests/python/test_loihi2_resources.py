"""The compiler's resource account of Loihi 2 in ``sanafe.loihi2_resources``.

These tests need no file of the Thesis repository. The YOLO-KP output maps are those of the notes
of ledger record ``lavadl2023yolokp-642e6ab`` (paragraph "Network"). Its input channels, kernel
sizes and weight bits are those of the table "Weight bits per layer" of the note
``2026-11-18-loihi2-compiler-accounting.md`` (lines 44 to 53), which marks the two 1x1 layers. The
shapes hold the 3,496,880 weights that the same paragraph of the record counts. Every printed value
stated here carries the locator of its source, and a value the account computes is marked as such.
The VGG-16 and ResNet-18 shapes are those of the analysis script ``nets2.py`` for the note's
networks on CIFAR-10 (note lines 166 and 167). The tests that parse the printed tables of the
pinned notebooks are in ``test_loihi2_resources_printed.py``.
"""
import json

import numpy as np
import pytest

from sanafe.loihi2_resources import (
    HEADER_BITS_ALLOWED, NEURONS_PER_CORE, NEURONS_PER_CORE_SENSITIVITY, TOOLCHAINS, Choices, ConvLayer,
    DenseLayer, InputLayer, account_layer, account_network, conv_words, core_range, dense_words, list_words,
    weight_bits)

YOLO = [ConvLayer(3, 16, 3, 224, 224, 6), ConvLayer(16, 32, 3, 112, 112, 6), ConvLayer(32, 64, 3, 56, 56, 5),
        ConvLayer(64, 128, 3, 28, 28, 5), ConvLayer(128, 256, 3, 28, 28, 5), ConvLayer(256, 256, 3, 14, 14, 4),
        ConvLayer(256, 512, 3, 14, 14, 5), ConvLayer(512, 256, 1, 14, 14, 5), ConvLayer(256, 512, 3, 14, 14, 5),
        ConvLayer(512, 48, 1, 14, 14, 6)]
# Printed in run.ipynb at 642e6ab, cell index 23, readout first. Read here from the notes of ledger record
# lavadl2023yolokp-642e6ab, paragraph "What the cell outputs hold", and reversed to input order.
YOLO_PRINTED_CORES = [224, 112, 56, 28, 56, 16, 32, 14, 32, 4]
YOLO_PRINTED_LABELS = [(8, 28, 16), (8, 14, 32), (4, 14, 64), (4, 7, 128), (4, 7, 128), (8, 7, 64), (8, 7, 64),
                       (2, 7, 256), (8, 7, 64), (4, 14, 48)]
CAPACITY_2024 = TOOLCHAINS["2024"].capacity_words
VGG16 = ([InputLayer(3, 32, 32)]
         + [ConvLayer(ci, co, 3, hw, hw, 8) for ci, co, hw in (
             (3, 64, 32), (64, 64, 32), (64, 128, 16), (128, 128, 16), (128, 256, 8), (256, 256, 8), (256, 256, 8),
             (256, 512, 4), (512, 512, 4), (512, 512, 4), (512, 512, 2), (512, 512, 2), (512, 512, 2))]
         + [DenseLayer(512, 10, 8)])
RESNET18 = ([InputLayer(3, 32, 32)]
            + [ConvLayer(ci, co, 3, hw, hw, 8, sc) for ci, co, hw, sc in (
                (3, 64, 32, None), (64, 64, 32, None), (64, 64, 32, "identity"), (64, 64, 32, None),
                (64, 64, 32, "identity"), (64, 128, 16, None), (128, 128, 16, 64), (128, 128, 16, None),
                (128, 128, 16, "identity"), (128, 256, 8, None), (256, 256, 8, 128), (256, 256, 8, None),
                (256, 256, 8, "identity"), (256, 512, 4, None), (512, 512, 4, 256), (512, 512, 4, None),
                (512, 512, 4, "identity"))]
            + [DenseLayer(8192, 10, 8)])


def test_list_and_store_words():
    assert (list_words(64, 4), list_words(24, 6), list_words(1, 8)) == (5, 3, 1)               # computed
    # 2880 is printed as the Synapses of Conv(16, 2, 64) in pilotnet_snn benchmark.ipynb at b9e3691, cell index 15.
    # 3456, 5248 and 20672 are computed.
    assert conv_words(64, 3, 64, 4) == 2880 and conv_words(64, 3, 64, 4, extra_list_words=1) == 3456
    assert conv_words(64, 3, 64, 8, shortcut="identity") == 5248 and conv_words(128, 3, 128, 8, shortcut=64) == 20672
    # The first allocations of the Violation lines of pilotnet_snn (cell index 15) and pilotnet_sdnn (cell index 13)
    # benchmark.ipynb at b9e3691.
    assert dense_words(2560, 100, 3) == 61440 and dense_words(2560, 100, 4) == 66560


def test_weight_bits_follow_netx():
    assert [weight_bits(np.array(w)) for w in ([-20, 18], [-128, 127], [1, 3], [-3, -1])] == [5, 8, 2, 2]
    with pytest.raises(ValueError):
        weight_bits(np.zeros(4, dtype=int))


def test_the_detector_reproduces_every_printed_core_count():
    # The weights of the network file, 3,496,880 in the notes of ledger record lavadl2023yolokp-642e6ab ("Network").
    assert sum(layer.cin * layer.cout * layer.kernel ** 2 for layer in YOLO) == 3496880
    acc = [account_layer(layer, "2024") for layer in YOLO]
    assert [a.cores for a in acc] == YOLO_PRINTED_CORES and sum(a.cores for a in acc) == 574


def test_the_detector_slices_tie_with_the_printed_labels():
    for a, (w, h, c) in zip([account_layer(layer, "2024") for layer in YOLO], YOLO_PRINTED_LABELS):
        assert a.slice[2] == c and a.slice[0] * a.slice[1] == w * h
    assert account_layer(YOLO[0], "2024").slice == (1, 224, 16)          # the first tile found wins the tie
    # The tie-break is the account's, not the compiler's. Only the first of ten slices equals the printed label in
    # width as well (note line 156).
    acc = [account_layer(layer, "2024") for layer in YOLO]
    assert sum(a.slice != label for a, label in zip(acc, YOLO_PRINTED_LABELS)) == 9


def test_the_detector_neuron_and_synapse_percentages():
    acc = [account_layer(layer, "2024") for layer in YOLO]
    assert [round(100 * a.slice_neurons() / NEURONS_PER_CORE, 2) for a in acc] == [87.52] * 9 + [65.64]  # note line 154
    pct = [round(100 * a.words[0] / CAPACITY_2024, 2) for a in acc]
    assert (pct[4], pct[5], pct[7], pct[8]) == (79.2, 72.0, 67.2, 86.4)                       # note Q3, lines 113-115
    # Printed 19.20 percent (note line 118), one word per list more than the account, a miss.
    assert pct[9] == 16.0 and acc[9].words[0] + 512 * 1 * 1 == 3072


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
    # The ratio rule counts the non-empty slices. Its last step sets k to 8 parts of 2 neurons, of which 5 hold any.
    b = account_layer(DenseLayer(8192, 10, 4), "2023", Choices(capacity_words=16000, header_bits=22))
    assert (2 * b.ratio_steps[-1][0], b.slice, b.cores, b.neurons) == (8, (2,), 5, (2,) * 5)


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


def test_the_width_limits_of_both_conv_rules():
    # Transcribed from account.py (inp_layer goes up to the width, conv_pilot up to twice the width) and from
    # account2.py (tiles up to twice the width). No printed row decides them. A map three columns wide shows them.
    conv, inp = ConvLayer(1, 8, 1, 1, 3, 8), InputLayer(8, 1, 3)
    a, b, c = account_layer(conv, "2023"), account_layer(inp, "2023"), account_layer(conv, "2024")
    assert (a.cores, a.slice, a.neurons) == (1, (4, 1, 8), (24,))
    assert (b.cores, b.slice, b.neurons) == (2, (2, 1, 8), (16, 8))
    assert (c.cores, c.slice, c.neurons) == (1, (4, 1, 8), (24,))


def test_both_dense_rules_split_by_the_neuron_ceiling():
    layer = DenseLayer(1, 10000, 1)                  # its lists fit one core, its neurons do not
    for toolchain in ("2023", "2024"):
        a = account_layer(layer, toolchain)
        assert a.cores == 3 and a.neurons == (3334, 3334, 3332) and max(a.words) <= TOOLCHAINS[toolchain].capacity_words
        wide = account_layer(layer, toolchain, Choices(neurons_per_core=NEURONS_PER_CORE_SENSITIVITY))
        assert wide.cores == 2 and wide.neurons == (5000, 5000)
    assert account_layer(layer, "2023").ratio_steps == ((1, 2032, 3),)


def test_the_core_range_marks_the_points_the_printed_rows_exclude():
    # The printed rows allow a header of 13 to 22 bits (note line 35) and the halving slice (note line 142).
    assert HEADER_BITS_ALLOWED == (13, 22)
    r = core_range(YOLO, "2024")
    for g in r["grid"]:
        assert g["allowed"] is (g["header_bits"] == 16 and g["channel_slices"] == "halve")
        assert (g["reason"] is None) is g["allowed"]
        assert ("header of 0 bits" in (g["reason"] or "")) is (g["header_bits"] == 0)
        assert ("'any'" in (g["reason"] or "")) is (g["channel_slices"] == "any")
    # The reasons. Under "any" the fifth and sixth rows of the detector take 98 and 21 cores against the printed
    # 56 and 16, and a header of 0 bits gives the fifth row 72.0 percent against the printed 79.2 (note line 113).
    assert [account_layer(YOLO[i], "2024", Choices(channel_slices="any")).cores for i in (4, 5)] == [98, 21]
    assert [YOLO_PRINTED_CORES[i] for i in (4, 5)] == [56, 16]
    assert round(100 * account_layer(YOLO[4], "2024", Choices(header_bits=0)).words[0] / CAPACITY_2024, 2) == 72.0
    assert (r["allowed_minimum"], r["allowed_maximum"]) == (574, 574)
    # Computed by the module's own rules on the shapes of nets2.py, and recomputed by review. Not evidence.
    # The full grid keeps the note's ranges, whose low ends lie on excluded points.
    for layers, expected in ((VGG16, (298, 237, 458, 298, 458)), (RESNET18, (374, 330, 478, 374, 478))):
        r = core_range(layers, "2024")
        assert (r["primary"], r["minimum"], r["maximum"], r["allowed_minimum"], r["allowed_maximum"]) == expected
        assert min(g["cores"] for g in r["grid"] if not g["allowed"]) == r["minimum"]

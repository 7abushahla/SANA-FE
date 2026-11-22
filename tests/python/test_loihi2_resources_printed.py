"""The compiler's resource account against the printed tables of the pinned notebooks and the ledger.

The "Per core distribution" tables of the PilotNet LIF and PilotNet SDNN benchmark notebooks of
lava-dl at commit b9e3691 (cell indices 15 and 13) are parsed by ``printed_partition`` of the
PilotNet LIF deployment, after each notebook is checked against its pinned sha256. Weight bits are
those of netx's rule applied to the weights of the two network files. The YOLO-KP total is read
from ledger record ``lavadl2023yolokp-642e6ab``. Four printed rows stand exactly one word per list
above the account (note ``2026-11-18-loihi2-compiler-accounting.md``, line 89). Three of them are
in these two tables and stay pinned as misses here. The fourth, the YOLO-KP head, is pinned in
``test_loihi2_resources.py``.
"""
import json
import sys

import h5py
import pytest
import yaml

from sanafe.loihi2_resources import ConvLayer, DenseLayer, InputLayer, account_layer, weight_bits

from test_loihi2_resources import YOLO
from thesis_tree import FACTS_DIR, LEDGER, PILOTNET, PILOTNET_SDNN, ROOT, SDNN_PINS

sys.path.insert(0, str(FACTS_DIR))
import printed_partition  # noqa: E402  (a module of the PilotNet LIF deployment folder)

pytestmark = pytest.mark.thesis
SDNN_NOTEBOOK = "data/calibration/lava-dl/tutorials/lava/lib/dl/netx/pilotnet_sdnn/benchmark.ipynb"
WEIGHT_LAYERS = (1, 2, 3, 4, 5, 7, 8, 9, 10)


def lif_table():
    notebook = json.loads((FACTS_DIR / "artifacts.json").read_text())["files"]["notebook"]
    return printed_partition.notebook_table(ROOT / notebook["path"], notebook["sha256"], cell=15)


def sdnn_table():
    files = json.loads(SDNN_PINS.read_text())["files"]
    pins = [entry for key, entry in files.items()
            if key.endswith("benchmark.ipynb") or entry["path"].endswith("benchmark.ipynb")]
    assert len(pins) == 1 and pins[0]["path"] == SDNN_NOTEBOOK
    return printed_partition.notebook_table(ROOT / SDNN_NOTEBOOK, pins[0]["sha256"], cell=13)


def _bits(net):
    with h5py.File(net, "r") as f:
        return [weight_bits(f["layer"][str(i)]["weight"][()]) for i in WEIGHT_LAYERS]


def lif_bits():
    return _bits(PILOTNET)


def sdnn_bits():
    return _bits(PILOTNET_SDNN)


def lif_layers(b):   # shapes of pilotnet_snn/network.net and the printed labels, (channels, height, width) of each output map
    return [InputLayer(3, 66, 200), ConvLayer(3, 24, 3, 32, 99, b[0]), ConvLayer(24, 36, 3, 15, 49, b[1]),
            ConvLayer(36, 48, 3, 7, 24, b[2]), ConvLayer(48, 64, 3, 4, 22, b[3]), ConvLayer(64, 64, 3, 2, 20, b[4]),
            DenseLayer(2560, 100, b[5]), DenseLayer(100, 50, b[6]), DenseLayer(50, 10, b[7]), DenseLayer(10, 1, b[8])]


LAYOUT = [{"kind": "input", "shape": (3, 66, 200), "fan_in": None}] + \
         [{"kind": "conv", "shape": s, "fan_in": None} for s in ((24, 32, 99), (36, 15, 49), (48, 7, 24), (64, 4, 22), (64, 2, 20))] + \
         [{"kind": "dense", "shape": (n,), "fan_in": f} for n, f in ((100, 2560), (50, 100), (10, 50), (1, 10))]


def check_table(table, layers, layout, misses):
    rows, acc = table["rows"], [account_layer(layer, "2023") for layer in layers]
    assert sum(a.cores for a in acc) == table["total_cores"]
    for k, (a, i) in enumerate(zip(acc, printed_partition.assign_rows(rows, layout))):
        r, layer = rows[i], layers[k]
        assert a.feasible and a.cores == r["cores"]
        if isinstance(layer, DenseLayer):
            assert (a.mean_neurons(), a.mean_words()) == (r["neurons"], r["synapses"])
        elif k in misses:                                   # one word per list above the account (note line 89)
            assert a.slice_neurons() == r["neurons"] and r["synapses"] - a.words[0] == layer.cin * layer.kernel ** 2
        else:
            assert a.slice_neurons() == r["neurons"] and a.words[0] == r["synapses"]


def test_the_typed_shapes_are_those_of_both_network_files():
    for net in (PILOTNET, PILOTNET_SDNN):
        with h5py.File(net, "r") as f:
            shapes = [tuple(int(x) for x in f["layer"][str(i)]["shape"][()]) for i in range(11) if i != 6]
            kernels = [f["layer"][str(i)]["weight"].shape for i in range(1, 6)]
            dense_in = [f["layer"][str(i)]["weight"].shape[-1] for i in range(7, 11)]
        for layer, shape in zip(lif_layers([0] * 9), shapes):
            if isinstance(layer, DenseLayer):
                assert shape[0] == layer.n_out
            else:
                assert shape == ((layer.channels, layer.height, layer.width) if isinstance(layer, InputLayer)
                                 else (layer.cout, layer.height, layer.width))
        convs = [layer for layer in lif_layers([0] * 9) if isinstance(layer, ConvLayer)]
        assert kernels == [(c.cout, c.cin, c.kernel, c.kernel) for c in convs]
        assert dense_in == [d.n_in for d in lif_layers([0] * 9) if isinstance(d, DenseLayer)]


def test_the_weight_bits_of_both_pilotnets_follow_netx():            # note, table "Weight bits per layer"
    assert lif_bits() == [5, 4, 4, 4, 4, 3, 4, 5, 6] and sdnn_bits() == [6, 5, 4, 5, 4, 4, 6, 5, 4]


def test_pilotnet_lif_equals_the_printed_table_with_two_misses():      # 74 cores, Conv(4, 15, 36) and Conv(8, 7, 48) missed
    check_table(lif_table(), lif_layers(lif_bits()), LAYOUT, misses={2, 3})


def test_the_sigma_delta_pilotnet_equals_the_printed_table_with_one_miss():   # 61 cores, input off chip, Conv(8, 7, 48) missed
    check_table(sdnn_table(), lif_layers(sdnn_bits())[1:], LAYOUT[1:], misses={2})


def test_the_detector_total_equals_the_ledger_record():
    record = yaml.safe_load((LEDGER / "lavadl2023yolokp-642e6ab.yaml").read_text())
    cores = {m["id"]: m["cores"] for m in record["measurements"]}["run-mAP-50"]
    assert sum(account_layer(layer, "2024").cores for layer in YOLO) == cores

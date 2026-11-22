"""The compiler's resource account of Loihi 2, neurons and synaptic memory per core.

What the account is
-------------------
The account states, as functions, how Intel's Loihi 2 compiler divides a layer over cores and how
much synaptic memory each core then holds. Its rules were derived from compiler logs published in
lava-dl notebooks and from the network files beside them. It is not Intel's compiler, which is not
open, and no network was compiled to obtain it. The derivation is the note
``00-Vault/04-Writing/2026-11-18-loihi2-compiler-accounting.md`` of the Thesis repository (``NOTE``).

Two toolchains
--------------
No single rule reproduces both published logs, so the account holds two named toolchains. The names
label the logs. They are not the release years of a compiler, and each is cited with the dates of
its logs.

* ``"2023"`` names the PilotNet logs of 10 January 2023, the PilotNet LIF and PilotNet SDNN
  benchmark notebooks of lava-dl at commit b9e3691 (cell indices 15 and 13). A convolution is cut
  into whole columns of full height with every channel on each core, and a dense layer is split by
  the compiler's ratio heuristic under a register limit of 12,000 words, which the Violation lines
  of both logs print (note lines 140 and 141).
* ``"2024"`` names the YOLO-KP logs first committed on 2 November 2023 at lava-dl commit 99ad0a2
  and identical at 0112132 (2 November 2023) and at 642e6ab (26 July 2024), cell index 23 of
  run.ipynb. A convolution halves its channel slice until the kernel fits 16,000 words and then
  takes the tile of a power-of-two width and a divisor of the height that needs the fewest cores.
  A dense layer takes the minimal split, since no log of this toolchain holds a dense layer. The
  capacity of 16,000 words is the smallest that makes all ten printed percentages of synaptic
  memory whole words per list (note lines 118 and 142). It is derived, not printed.

``PRIMARY_TOOLCHAIN`` is ``"2024"``, the later of the two logs.

The store
---------
Synaptic memory is counted in words of 64 bits. The width is an inference from the logs (note,
section Q1), which exclude 48 bits for the convolution rows and favor 64. A convolution stores one
list per input channel and kernel position, ``c`` weights long for the ``c`` output channels of a
core, with a header of ``HEADER_BITS`` per list (``list_words``, ``conv_words``). The kernel is
stored once per core. A dense core stores one list per input axon, with ``DENSE_EXTRA_BITS`` more
per synapse (``dense_words``). The weight bits of a layer are those of netx's
``optimize_weight_bits`` (``weight_bits``). netx passes no bit width for a convolution, so that
the compiler stores a convolution at these bits is an inference that fits the printed rows (note
line 55).

Known misses
------------
Four printed convolution rows stand exactly one word per list above the account. They are
Conv(4, 15, 36) of PilotNet LIF, Conv(8, 7, 48) of both PilotNets and the 1x1 head of YOLO-KP
(note line 89). No rule tested in the note fixes them without breaking other rows. The tests pin
them as misses. The second ratio of the dense split of both PilotNets, 2 against the printed
``Final max_ratio=1``, is a further known miss of the ratio heuristic. It does not change the
printed cores.

The grid and the range the logs allow
-------------------------------------
``core_range`` reports the cores over the sensitivity grid of the analysis script ``nets2.py``,
the capacities of the two toolchains by a header of 16 or 0 bits by the channel slices
``"halve"`` and ``"any"``. That grid reproduces the ranges of the note (237 to 458 cores for
VGG-16 and 330 to 478 for ResNet-18 on CIFAR-10). Two of its axes reach points outside what the
printed rows allow. The logs pin the header to 13 to 22 bits (note line 35,
``HEADER_BITS_ALLOWED``), and a header of 0 bits breaks both PilotNet tables and the YOLO-KP
percentages. The slice ``"any"`` gives the fifth and sixth YOLO-KP rows 98 and 21 cores against
the printed 56 and 16, while the halving slice reproduces all ten rows. The low ends of both
ranges lie on such points. Each grid entry therefore states whether the printed rows allow it and,
when they do not, the reason. ``allowed_minimum`` and ``allowed_maximum`` are taken over the
allowed feasible points, the halving slice and the 16-bit header at either capacity. The capacity
on a current compiler, 12,000 or 16,000 words, is the one choice of the grid that the note leaves
open (section Q6). Q6 also lists the header size, which the printed rows bound to the range
above. One extra word per list and a ceiling of 8,191 neurons are reported beside the range, each
at the primary choices. One extra word on every list bounds the four misses from above, and the
larger ceiling is the ``NEURONS_PER_CORE_SENSITIVITY`` below.

The neuron ceiling
------------------
A core holds at most ``NEURONS_PER_CORE`` = 4,095 neurons. The value is printed for LIF and
sigma-delta neurons. YOLO-KP prints 87.52 and 65.64 percent for slices of 3,584 and 2,688 neurons,
which only 4,095 gives (note line 154), and the column cuts of PilotNet need it (note lines 140
and 148). No source gives the ceiling for the soft-reset IF neuron of ANN-to-SNN conversion, so
4,095 is an assumption for that neuron. ``NEURONS_PER_CORE_SENSITIVITY`` = 8,191 is the limit of
8,192 neurons per core of Intel's technology brief less one, the same step that separates 4,095
from 4,096.

What this module does not change
--------------------------------
``sanafe/loihi2.py`` and its resource checks are unchanged and decide what they decided before.
This module is read by code that places a network over several chips. It counts no chips. The
number of chips a core count needs is left to the code that fills the chips.
"""
import math
from dataclasses import asdict, dataclass

import numpy as np

WORD_BITS = 64            # inferred from the convolution rows of both logs (note, section Q1)
HEADER_BITS = 16          # one header per list, about 13 to 22 bits fit the rows (note line 35)
DENSE_EXTRA_BITS = 12     # extra bits per dense synapse, every printed dense value (note line 87)
# Printed for LIF and sigma-delta neurons. YOLO-KP run.ipynb at 642e6ab, cell index 23, prints
# 87.52 and 65.64 percent for 3,584 and 2,688 neurons (note line 154). The PilotNet column cuts of
# benchmark.ipynb at b9e3691, cell index 15, need the same ceiling (note lines 140 and 148).
NEURONS_PER_CORE = 4095
# Intel's technology brief gives up to 8,192 neurons per core (INTEL_BRIEF of sanafe/loihi2.py,
# reference [1] of docs/loihi2-profile.md). The sensitivity is that limit less one.
NEURONS_PER_CORE_SENSITIVITY = 8191
# The header widths with which every printed row that is not a known miss is reproduced, the
# PilotNet tables, their Violation lines and the YOLO-KP cores and percentages (note line 35).
HEADER_BITS_ALLOWED = (13, 22)
CHANNEL_SLICES = ("halve", "any")
PRIMARY_TOOLCHAIN = "2024"
NOTE = "00-Vault/04-Writing/2026-11-18-loihi2-compiler-accounting.md"


@dataclass(frozen=True)
class Toolchain:
    """A compiler whose published logs the account reproduces."""
    name: str
    capacity_words: int
    conv_rule: str
    dense_rule: str
    evidence: str


TOOLCHAINS = {
    # 12,000 words is printed. pilotnet_snn and pilotnet_sdnn benchmark.ipynb at lava-dl b9e3691,
    # cell indices 15 and 13, "Violation ... reg_name='SynMem' ... registers[reg_name]=12000".
    "2023": Toolchain(
        "2023", 12000, "columns", "ratio",
        "The compiler logs of 10 January 2023 in the PilotNet LIF and PilotNet SDNN benchmark "
        "notebooks of lava-dl at commit b9e3691 (tutorials/lava/lib/dl/netx/pilotnet_snn/benchmark.ipynb, "
        "cell index 15, and pilotnet_sdnn/benchmark.ipynb, cell index 13), which print the register limit of 12000 words "
        "in their Violation lines, the column cuts and the dense split by max_ratio. Note lines 140 "
        "and 141."),
    # 16,000 words is derived, the smallest capacity that makes the ten printed percentages of
    # YOLO-KP run.ipynb at lava-dl 642e6ab, cell index 23, whole words per list (note line 118).
    "2024": Toolchain(
        "2024", 16000, "tiles", "minimal",
        "The compiler logs of the YOLO-KP notebooks, first committed on 2 November 2023 at lava-dl "
        "commit 99ad0a2 and identical at 0112132 (2 November 2023) and 642e6ab (26 July 2024) "
        "(tutorials/lava/lib/dl/netx/yolo_kp/run.ipynb, cell index 23, and run_eth.ipynb at "
        "642e6ab), whose per-core utilization tables give the tile cuts and the percentages from "
        "which the capacity of 16000 words is derived. Note lines 118 and 142."),
}


@dataclass(frozen=True)
class Choices:
    """The open choices of the account. ``capacity_words`` None takes the toolchain's capacity.
    ``extra_list_words`` adds words to every list of a convolution, the shortcut lists included."""
    capacity_words: int | None = None
    header_bits: int = HEADER_BITS
    channel_slices: str = "halve"
    extra_list_words: int = 0
    neurons_per_core: int = NEURONS_PER_CORE

    def __post_init__(self):
        if self.channel_slices not in CHANNEL_SLICES:
            raise ValueError(f"channel_slices must be one of {CHANNEL_SLICES}, not {self.channel_slices!r}")


@dataclass(frozen=True)
class InputLayer:
    """An input layer on the chip, of ``channels`` by ``height`` by ``width`` neurons."""
    channels: int
    height: int
    width: int


@dataclass(frozen=True)
class ConvLayer:
    """A convolution. ``height`` and ``width`` are those of the output map, ``bits`` the weight bits.
    ``shortcut`` is None, ``"identity"`` or the input channels of a projection stored on this layer."""
    cin: int
    cout: int
    kernel: int
    height: int
    width: int
    bits: int
    shortcut: str | int | None = None


@dataclass(frozen=True)
class DenseLayer:
    """A dense layer of ``n_in`` inputs and ``n_out`` neurons with ``bits`` weight bits."""
    n_in: int
    n_out: int
    bits: int


@dataclass(frozen=True)
class LayerAccount:
    """The cores of one layer. ``neurons`` and ``words`` hold one entry per core. ``slice`` is the
    rule's slice, (width, height, channels) for a map in Lava's order or (neurons,) for a dense
    layer. The tile rule allows a tile up to twice the map's width, and the column rule allows the
    same for a convolution and up to the width for an input layer. The slice may therefore be wider
    than the map, while ``neurons`` holds what each core holds. Under the tile rule the tile's
    shape is the account's tie-break, the first of the tiles with the fewest cores. It is not the
    compiler's tile. The printed label differs from it on 9 of the 10 YOLO-KP rows while the area
    and the channels agree (note line 156), so only the channels and the area of the slice are
    evidence. ``cores`` is None when no division exists. A column cut whose kernel exceeds the
    capacity keeps its cores and is marked infeasible."""
    kind: str
    rule: str
    cores: int | None
    neurons: tuple
    words: tuple
    slice: tuple | None
    feasible: bool
    reason: str | None
    ratio_steps: tuple = ()

    def slice_neurons(self) -> int:
        if self.slice is None:
            raise ValueError(f"the layer has no slice ({self.reason})")
        return math.prod(self.slice)

    def mean_neurons(self) -> int:
        if not self.cores:
            raise ValueError(f"the layer has no cores ({self.reason})")
        return sum(self.neurons) // self.cores

    def mean_words(self) -> int:
        if not self.cores:
            raise ValueError(f"the layer has no cores ({self.reason})")
        return sum(self.words) // self.cores

    def as_dict(self) -> dict:
        defined = self.cores is not None
        return {"kind": self.kind, "rule": self.rule, "cores": self.cores,
                "neurons": list(self.neurons), "words": list(self.words),
                "slice": None if self.slice is None else list(self.slice),
                "feasible": self.feasible, "reason": self.reason,
                "ratio_steps": [list(step) for step in self.ratio_steps],
                "slice_neurons": None if self.slice is None else self.slice_neurons(),
                "mean_neurons": self.mean_neurons() if defined else None,
                "mean_words": self.mean_words() if defined else None}


def list_words(c, bits, header_bits=HEADER_BITS) -> int:
    """Words of one list of ``c`` weights of ``bits`` bits and a header, ceil((c*b + h) / 64)."""
    return -(-(c * bits + header_bits) // WORD_BITS)


def conv_words(cin, kernel, c, bits, *, header_bits=HEADER_BITS, extra_list_words=0, shortcut=None) -> int:
    """Words of a convolution core holding ``c`` output channels. One list per input channel and
    kernel position, plus ``c`` lists of one weight for an identity shortcut, or one list of ``c``
    weights per input channel of a projection shortcut (``nets2.py``)."""
    per_list = list_words(c, bits, header_bits) + extra_list_words
    words = cin * kernel * kernel * per_list
    if shortcut is None:
        return words
    if shortcut == "identity":
        return words + c * (list_words(1, bits, header_bits) + extra_list_words)
    if isinstance(shortcut, (int, np.integer)) and not isinstance(shortcut, bool) and shortcut > 0:
        return words + int(shortcut) * per_list
    raise ValueError(f"shortcut must be None, 'identity' or a positive channel count, not {shortcut!r}")


def dense_words(n_in, n_core, bits, header_bits=HEADER_BITS) -> int:
    """Words of a dense core of ``n_core`` neurons, one list per input axon with ``bits`` plus
    ``DENSE_EXTRA_BITS`` per synapse, n_in * ceil((n*(b + 12) + h) / 64)."""
    return n_in * list_words(n_core, bits + DENSE_EXTRA_BITS, header_bits)


def weight_bits(weights) -> int:
    """Weight bits of a layer by netx's ``optimize_weight_bits`` (lava-dl b9e3691,
    ``src/lava/lib/dl/netx/utils.py`` lines 101 to 142). Raises ValueError on an all-zero array."""
    w = np.asarray(weights, dtype=np.float64)
    max_w, min_w = float(np.max(w)), float(np.min(w))
    if max_w == 0 and min_w == 0:
        raise ValueError("an all-zero weight array has no weight bits")
    if max_w < 0:
        signed, scale = 0, -256 / min_w
    elif min_w >= 0:
        signed, scale = 0, 255 / max_w
    else:
        signed = 1
        scale = min(127 / max_w if max_w > 0 else math.inf, -128 / min_w)
    scale_bits = math.floor(math.log2(scale)) + signed
    n = 8
    while n > 0 and np.sum(np.abs(w / 2 ** n - np.round(w / 2 ** n))) != 0:
        n -= 1
    n -= signed
    return int(8 - scale_bits - n)


def _map(layer):
    """(cin, kernel, channels, height, width, bits, shortcut, kind) of an input layer or convolution.
    An input layer is a convolution with no input channels and kernel 1, so it stores no words."""
    if isinstance(layer, InputLayer):
        return 0, 1, layer.channels, layer.height, layer.width, 0, None, "input"
    if isinstance(layer, ConvLayer):
        return (layer.cin, layer.kernel, layer.cout, layer.height, layer.width, layer.bits,
                layer.shortcut, "conv")
    raise TypeError(f"not an input layer or a convolution: {layer!r}")


def _infeasible(kind, rule, reason, steps=()):
    return LayerAccount(kind, rule, None, (), (), None, False, reason, tuple(steps))


def column_rule(layer, capacity, choices) -> LayerAccount:
    """Whole columns of full height with every channel on each core (toolchain "2023").

    Transcribed from ``conv_pilot`` and ``inp_layer`` of ``account.py``. It reproduces the six column
    counts of PilotNet LIF (note line 140). The number of columns is the largest power of two whose
    columns hold at most ``choices.neurons_per_core`` neurons, up to the width for an input layer and
    twice the width for a convolution. A shortcut has no form under this rule and raises ValueError."""
    cin, kernel, C, H, W, bits, shortcut, kind = _map(layer)
    if shortcut is not None:
        raise ValueError("the column rule of toolchain '2023' has no form for a shortcut, "
                         "account the layer under toolchain '2024'")
    N = choices.neurons_per_core
    if H * C > N:
        return _infeasible(kind, "columns", f"a single column of height {H} and {C} channels "
                                            f"exceeds the neuron ceiling of {N}")
    cols, limit = 1, (W if kind == "input" else 2 * W)
    while 2 * cols * H * C <= N and 2 * cols <= limit:
        cols *= 2
    cores = math.ceil(W / cols)
    neurons = (cols * H * C,) * (cores - 1) + ((W - cols * (cores - 1)) * H * C,)
    words = conv_words(cin, kernel, C, bits, header_bits=choices.header_bits,
                       extra_list_words=choices.extra_list_words)
    feasible = words <= capacity
    reason = None if feasible else (f"the kernel of every channel takes {words} words, over the "
                                    f"capacity of {capacity}")
    return LayerAccount(kind, "columns", cores, neurons, (words,) * cores, (cols, H, C), feasible, reason)


def tile_rule(layer, capacity, choices) -> LayerAccount:
    """Tiles of a channel slice, a power-of-two width and a divisor of the height (toolchain "2024").

    Transcribed from ``conv_tile`` of ``account2.py``, and of ``nets2.py`` for the slice ``"any"``
    and the shortcut. It reproduces the ten core counts of YOLO-KP (note line 142). The channel
    slice is halved from the output channels (``"halve"``) or is the largest that fits (``"any"``),
    so that its kernel fits ``capacity`` and its channels the neuron ceiling. The tile is the first
    of the fewest cores, widths ascending in the outer loop and heights in the inner one. Cores run
    column block outermost, then row block, then channel block, and the last block of each holds
    the remainder. A smaller last channel block stores the kernel of its own channels."""
    cin, kernel, C, H, W, bits, shortcut, kind = _map(layer)
    N = choices.neurons_per_core

    def words(c):
        return conv_words(cin, kernel, c, bits, header_bits=choices.header_bits,
                          extra_list_words=choices.extra_list_words, shortcut=shortcut)

    def fits(c):
        return words(c) <= capacity and c <= N

    reason = "no channel slice fits the capacity and the neuron ceiling"
    if choices.channel_slices == "halve":
        c = C
        while not fits(c):
            if c % 2 or c == 1:
                return _infeasible(kind, "tiles", reason)
            c //= 2
    else:
        c = next((c for c in range(C, 0, -1) if fits(c)), None)
        if c is None:
            return _infeasible(kind, "tiles", reason)
    area, best, w = N // c, None, 1
    divisors = [d for d in range(1, H + 1) if H % d == 0]
    while w <= 2048 and w <= 2 * W:      # widths 2**0 to 2**11, the range of account2.py and nets2.py
        for hh in divisors:
            if w * hh <= area:
                n = math.ceil(W / w) * (H // hh) * math.ceil(C / c)
                if best is None or n < best[0]:
                    best = (n, w, hh)
        w *= 2
    n, w, hh = best
    n_w, n_h, n_c = math.ceil(W / w), H // hh, math.ceil(C / c)
    neurons, store = [], []
    for i in range(n_w):
        width = w if i < n_w - 1 else W - w * (n_w - 1)
        for _ in range(n_h):
            for j in range(n_c):
                channels = c if j < n_c - 1 else C - c * (n_c - 1)
                neurons.append(width * hh * channels)
                store.append(words(channels))
    return LayerAccount(kind, "tiles", n, tuple(neurons), tuple(store), (w, hh, c), True, None)


def _dense_account(layer, n, choices, rule, steps=()):
    sizes = [min(n, layer.n_out - i * n) for i in range(math.ceil(layer.n_out / n))]
    store = [dense_words(layer.n_in, size, layer.bits, choices.header_bits) for size in sizes]
    return LayerAccount("dense", rule, len(sizes), tuple(sizes), tuple(store), (n,), True, None,
                        tuple(steps))


def dense_ratio_rule(layer, capacity, choices) -> LayerAccount:
    """The compiler's ratio heuristic for a dense layer (toolchain "2023").

    Transcribed from ``dense_heur`` of ``account.py`` (note lines 95 to 104 and 141). The layer is
    split into ``k`` parts. While a part's lists exceed ``capacity`` or its neurons the neuron
    ceiling, the ratio ``r`` of the excess is recorded and ``k`` becomes ``r`` the first time and
    doubles after that. ``ratio_steps`` holds (k, words, r) per step. On both PilotNets the words of
    the first two steps are the allocations of the printed Violation lines and the first ratio is the
    printed ``max_ratio`` of 6. The second ratio, 2 against the printed 1, is a known miss.

    Two additions to ``dense_heur`` make the rule total. The neuron ceiling enters both the stop and
    the ratio, and a part of one neuron whose lists exceed the capacity ends the rule as infeasible,
    where ``dense_heur`` would double ``k`` without end. The parts are full slices with the remainder
    on the last core, and the cores are the non-empty slices, while ``dense_heur`` returns the ``k``
    parts. The two agree on every printed layer. They differ elsewhere. ``DenseLayer(8192, 10, 4)``
    at 16,000 words and a 22-bit header takes 5 slices against 8 parts, and the dense layer of the
    note's ResNet-18, ``DenseLayer(8192, 10, 8)``, takes 5 against 6 at either capacity. No count of
    the note depends on the difference. That ResNet-18 has shortcuts, which the column rule refuses,
    and toolchain "2024" splits a dense layer by the minimal rule."""
    N, k, steps = choices.neurons_per_core, 1, []
    while True:
        n = math.ceil(layer.n_out / k)
        words = dense_words(layer.n_in, n, layer.bits, choices.header_bits)
        if words <= capacity and n <= N:
            return _dense_account(layer, n, choices, "ratio", steps)
        if n == 1:
            return _infeasible("dense", "ratio", "one neuron's list exceeds the capacity", steps)
        r = max(math.ceil(words / capacity), math.ceil(n / N))
        steps.append((k, words, r))
        k = r if k == 1 else 2 * k


def dense_minimal_rule(layer, capacity, choices) -> LayerAccount:
    """The fewest parts of a dense layer whose lists fit ``capacity`` (toolchain "2024").

    Transcribed from ``dense_min`` of ``account.py`` (note line 104 for the PilotNet comparison).
    The parts are full slices with the remainder on the last core."""
    for k in range(1, layer.n_out + 1):
        n = math.ceil(layer.n_out / k)
        if dense_words(layer.n_in, n, layer.bits, choices.header_bits) <= capacity \
                and n <= choices.neurons_per_core:
            return _dense_account(layer, n, choices, "minimal")
    return _infeasible("dense", "minimal", "one neuron's list exceeds the capacity")


_CONV_RULES = {"columns": column_rule, "tiles": tile_rule}
_DENSE_RULES = {"ratio": dense_ratio_rule, "minimal": dense_minimal_rule}


def _toolchain(name):
    if name not in TOOLCHAINS:
        raise ValueError(f"unknown toolchain {name!r}, the toolchains are "
                         f"{' and '.join(repr(t) for t in TOOLCHAINS)}")
    return TOOLCHAINS[name]


def _capacity(toolchain, choices):
    return toolchain.capacity_words if choices.capacity_words is None else choices.capacity_words


def account_layer(layer, toolchain=PRIMARY_TOOLCHAIN, choices=None) -> LayerAccount:
    """The cores of one layer under the rules of ``toolchain``. An unknown toolchain raises
    ValueError, as does a shortcut under the column rule."""
    tc = _toolchain(toolchain)
    choices = Choices() if choices is None else choices
    capacity = _capacity(tc, choices)
    if isinstance(layer, DenseLayer):
        return _DENSE_RULES[tc.dense_rule](layer, capacity, choices)
    return _CONV_RULES[tc.conv_rule](layer, capacity, choices)


def account_network(layers, toolchain=PRIMARY_TOOLCHAIN, choices=None) -> dict:
    """The account of every layer and the sum of their cores, None when a layer is infeasible."""
    tc = _toolchain(toolchain)
    choices = Choices() if choices is None else choices
    accounts = [account_layer(layer, toolchain, choices) for layer in layers]
    feasible = all(a.feasible for a in accounts)
    return {"toolchain": tc.name, "capacity_words": _capacity(tc, choices), "choices": asdict(choices),
            "layers": [a.as_dict() for a in accounts],
            "cores": sum(a.cores for a in accounts) if feasible else None, "feasible": feasible}


def _excluded(header_bits, channel_slices):
    """Why the printed rows exclude a point of the grid, or None when they allow it."""
    low, high = HEADER_BITS_ALLOWED
    reasons = []
    if not low <= header_bits <= high:
        reasons.append(f"a header of {header_bits} bits lies outside the {low} to {high} bits with which "
                       "the printed rows are reproduced")
    if channel_slices != "halve":
        reasons.append(f"the channel slice {channel_slices!r} contradicts the YOLO-KP rows, which the "
                       "halving slice reproduces")
    return " and ".join(reasons) or None


def core_range(layers, toolchain=PRIMARY_TOOLCHAIN) -> dict:
    """The cores at the primary choices and over the sensitivity grid of ``nets2.py``.

    The grid runs over the capacities of ``TOOLCHAINS`` (largest first), a header of
    ``HEADER_BITS`` or 0 bits and the channel slices of ``CHANNEL_SLICES``, in that nesting. Each
    entry states with ``allowed`` whether the printed rows allow its point, the halving slice and a
    header within ``HEADER_BITS_ALLOWED`` at either capacity, and with ``reason`` why not (None
    when allowed). The marking is the same under both toolchains, and under the column rule the
    slice has no effect. ``minimum`` and ``maximum`` are taken over the feasible grid points,
    ``allowed_minimum`` and ``allowed_maximum`` over the feasible allowed ones (None when there is
    none). The cores at a ceiling of ``NEURONS_PER_CORE_SENSITIVITY`` and with one extra word per
    list are reported beside the range, each at the primary choices."""
    _toolchain(toolchain)
    grid = []
    for capacity in sorted({t.capacity_words for t in TOOLCHAINS.values()}, reverse=True):
        for header in (HEADER_BITS, 0):
            for slices in CHANNEL_SLICES:
                choices = Choices(capacity_words=capacity, header_bits=header, channel_slices=slices)
                reason = _excluded(header, slices)
                grid.append({"capacity_words": capacity, "header_bits": header, "channel_slices": slices,
                             "cores": account_network(layers, toolchain, choices)["cores"],
                             "allowed": reason is None, "reason": reason})
    feasible = [g["cores"] for g in grid if g["cores"] is not None]
    allowed = [g["cores"] for g in grid if g["cores"] is not None and g["allowed"]]
    return {"primary": account_network(layers, toolchain)["cores"],
            "minimum": min(feasible) if feasible else None,
            "maximum": max(feasible) if feasible else None,
            "allowed_minimum": min(allowed) if allowed else None,
            "allowed_maximum": max(allowed) if allowed else None,
            "grid": grid,
            "at_8191": account_network(layers, toolchain,
                                       Choices(neurons_per_core=NEURONS_PER_CORE_SENSITIVITY))["cores"],
            "extra_list_word": account_network(layers, toolchain, Choices(extra_list_words=1))["cores"]}

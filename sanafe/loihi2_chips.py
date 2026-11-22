"""Architectures of several Loihi 2 chips in a row, built from the candidate's text, the barrier of
a step over several chips, the boundary links between chips, and the fill of chips in layer
order.

The architecture
----------------
An architecture of n chips is n copies of the candidate's 8 by 4 routers in a row, a mesh of 8n
by 4 routers with four cores per router. Tiles keep the candidate's address order, with tile
``id`` at router ``(id // height, id % height)``, so chip k holds tiles ``32k`` to ``32k + 31``
and the routers whose x lies in ``[8k, 8k + 7]``. The architecture attribute ``chip_width``
names the width of one chip in tiles, which places the boundary between chips. Cores are
created tile by tile and core by core within a tile, so core ids ascend with (chip, tile,
offset). A neuron's destination cores are ordered by core id, so its messages leave in that
order. Ascending core id is the simulator's convention, not an order Loihi documents.

``multichip_yaml`` generates the text of the architecture from the packaged candidate file,
which is read and never written, or from a text derived from it such as
``sanafe.lava_sdnn.sdnn_candidate_yaml()``. It rewrites the architecture name, the width and
the tile range, and inserts a line ``chip_width``. The text of several chips opens with one
comment line stating that it is n copies of one chip in a row, since the counts in the comments
of the candidate describe one chip. One chip returns the text unchanged, so it loads to the
candidate and carries the candidate's fingerprint. ``chips=False`` gives the flat mesh of the
same width without a chip width, a mesh with no boundary. A text that already holds a line
``chip_width`` is refused, since it is not the text of one chip. So is a text that already holds
the comment line of several chips, such as the flat mesh of ``chips=False``, which would
otherwise be widened twice.

The barrier
-----------
The barrier of a step is read from the sync table of the architecture. With no chip width, or
with every mapped core on one chip, it is the entry of the largest key not above the number of
mapped tiles, as on one chip. Over several chips it is the entry of the table's largest key,
the chip-wide barrier. No source gives the barrier of a step over several chips, so this value
is an assumption.

The boundary link
-----------------
Each boundary between two chips has one serial link per direction for the whole edge of the
chip. The architecture attribute ``latency_chip_crossing`` is the time in seconds that a message
holds such a link. The detailed timing model lets a message enter the first link of its route at
its send time after any blocking delay, wait until the link is free, hold it for the crossing
latency and pass every boundary of its route in order before its on-chip delay. A message that
waits stays in flight on its on-chip route. The links are free at the start of every step. A
link serves messages in the order the scheduler handles them and does not use idle gaps. A
message that reserves a later link on a route over several boundaries, or a blocked message
whose send time moved, can make a message handled after it wait behind it while the link sits
idle. This biases the modeled time upward. The simple timing model adds one crossing latency
per boundary to the network delay of a message and lasts a step at least as long as the busiest
link.

The crossing latency is the receive cost of the profile (``latency_message_in``) times a factor,
``crossing_seconds(factor)``, which ``multichip_yaml`` writes when given a factor. The band of the
factor, ``CROSSING_FACTOR_BAND``, is 7.5 to 30, with the sources of both ends in
``CROSSING_FACTOR_SOURCES``. The upper end is the ratio of on-chip to off-chip bandwidth of the
first Loihi, "roughly 30x lower bandwidth" (Davies et al., Proc. IEEE, 2021). The lower end is
that ratio divided by the "4x faster asynchronous chip-to-chip signaling" of Loihi 2, a figure
from circuit simulation (Intel, Taking Neuromorphic Computing to the Next Level with Loihi 2,
2021, page 3 and its footnote 3). Page 6 of the same brief states that the links between chips
are fewer and slower than the links on a chip. The lower end assumes that the on-chip link rate
of Loihi 2 equals that of Loihi 1. Both ends assume that a 32-bit message holds an on-chip link
for one receive cost (``latency_message_in``), so that a link slower by a factor holds it for
the factor times the receive cost. This assumption turns a ratio of bandwidths into a multiple
of the receive cost. An architecture without a crossing latency charges messages as the flat
mesh does, where a crossing is one on-chip hop, the lower bound on the cost of a crossing. The
barrier over several chips still applies to it. ``CROSSING_ENERGY`` states how the energy of a
crossing is charged, as the one east or west hop it is on the flat mesh, for which no source
gives a value. ``NO_CROSSING_SOURCE`` states that no source gives the cost of a message between
chips.

What is not modeled
-------------------
The two physical meshes of a chip and a three-dimensional arrangement of chips are not
modeled. An architecture without the attribute ``latency_chip_crossing`` charges a message
that crosses a boundary as a hop inside a chip. ``boundary_crossings`` lists the boundaries a
message's route crosses.

The chip fill
-------------
``chips_needed``, ``chip_order`` and ``fill_chips`` place groups of cores, such as the layers of
a network, in layer order. The order on one chip is tile by tile (``"packed"``) or one core of
every tile before the next core of any tile (``"spread"``), with the last core of every chip
(tile 31, core 3) kept free. That reservation is the exporter's convention and an assumption.
The groups take consecutive cores of the chips' orders joined in chip order, so a group may
straddle a boundary.
"""
from functools import lru_cache
from importlib.resources import files
import math
from numbers import Integral, Real
from pathlib import Path
import re
import tempfile

import sanafe

_NAME = re.compile(r"^  name: (\S+)$", re.MULTILINE)
_WIDTH = re.compile(r"^    width: (\d+)$", re.MULTILINE)
_HEIGHT = re.compile(r"^    height: (\d+)$", re.MULTILINE)
_TILES = re.compile(r"loihi_tile\[0\.\.(\d+)\]")
_CHIP_WIDTH = re.compile(r"^[ \t]*chip_width[ \t]*:", re.MULTILINE)
_RECEIVE = re.compile(r"latency_message_in: ([0-9.eE+-]+)")
_MODES = ("packed", "spread")
_NOTE = ("# This architecture is {n} copies of one chip in a row. The counts in the comments "
         "below describe one chip.\n")
_NOTE_LINE = re.compile("^" + r"\d+".join(re.escape(part)
                                          for part in _NOTE.rstrip("\n").split("{n}")) + "$",
                        re.MULTILINE)

CROSSING_FACTOR_BAND = (7.5, 30.0)
CROSSING_FACTOR_SOURCES = {
    30.0: ("The links between chips of the first Loihi have \"roughly 30x lower bandwidth\" than "
           "its links on a chip. Davies et al., Proc. IEEE, 2021."),
    7.5: ("30 divided by the \"4x faster asynchronous chip-to-chip signaling\" of Loihi 2, a "
          "figure from circuit simulation. Intel, Taking Neuromorphic Computing to the Next "
          "Level with Loihi 2, 2021, page 3 and its footnote 3. Page 6 states that the links "
          "between chips are fewer and slower than the links on a chip. The value assumes that "
          "the on-chip link rate of Loihi 2 equals that of Loihi 1."),
}
NO_CROSSING_SOURCE = "No source gives the cost of a message between chips."
CROSSING_ENERGY = ("A crossing is charged as the one east or west hop it is on the flat mesh. "
                   "No source gives its energy.")


def _integer(value, name, minimum):
    if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
        raise ValueError(f"{name} must be an integer of at least {minimum}, got {value!r}")
    return int(value)


def _factor(value):
    if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value) \
            or value <= 0:
        raise ValueError(f"factor must be a finite number above zero, got {value!r}")
    return float(value)


def _once(pattern, text, what):
    found = list(pattern.finditer(text))
    if len(found) != 1:
        raise ValueError(f"The {what} must match exactly once in the architecture text, "
                         f"found {len(found)}")
    return found[0]


def candidate_text():
    """The text of the packaged candidate architecture, ``sanafe/examples/loihi2.yaml``."""
    return (files("sanafe.examples") / "loihi2.yaml").read_text()


def crossing_seconds(factor, text=None):
    """The crossing latency in seconds, ``factor`` times the receive cost of ``text`` (the
    candidate's when ``None``).

    The receive cost is the value of every line ``latency_message_in: <value>`` of the text, and
    the values must all be equal. ``factor`` must be a finite number above zero. Either failure
    raises ``ValueError``.
    """
    factor = _factor(factor)
    text = candidate_text() if text is None else text
    values = {float(value) for value in _RECEIVE.findall(text)}
    if len(values) != 1:
        raise ValueError(f"The text must state one receive cost latency_message_in, found "
                         f"{len(values)} distinct values")
    return factor * values.pop()


def multichip_yaml(n_chips, factor=None, *, chips=True, text=None):
    """The text of an architecture of ``n_chips`` chips in a row.

    ``text`` is the text of one chip, the candidate's when ``None``. A text that already holds a
    line ``chip_width`` or the comment line of several chips raises ``ValueError``. One chip
    returns the text unchanged. Otherwise the architecture name gets the suffix ``_chips{n}``
    (``_flat{n}`` when ``chips`` is false), the width becomes ``n`` times the width, the tile
    range ``loihi_tile[0..k]`` covers ``n`` times the tiles, with ``chips`` the line
    ``chip_width: <width>`` is inserted after the height, and one comment line stating that the
    text is n copies of one chip is put first. Each of these lines must occur exactly once, and
    the tile range must hold ``width * height`` tiles, else ``ValueError``.

    With a ``factor`` the line ``latency_chip_crossing: <crossing_seconds(factor, text)>`` is
    inserted after the line ``chip_width`` and the name suffix becomes ``_chips{n}_x{factor:g}``.
    A factor needs a boundary, so with one chip or with ``chips`` false it raises
    ``ValueError``, as does a factor that is not a finite number above zero.
    """
    n = _integer(n_chips, "n_chips", 1)
    factor = None if factor is None else _factor(factor)
    text = candidate_text() if text is None else text
    if _CHIP_WIDTH.search(text):
        raise ValueError("The text already holds a line chip_width, so it is not the text of "
                         "one chip")
    if _NOTE_LINE.search(text):
        raise ValueError("The text already holds the comment line of several chips, so it is "
                         "not the text of one chip")
    if factor is not None and (n == 1 or not chips):
        raise ValueError("a crossing needs a boundary, which needs two chips or more with "
                         "chips=True")
    if n == 1:
        return text
    name = _once(_NAME, text, "architecture name")
    width_line = _once(_WIDTH, text, "width")
    height_line = _once(_HEIGHT, text, "height")
    tiles = _once(_TILES, text, "tile range")
    width, height, last = int(width_line[1]), int(height_line[1]), int(tiles[1])
    if last + 1 != width * height:
        raise ValueError(f"The tile range loihi_tile[0..{last}] does not hold the "
                         f"{width} x {height} tiles of the width and height")
    suffix = f"_chips{n}" if chips else f"_flat{n}"
    if factor is not None:
        suffix += f"_x{factor:g}"
    edits = [(name.end(1), name.end(1), suffix),
             (width_line.start(1), width_line.end(1), str(width * n)),
             (tiles.start(1), tiles.end(1), str((last + 1) * n - 1))]
    if chips:
        inserted = f"\n    chip_width: {width}"
        if factor is not None:
            inserted += f"\n    latency_chip_crossing: {crossing_seconds(factor, text)!r}"
        edits.append((height_line.end(), height_line.end(), inserted))
    for start, end, new in sorted(edits, reverse=True):
        text = text[:start] + new + text[end:]
    return _NOTE.format(n=n) + text


def load_loihi2_multichip(n_chips, factor=None, *, chips=True, text=None):
    """Load the architecture of ``multichip_yaml`` from a temporary file."""
    generated = multichip_yaml(n_chips, factor, chips=chips, text=text)
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "loihi2_multichip.yaml"
        path.write_text(generated)
        return sanafe.load_arch(str(path))


@lru_cache(maxsize=None)
def multichip_fingerprint(n_chips, factor=None, *, chips=True):
    """The architecture fingerprint of ``n_chips`` chips generated from the candidate, with the
    crossing latency of ``factor``. The cache is keyed by every argument, the factor included."""
    from sanafe.loihi2 import architecture_fingerprint

    return architecture_fingerprint(load_loihi2_multichip(n_chips, factor, chips=chips))


def chip_layout(arch):
    """The width and height of the mesh in tiles, the chip width (``None`` without one), the
    number of chips, the tiles per chip, the cores per tile and the latency of a crossing
    (0.0 when the architecture states none)."""
    conf = arch.configuration()
    width, height = conf["width"], conf["height"]
    chip_width = conf.get("chip_width")
    return dict(width=width, height=height, chip_width=chip_width,
                chips=1 if chip_width is None else width // chip_width,
                tiles_per_chip=(width if chip_width is None else chip_width) * height,
                cores_per_tile=conf["max_cores_per_tile"],
                latency_chip_crossing=float(conf.get("latency_chip_crossing", 0.0)))


def barrier_seconds(arch, mapped_tiles, mapped_chips):
    """The barrier of a step in seconds, by the rule of the simulator. Over several chips of an
    architecture with a chip width it is the entry of the sync table's largest key. Otherwise
    it is the entry of the largest key not above ``mapped_tiles``, or of the smallest key when
    every key is above it."""
    conf = arch.configuration()
    table = conf["sync_table"]
    if not table:
        raise ValueError("The sync table of the architecture is empty")
    if conf.get("chip_width") is not None and mapped_chips > 1:
        return table[max(table)]
    below = [key for key in table if key <= mapped_tiles]
    return table[max(below)] if below else table[min(table)]


def boundary_crossings(src_x, dest_x, chip_width):
    """The boundaries a message's route crosses from router column ``src_x`` to ``dest_x``, in
    the order it crosses them, as ``(boundary, direction)``. Boundary ``b`` lies between chips
    ``b`` and ``b + 1``. The chips lie in a row, so the crossings depend on x alone. A
    ``chip_width`` that is not an integer of at least 1 raises ``ValueError``."""
    chip_width = _integer(chip_width, "chip_width", 1)
    cs, cd = src_x // chip_width, dest_x // chip_width
    if cs < cd:
        return [(b, "east") for b in range(cs, cd)]
    if cs > cd:
        return [(b, "west") for b in range(cs - 1, cd - 1, -1)]
    return []


def chips_needed(cores, cores_per_chip):
    """The number of chips that hold ``cores`` cores at ``cores_per_chip`` cores per chip."""
    cores = _integer(cores, "cores", 0)
    cores_per_chip = _integer(cores_per_chip, "cores_per_chip", 1)
    return -(-cores // cores_per_chip)


@lru_cache(maxsize=None)
def _one_chip_order(mode):
    if mode not in _MODES:
        raise ValueError(f"placement mode {mode!r} is not 'packed' or 'spread'")
    from sanafe.loihi2 import load_loihi2_candidate

    layout = chip_layout(load_loihi2_candidate())
    tiles, per = layout["tiles_per_chip"], layout["cores_per_tile"]
    if mode == "packed":
        order = [(t, c) for t in range(tiles) for c in range(per)]
    else:
        order = [(t, c) for c in range(per) for t in range(tiles)]
    reserved = (tiles - 1, per - 1)
    return tiles, tuple(p for p in order if p != reserved)


def chip_order(n_chips, per_chip, mode="packed"):
    """Per chip, the first ``per_chip`` (tile, core) of the one-chip order of ``mode``, with
    tiles shifted by ``chip * tiles_per_chip``. A ``per_chip`` above the length of that order
    raises ``ValueError``."""
    tiles, order = _one_chip_order(mode)
    n_chips = _integer(n_chips, "n_chips", 1)
    per_chip = _integer(per_chip, "per_chip", 1)
    if per_chip > len(order):
        raise ValueError(f"per_chip {per_chip} is above the {len(order)} cores of one chip's "
                         f"order")
    return [[(t + chip * tiles, c) for t, c in order[:per_chip]] for chip in range(n_chips)]


def fill_chips(counts, per_chip, n_chips, mode="packed"):
    """The cores of each group of ``counts``, consecutive cores of the chips' orders joined in
    chip order, so a group may straddle a boundary. Groups that do not fit raise
    ``ValueError``."""
    cores = [place for chip in chip_order(n_chips, per_chip, mode) for place in chip]
    counts = [_integer(count, "a count of cores", 0) for count in counts]
    needed = sum(counts)
    if needed > len(cores):
        raise ValueError(f"needs {needed} cores, {n_chips} chips of {per_chip} cores hold "
                         f"{len(cores)}")
    groups, start = [], 0
    for count in counts:
        groups.append(cores[start:start + count])
        start += count
    return groups

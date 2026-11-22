"""Architectures of several Loihi 2 chips in a row, built from the candidate's text, the barrier of
a step over several chips, and the fill of chips in layer order.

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
the tile range, and inserts a line ``chip_width``. One chip returns the text unchanged, so
it loads to the candidate and carries the candidate's fingerprint. ``chips=False`` gives the
flat mesh of the same width without a chip width, a mesh with no boundary.

The barrier
-----------
The barrier of a step is read from the sync table of the architecture. With no chip width, or
with every mapped core on one chip, it is the entry of the largest key not above the number of
mapped tiles, as on one chip. Over several chips it is the entry of the table's largest key,
the chip-wide barrier. No source gives the barrier of a step over several chips, so this value
is an assumption.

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
from numbers import Integral
from pathlib import Path
import re
import tempfile

import sanafe

_NAME = re.compile(r"^  name: (\S+)$", re.MULTILINE)
_WIDTH = re.compile(r"^    width: (\d+)$", re.MULTILINE)
_HEIGHT = re.compile(r"^    height: (\d+)$", re.MULTILINE)
_TILES = re.compile(r"loihi_tile\[0\.\.(\d+)\]")
_MODES = ("packed", "spread")


def _integer(value, name, minimum):
    if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
        raise ValueError(f"{name} must be an integer of at least {minimum}, got {value!r}")
    return int(value)


def _once(pattern, text, what):
    found = list(pattern.finditer(text))
    if len(found) != 1:
        raise ValueError(f"The {what} must match exactly once in the architecture text, "
                         f"found {len(found)}")
    return found[0]


def candidate_text():
    """The text of the packaged candidate architecture, ``sanafe/examples/loihi2.yaml``."""
    return (files("sanafe.examples") / "loihi2.yaml").read_text()


def multichip_yaml(n_chips, *, chips=True, text=None):
    """The text of an architecture of ``n_chips`` chips in a row.

    ``text`` is the text of one chip, the candidate's when ``None``. One chip returns it
    unchanged. Otherwise the architecture name gets the suffix ``_chips{n}`` (``_flat{n}`` when
    ``chips`` is false), the width becomes ``n`` times the width, the tile range
    ``loihi_tile[0..k]`` covers ``n`` times the tiles, and with ``chips`` the line
    ``chip_width: <width>`` is inserted after the height. Each of these lines must occur exactly
    once, and the tile range must hold ``width * height`` tiles, else ``ValueError``.
    """
    n = _integer(n_chips, "n_chips", 1)
    text = candidate_text() if text is None else text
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
    edits = [(name.end(1), name.end(1), f"_chips{n}" if chips else f"_flat{n}"),
             (width_line.start(1), width_line.end(1), str(width * n)),
             (tiles.start(1), tiles.end(1), str((last + 1) * n - 1))]
    if chips:
        edits.append((height_line.end(), height_line.end(), f"\n    chip_width: {width}"))
    for start, end, new in sorted(edits, reverse=True):
        text = text[:start] + new + text[end:]
    return text


def load_loihi2_multichip(n_chips, *, chips=True, text=None):
    """Load the architecture of ``multichip_yaml`` from a temporary file."""
    generated = multichip_yaml(n_chips, chips=chips, text=text)
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "loihi2_multichip.yaml"
        path.write_text(generated)
        return sanafe.load_arch(str(path))


@lru_cache(maxsize=None)
def multichip_fingerprint(n_chips, *, chips=True):
    """The architecture fingerprint of ``n_chips`` chips generated from the candidate."""
    from sanafe.loihi2 import architecture_fingerprint

    return architecture_fingerprint(load_loihi2_multichip(n_chips, chips=chips))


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
    ``b`` and ``b + 1``. The chips lie in a row, so the crossings depend on x alone."""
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

"""Profile v2 of the Loihi 2 candidate, generated from the text of profile v1.

Profile v1 (``sanafe/loihi2.py``, ``arch/loihi2.yaml``) and every record made with it stay as
they are. Profile v2 is a text generated from the v1 text by substituting named attributes, so
that nothing of v1 is edited. Its coefficients come from public sources, one entry per
coefficient in ``COEFFICIENTS_V2`` with its value, unit, source, locator and status. A status is
one of ``STATUSES``. ``measured`` is a value read from a measurement a source shows, ``printed``
a value a source prints, ``derived`` a value computed from other values or implied by a source
that does not state it, ``fitted on a named source`` a value fitted on a deployment or a set of
rows that the locator names, and ``inherited`` a value of profile v1 kept unchanged, which v1
inherited from the fitted Loihi 1 (Nahuku) file. Entries are keyed by the attribute of the
profile where the coefficient is an attribute kept at its v1 value, and by a symbol otherwise.

The rate sets
-------------
``RATE_SETS`` holds the two sets of rates, built from the entries named in
``RATE_SET_COEFFICIENTS``. The Timcheck set is the neuron update, synaptic operation and 64-bit
synaptic memory read of Fig. 4 of Timcheck, Pierro and Shrestha, with the link of Fig. 4(d) and
the barrier their floors imply. The Davies set is the neuron update, synaptic operation and
minimum time step of slide 16 of Davies, NICE 2022, which gives no read time and no link, so
the set borrows both from Timcheck.

The text
--------
``profile_v2_text(setting, network)`` starts from ``candidate_text()`` and replaces, each line
exactly once per unit that carries it, the architecture name (suffix
``_v2_<rates>_<rule>_<form>_p<program>``), ``latency_process_spike`` of every synapse unit,
``latency_message_in`` of every axon-in unit, ``latency_access_neuron`` and
``latency_update_neuron`` of every soma unit, and the ``latency_sync`` table. A line that is not
found exactly once per unit raises ``ValueError``. Every other line is the v1 line. With c
weights of b bits per list, T_DO, T_SO and T_SMR of the rate set, the values are these.

- Per synapse (``latency_process_spike``): ``T_SO + (b / 64) T_SMR`` under the added form,
  ``(b / 64) T_SMR`` under the lower overlapped profile and ``max(T_SO, (b / 64) T_SMR)``
  under the upper one. The overlapped form is the maximum of the read work and the synaptic
  work of a message. Under the per-message rule the read work wins on lists of at most
  ``T_SMR / (T_SO - (b / 64) T_SMR)`` weights (120 at eight bits under the Timcheck rates, 53
  under the Davies rates), and on longer lists the form is a maximum, which the two profiles
  bracket but do not reproduce. There B is the bracket of the two profiles, never one value.
- Per message (``latency_message_in``): ``packet_bits / link_bps + (extra + rounding) T_SMR``,
  with ``extra`` 1 under the per-message read rule and 0 otherwise, and ``rounding`` the mean
  over messages of ``ceil(c b / 64) - c b / 64`` (``NetworkTerms.rounding``).
- Per neuron (``latency_access_neuron``): ``program T_DO``, plus ``T_SMR`` under the per-neuron
  read rule. ``latency_update_neuron`` is zero, so an idle neuron and an active one take the
  same time, one neuron update per mapped neuron per step, as Timcheck et al. measured.
- The barrier table keeps the keys of the v1 table and the shape of the fitted Loihi 1 table,
  scaled so that its largest entry equals the barrier of the rate set.

Energies, hop costs and message-out costs keep their v1 values. Every energy of a v2 record is
replaced after the run by the envelope, which a comment at the head of the text states. Values
are written with ``repr`` of the float. Each replaced line carries a comment marked ``v2`` with
its formula, and the comments of the v1 text below the header describe v1.

The named profiles
------------------
Estimator B under a reading other than the nominal one needs a run, so the settings it runs at
are named in ``NAMED_PROFILES``. ``nominal`` is the Timcheck rates, one extra read per message
and the upper overlapped profile, the reading closest to the compiler account. ``fast`` (Timcheck,
plain rule, lower overlapped profile) and ``slow`` (Davies, per-neuron rule, upper overlapped
profile, program twice the update time) are the two corners of B. ``added_sensitivity`` is the
nominal reading under the added form, and ``link_slow`` the nominal reading at the decimal link
bandwidth, both sensitivities outside the main band. The packet width and the link bandwidth
are those of the entries ``packet_bits``, ``link_bps`` and ``link_bps_decimal``. B maps nonzero
lists only, so a setting names no storage, and the nominal profile and the slow corner, which the
design states on full lists, run on nonzero lists.

``load_loihi2_v2(name, network, n_chips, crossing_factor)`` loads the text of the named setting
through ``sanafe.loihi2_chips.load_loihi2_multichip``. One chip loads the text unchanged. Over
several chips the crossing stays the factor times the link part of the receive cost,
``packet_bits / link_bps`` of the setting, as in v1, where the receive cost was the link part
alone. The v2 receive cost also carries the read term, so the builder is given the effective
factor ``crossing_factor * (packet_bits / link_bps) / latency_message_in``, and the name suffix
``_x<factor>`` that the builder writes is that effective factor, not the factor of the band. A
factor on one chip, which has no boundary, is not applied, as the v1 driver does. An unknown
name raises ``KeyError``, an invalid chip count or factor ``ValueError``.

The architecture name does not carry the packet width, the link bandwidth, the stored width or
the rounding, and two texts that differ only in a comment, such as 4-bit and 8-bit weights under
the upper overlapped profile, where a synapse costs T_SO at either width, load to one
fingerprint. A v2 profile is therefore identified by ``profile_identity``, which holds the name,
the version, the full setting, the network terms, the fingerprint of the loaded architecture
(``sanafe.loihi2.architecture_fingerprint``) and the crossing factor applied, never by the name
alone.
"""
from dataclasses import asdict, dataclass
import math
from numbers import Integral, Real
import re

import yaml

from sanafe.loihi2 import INTEL_BRIEF, LOIHI1_COSTS, RUNTIME_PAPER, architecture_fingerprint
from sanafe.loihi2_chips import (CROSSING_FACTOR_BAND, CROSSING_FACTOR_SOURCES, candidate_text,
                                 crossing_seconds, load_loihi2_multichip)

PROFILE_VERSION = 2
STATUSES = ("measured", "printed", "derived", "fitted on a named source", "inherited")
READ_RULES = ("plain", "per_message", "per_neuron")
FORMS = ("added", "overlapped_lower", "overlapped_upper")
PROGRAMS = (1.0, 2.0)
WORD_BITS = 64

DAVIES_2022 = ("M. Davies, \"New tools for a new era of neuromorphic computing,\" NICE 2022 keynote, "
               "https://flagship.kip.uni-heidelberg.de/jss/HBPm?m=displayPresentation&mEID=8950&mI=235")
TIMCHECK = ("J. Timcheck, A. Pierro, and S. B. Shrestha, \"A compute and communication runtime model "
            "for Loihi 2,\" arXiv:2601.10035v2, " + RUNTIME_PAPER)
KHACEF_2026 = ("L. Khacef et al., \"Privacy-preserving fall detection with Sony IMX636 and Intel "
               "Loihi 2,\" NICE 2026 slides, "
               "https://flagship.kip.uni-heidelberg.de/jss/HBPm?m=displayPresentation&mI=282&mEID=10192")
KHACEF_PAPER = ("L. Khacef et al., \"Privacy-preserving fall detection at the edge using Sony IMX636 "
                "event-based vision sensor and Intel Loihi 2 neuromorphic processor,\" arXiv:2511.22554 "
                "(NICE 2026), https://arxiv.org/abs/2511.22554")
READING_CHECK = "exa-results/loihi2-runtime-model-reading-check-2026-12-07.md"
REFRESH = "exa-results/loihi2-public-measurements-refresh-2026-12-07.md"
FIT_REPORT = "SANA-FE-thesis/calibration/fit/REPORT.md"
PILOTNET_FIT = ("PilotNet LIF of the lava-dl notebook, measured dynamic power (fit/REPORT.md), "
                "SANA-FE-thesis/calibration/envelope/results/pilotnet.json")


def _entry(value, unit, source, locator, status, **notes):
    if status not in STATUSES:
        raise ValueError(f"status {status!r} is not one of {STATUSES}")
    return dict(value=value, unit=unit, source=source, locator=locator, status=status, **notes)


def _inherited(value, unit, what):
    return _entry(value, unit, LOIHI1_COSTS,
                  f"{what} of arch/loihi.yaml, kept unchanged in arch/loihi2.yaml (profile v1)",
                  "inherited", reason="no public Loihi 2 datum gives this coefficient")


def _residual_on_reads(value, storage, rule):
    return _entry(value, "J per 64-bit read", PILOTNET_FIT,
                  f"energy_fit.fit['printed_residual_on_reads|{storage}|{rule}'] of pilotnet.json, "
                  f"the residual per step over the reads per step under {storage} storage and the "
                  f"{rule} read rule", "fitted on a named source")


COEFFICIENTS_V2 = {
    # Time, the Timcheck rate set.
    "t_do_timcheck": _entry(
        6.27e-9, "s per neuron update", TIMCHECK,
        f"Fig. 4(a), implied DendOp time on a linear axis, 6.23 to 6.27 ns ({READING_CHECK}, "
        f"Sections 3.2 and 6)", "measured"),
    "t_so_timcheck": _entry(
        0.612e-9, "s per synaptic operation", TIMCHECK,
        f"Fig. 4(b), implied SynOp time, and the roofline peak of Fig. 5(b), measured on dense "
        f"1-bit weights ({READING_CHECK}, Sections 3.2 and 6)", "measured"),
    "t_smr": _entry(
        4.59e-9, "s per 64-bit read of synaptic memory", TIMCHECK,
        f"Fig. 4(c), dashed line at 4.594 ns, with one read per 64-bit word from its x axis "
        f"N(N/8 + 1) ({READING_CHECK}, Sections 3.2 and 6). Davies 2022 gives no read time, so "
        f"the Davies set borrows this one", "measured"),
    "link_bps": _entry(
        9.05e9, "bit/s", TIMCHECK,
        f"Fig. 4(d), 1.053 GiB/s, the binary unit fixed by the Fig. 6 predictions, which are "
        f"whole 1,024-byte quanta only at 9.05e9 bit/s ({READING_CHECK}, Sections 4.2 and 6). "
        f"Davies 2022 gives no link, so the Davies set borrows this one", "measured"),
    "packet_bits": _entry(
        32, "bit per message", TIMCHECK,
        f"Fig. 4(d), M = 1 points, which need at least 26 bits per message, and Fig. 6, whose "
        f"predictions are whole quanta only with 32-bit messages at 9.05e9 bit/s "
        f"({READING_CHECK}, Sections 3.2, 4.2 and 6)", "derived"),
    "barrier_timcheck": _entry(
        1.15e-6, "s per step", TIMCHECK,
        f"implied by the floors 1.138, 1.146 and 1.147 us of Fig. 4(a) to (c), not stated by the "
        f"paper ({READING_CHECK}, Section 6)", "derived"),
    # Time, the Davies rate set.
    "t_do_davies": _entry(
        4.4e-9, "s per neuron update", DAVIES_2022,
        f"slide 16, chip measurements, \"Neuron updates time (ns) 9.6 4.4\" (Loihi 1, Loihi 2) "
        f"({REFRESH}, C1, and {READING_CHECK}, Section 8)", "printed"),
    "t_so_davies": _entry(
        0.66e-9, "s per synaptic operation", DAVIES_2022,
        f"slide 16, \"Synaptic Op time (ns) 4.0 0.66\" (Loihi 1, Loihi 2) ({REFRESH}, C1, and "
        f"{READING_CHECK}, Section 8)", "printed"),
    "barrier_davies": _entry(
        0.19e-6, "s per step", DAVIES_2022,
        f"slide 16, \"Minimum timestep (us) 1.57 0.19\" (Loihi 1, Loihi 2) ({REFRESH}, C1, and "
        f"{READING_CHECK}, Section 8)", "printed"),
    # Time, the sensitivities of the link and the barrier table.
    "link_bps_decimal": _entry(
        8.42e9, "bit/s", TIMCHECK,
        f"Fig. 4(d), 1.053 GB/s, the decimal reading of the same value, a sensitivity "
        f"({READING_CHECK}, Section 4.2)", "derived"),
    "packet_bits_min": _entry(
        26, "bit per message", TIMCHECK,
        f"Fig. 4(d), the least width its M = 1 points allow, a sensitivity ({READING_CHECK}, "
        f"Section 3.2)", "derived"),
    "receive_cost": _entry(
        3.536e-9, "s per message", TIMCHECK,
        "latency_message_in of profile v1, one 32-bit message at 9.05e9 bit/s. In v2 it is the "
        "link part of the receive cost, to which the read term is added", "derived"),
    "sync_table_shape": _entry(
        {1: 0.6e-6, 2: 1.0e-6, 4: 1.4e-6, 29: 1.8e-6}, "s per step, by mapped tiles", LOIHI1_COSTS,
        "latency_sync of arch/loihi.yaml, the fitted Loihi 1 table, whose shape v2 keeps and "
        "scales to the barrier of the rate set (profile v1 scales it by 1/9)", "inherited"),
    "latency_spike_out": _entry(
        3.0e-9, "s per spike", INTEL_BRIEF,
        "fitted Loihi 1 value of arch/loihi.yaml, 30 ns, over the 10x spike generation of "
        "\"Faster circuit speeds\" and footnote 2, kept from profile v1", "derived"),
    "latency_message_out": _inherited(5.1e-9, "s per message", "latency_message_out"),
    "latency_north_hop": _inherited(6.5e-9, "s per hop", "latency_north_hop"),
    "latency_south_hop": _inherited(6.5e-9, "s per hop", "latency_south_hop"),
    "latency_east_hop": _inherited(4.1e-9, "s per hop", "latency_east_hop"),
    "latency_west_hop": _inherited(4.1e-9, "s per hop", "latency_west_hop"),
    "latency_update": _inherited(0.0, "s per dendrite update", "latency_update of the dendrite"),
    "link_buffer_size": _inherited(16, "messages", "link_buffer_size"),
    # Crossing between chips, the band of sanafe.loihi2_chips.
    "crossing_factor_high": _entry(
        CROSSING_FACTOR_BAND[1], "times the receive cost",
        "Davies et al., Proc. IEEE, 2021", CROSSING_FACTOR_SOURCES[CROSSING_FACTOR_BAND[1]],
        "printed"),
    "crossing_factor_low": _entry(
        CROSSING_FACTOR_BAND[0], "times the receive cost", INTEL_BRIEF,
        CROSSING_FACTOR_SOURCES[CROSSING_FACTOR_BAND[0]], "derived"),
    # Energy kept in the text at the v1 values, replaced after the run by the envelope.
    "energy_access_neuron": _inherited(51.2e-12, "J per neuron access", "energy_access_neuron"),
    "energy_update_neuron": _inherited(21.6e-12, "J per neuron update", "energy_update_neuron"),
    "energy_spike_out": _inherited(69.3e-12, "J per spike", "energy_spike_out"),
    "energy_process_spike": _inherited(35.5e-12, "J per synaptic operation",
                                       "energy_process_spike"),
    "energy_message_in": _inherited(0.0, "J per message", "energy_message_in"),
    "energy_message_out": _inherited(111.0e-12, "J per message", "energy_message_out"),
    "energy_north_hop": _inherited(4.2e-12, "J per hop", "energy_north_hop"),
    "energy_south_hop": _inherited(4.2e-12, "J per hop", "energy_south_hop"),
    "energy_east_hop": _inherited(3.0e-12, "J per hop", "energy_east_hop"),
    "energy_west_hop": _inherited(3.0e-12, "J per hop", "energy_west_hop"),
    "energy_update": _inherited(0.0, "J per dendrite update", "energy_update of the dendrite"),
    # Energy of the envelope, applied after the run.
    "energy_update_printed": _entry(
        56e-12, "J per neuron update", DAVIES_2022,
        f"slide 16, chip measurements, neuron update energy 70 pJ on Loihi 1 and 56 pJ on Loihi 2, "
        f"early silicon whose revision the slide does not state ({REFRESH}, C1)", "printed"),
    "energy_synop_printed": _entry(
        7.8e-12, "J per synaptic operation", DAVIES_2022,
        f"slide 16, chip measurements, synaptic operation energy 21 pJ on Loihi 1 and 7.8 pJ on "
        f"Loihi 2 ({REFRESH}, C1). Khacef et al. print 8 to "
        f"12 pJ (\"8-12 pW/(SynOp/s)\", slide 21, {REFRESH}, C2), which agrees", "printed",
        corroborated_by=KHACEF_2026),
    "energy_scale_high": _entry(
        0.6822, "times the inherited energies", PILOTNET_FIT,
        f"{FIT_REPORT}, \"Dynamic energy, anchored on one deployment\", the printed partition, "
        f"the scale for counts in Lava's neuron order", "fitted on a named source"),
    "energy_scale_low": _entry(
        0.4910, "times the inherited energies", PILOTNET_FIT,
        f"{FIT_REPORT}, \"Dynamic energy, anchored on one deployment\", the builder partition, "
        f"reported beside the envelope", "fitted on a named source"),
    "residual_energy_per_step": _entry(
        3.40092781187501e-05, "J per step", PILOTNET_FIT,
        "energy_fit.basis.residual_j of pilotnet.json, the anchored dynamic energy per step less "
        "the printed and inherited energies of the recorded counts", "fitted on a named source"),
    "residual_on_synop": _entry(
        14.98397262194746e-12, "J per synaptic operation", PILOTNET_FIT,
        "energy_fit.fit.synop of pilotnet.json, the residual per step over the synaptic "
        "operations per step", "fitted on a named source"),
    "residual_on_message": _entry(
        878.0680831871657e-12, "J per message", PILOTNET_FIT,
        "energy_fit.fit.message of pilotnet.json, the residual per step over the messages per "
        "step", "fitted on a named source"),
    "residual_on_reads_nonzero_plain": _residual_on_reads(113.39608217139302e-12, "nonzero", "plain"),
    "residual_on_reads_nonzero_per_message": _residual_on_reads(100.42670627148742e-12, "nonzero",
                                                                "per_message"),
    "residual_on_reads_nonzero_per_neuron": _residual_on_reads(74.1872542484818e-12, "nonzero",
                                                               "per_neuron"),
    "residual_on_reads_expanded_plain": _residual_on_reads(89.85503762644004e-12, "expanded", "plain"),
    "residual_on_reads_expanded_per_message": _residual_on_reads(81.46689789068802e-12, "expanded",
                                                                 "per_message"),
    "residual_on_reads_expanded_per_neuron": _residual_on_reads(63.33204801633913e-12, "expanded",
                                                                "per_neuron"),
    # Static power, two conventions never mixed in one table.
    "static_power_per_chip": _entry(
        0.174, "W per chip", "the chip-scope static power rows of the calibration ledger, 4 "
        "sources in 3 groups (SANA-FE-thesis/calibration/ledger, fit/static_power.py)",
        f"{FIT_REPORT}, \"Static power\", per-chip constant, group weighting of 9 chip-scope rows, "
        f"held-out error 44.6 percent", "fitted on a named source"),
    "static_power_per_core": _entry(
        0.847e-3, "W per used core", KHACEF_PAPER,
        f"Table II (Section IV-C), Static column, the rows at 61, 80 and 99 cores (Kapoho Point, "
        f"N3C1), held as the core-scope rows of ledger record khacef2026falldetection-v3 and fitted "
        f"in {FIT_REPORT}, \"Static power\", per-core coefficient, with no held-out error possible "
        f"({REFRESH}, D3)", "fitted on a named source"),
}

RATE_SET_COEFFICIENTS = {
    "timcheck": dict(t_do="t_do_timcheck", t_so="t_so_timcheck", t_smr="t_smr", link_bps="link_bps",
                     packet_bits="packet_bits", barrier="barrier_timcheck"),
    "davies": dict(t_do="t_do_davies", t_so="t_so_davies", t_smr="t_smr", link_bps="link_bps",
                   packet_bits="packet_bits", barrier="barrier_davies"),
}
RATE_SETS = {rates: {field: COEFFICIENTS_V2[name]["value"] for field, name in entries.items()}
             for rates, entries in RATE_SET_COEFFICIENTS.items()}

# The attributes v2 replaces, with the entries each is built from (beside the setting's rate set).
REPLACED = {
    "latency_process_spike": ("t_so_timcheck", "t_so_davies", "t_smr"),
    "latency_message_in": ("packet_bits", "link_bps", "t_smr"),
    "latency_access_neuron": ("t_do_timcheck", "t_do_davies", "t_smr"),
    "latency_update_neuron": (),
    "latency_sync": ("sync_table_shape", "barrier_timcheck", "barrier_davies"),
}
_UNIT_OF = {"latency_process_spike": "synapse", "latency_message_in": "axon_in",
            "latency_access_neuron": "soma", "latency_update_neuron": "soma"}

HEADER_END = "# End of the v2 header. The comments below describe profile v1, except the lines marked v2."

_NAME = re.compile(r"^  name: (\S+)$", re.MULTILINE)
_SYNC = re.compile(r"^([ \t]*latency_sync:[ \t]*)\{([^}\n]*)\}([^\n]*)$", re.MULTILINE)


def _attribute(key):
    return re.compile(r"^([ \t]*" + re.escape(key) + r":[ \t]*)([-+0-9.eE]+)([^\n]*)$", re.MULTILINE)


def _real(value, name, *, allow_zero=False):
    if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value) \
            or value < 0 or (value == 0 and not allow_zero):
        bound = "of at least zero" if allow_zero else "above zero"
        raise ValueError(f"{name} must be a finite number {bound}, got {value!r}")
    return float(value)


def _integer(value, name, minimum, maximum=None):
    if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum \
            or (maximum is not None and value > maximum):
        bound = f"from {minimum} to {maximum}" if maximum is not None else f"of at least {minimum}"
        raise ValueError(f"{name} must be an integer {bound}, got {value!r}")
    return int(value)


@dataclass(frozen=True)
class Setting:
    """One reading of the open quantities that a v2 profile fixes before a run: the rate set
    (``RATE_SETS``), the read rule (``READ_RULES``), the read form (``FORMS``), the neuron
    program as a multiple of the update time (``PROGRAMS``), and the packet width and link
    bandwidth, which the link axis varies jointly. Anything else raises ``ValueError``."""
    rates: str
    read_rule: str
    form: str
    program: float
    packet_bits: int
    link_bps: float

    def __post_init__(self):
        if self.rates not in RATE_SETS:
            raise ValueError(f"rates {self.rates!r} is not one of {tuple(RATE_SETS)}")
        if self.read_rule not in READ_RULES:
            raise ValueError(f"read_rule {self.read_rule!r} is not one of {READ_RULES}")
        if self.form not in FORMS:
            raise ValueError(f"form {self.form!r} is not one of {FORMS}")
        program = _real(self.program, "program")
        if program not in PROGRAMS:
            raise ValueError(f"program {self.program!r} is not one of {PROGRAMS}")
        object.__setattr__(self, "program", program)
        object.__setattr__(self, "packet_bits", _integer(self.packet_bits, "packet_bits", 1))
        object.__setattr__(self, "link_bps", _real(self.link_bps, "link_bps"))


@dataclass(frozen=True)
class NetworkTerms:
    """The terms of a network that a v2 profile needs: ``bits``, the stored weight width, and
    ``rounding``, the mean over messages of ``ceil(c b / 64) - c b / 64``, in [0, 1)."""
    bits: int
    rounding: float

    def __post_init__(self):
        object.__setattr__(self, "bits", _integer(self.bits, "bits", 1, WORD_BITS))
        rounding = _real(self.rounding, "rounding", allow_zero=True)
        if rounding >= 1.0:
            raise ValueError(f"rounding must lie in [0, 1), got {self.rounding!r}")
        object.__setattr__(self, "rounding", rounding)


def sync_table(text):
    """The barrier table of the one uncommented ``latency_sync: { ... }`` line of ``text``, as
    ``{tiles: seconds}``. No such line, or several, raises ``ValueError``."""
    found = list(_SYNC.finditer(text))
    if len(found) != 1:
        raise ValueError(f"The latency_sync table must occur exactly once in the text, found "
                         f"{len(found)}")
    table = {}
    for item in found[0][2].split(","):
        key, _, seconds = item.partition(":")
        table[int(key)] = float(seconds)
    return table


def _units(text):
    """The number of units of each kind that the text declares, over every tile and core entry."""
    try:
        architecture = yaml.safe_load(text)["architecture"]
        counts = {"soma": 0, "synapse": 0, "axon_in": 0}
        for tile in architecture["tile"]:
            for core in tile["core"]:
                for kind in counts:
                    counts[kind] += len(core.get(kind) or [])
    except (yaml.YAMLError, KeyError, TypeError) as error:
        raise ValueError(f"The text is not an architecture of tiles and cores: {error}") from error
    return counts, architecture


def _values(setting, network):
    r = RATE_SETS[setting.rates]
    word = network.bits / WORD_BITS
    read = word * r["t_smr"]
    if setting.form == "added":
        synapse, synapse_note = r["t_so"] + read, f"T_SO + ({network.bits} / 64) T_SMR, added form"
    elif setting.form == "overlapped_lower":
        synapse, synapse_note = read, f"({network.bits} / 64) T_SMR, overlapped form, lower profile"
    else:
        synapse = max(r["t_so"], read)
        synapse_note = f"max(T_SO, ({network.bits} / 64) T_SMR), overlapped form, upper profile"
    extra = 1 if setting.read_rule == "per_message" else 0
    message = setting.packet_bits / setting.link_bps + (extra + network.rounding) * r["t_smr"]
    message_note = (f"{setting.packet_bits} / {setting.link_bps:g} + ({extra} + {network.rounding!r}) "
                    f"T_SMR, read rule {setting.read_rule}")
    access = setting.program * r["t_do"] + (r["t_smr"] if setting.read_rule == "per_neuron" else 0.0)
    access_note = f"{setting.program:g} T_DO" + (" + T_SMR, read rule per_neuron"
                                                 if setting.read_rule == "per_neuron" else "")
    rates = f", rates {setting.rates}"
    return {
        "latency_process_spike": (synapse, synapse_note + rates),
        "latency_message_in": (message, message_note + rates),
        "latency_access_neuron": (access, access_note + rates),
        "latency_update_neuron": (0.0, "zero, the update time is in the access, so idle and active "
                                       "neurons take the same time"),
    }


def _scaled_sync(v1_table, barrier):
    shape = COEFFICIENTS_V2["sync_table_shape"]["value"]
    if set(v1_table) != set(shape):
        raise ValueError(f"The keys of the latency_sync table, {sorted(v1_table)}, are not those of "
                         f"the fitted Loihi 1 table, {sorted(shape)}")
    top_v1, top_shape = max(v1_table.values()), max(shape.values())
    for key, seconds in v1_table.items():
        if not math.isclose(seconds / top_v1, shape[key] / top_shape, rel_tol=1e-4):
            raise ValueError(f"The latency_sync table of the text does not have the shape of the "
                             f"fitted Loihi 1 table at {key} tiles")
    return {key: barrier * (shape[key] / top_shape) for key in v1_table}


def _header(setting, network):
    lines = [
        "Loihi 2 candidate, cost profile v2, generated by sanafe.loihi2_v2 from the text of profile v1.",
        f"Setting, rate set {setting.rates}, read rule {setting.read_rule}, read form {setting.form}, "
        f"neuron program {setting.program:g} times the update time,",
        f" {setting.packet_bits}-bit packets at {setting.link_bps:g} bit/s. Network terms, stored "
        f"weight width {network.bits} bits,",
        f" mean rounding {network.rounding!r} of a 64-bit word per message.",
        "Replaced in every unit, on the lines marked v2, the time of a synapse, of an arriving message,",
        " of a neuron access and of a neuron update, and the barrier table, scaled to the barrier of",
        " the rate set. The sources and status of every coefficient are in sanafe.loihi2_v2.COEFFICIENTS_V2.",
        "Energies, hop costs and message-out costs are the v1 values. The energies of a v2 record are",
        " replaced after the run by the envelope, so the energies this simulator reports are not v2 values.",
    ]
    return "".join(f"# {line}\n" for line in lines) + HEADER_END + "\n"


def profile_v2_text(setting, network):
    """The text of profile v2 under ``setting`` and ``network``, generated from
    ``candidate_text()``, which is read and never written. See the module docstring for the
    values. A line not found exactly once per unit that carries it raises ``ValueError``."""
    if not isinstance(setting, Setting):
        raise ValueError("setting must be a Setting")
    if not isinstance(network, NetworkTerms):
        raise ValueError("network must be a NetworkTerms")
    text = candidate_text()
    counts, _ = _units(text)
    edits = []
    names = list(_NAME.finditer(text))
    if len(names) != 1:
        raise ValueError(f"The architecture name must occur exactly once in the text, found "
                         f"{len(names)}")
    suffix = f"_v2_{setting.rates}_{setting.read_rule}_{setting.form}_p{setting.program:g}"
    edits.append((names[0].end(1), names[0].end(1), suffix))
    values = _values(setting, network)
    for key, (seconds, note) in values.items():
        kind = _UNIT_OF[key]
        found = list(_attribute(key).finditer(text))
        if counts[kind] == 0 or len(found) != counts[kind]:
            raise ValueError(f"{key} must occur exactly once in each of the {counts[kind]} {kind} "
                             f"units of the text, found {len(found)}")
        for match in found:
            edits.append((match.start(2), match.end(3), f"{seconds!r}  # v2: {note}"))
    table = _scaled_sync(sync_table(text), RATE_SETS[setting.rates]["barrier"])
    sync = _SYNC.search(text)
    entries = ", ".join(f"{key}: {seconds!r}" for key, seconds in table.items())
    edits.append((sync.start(2) - 1, sync.end(3),
                  f"{{ {entries} }}  # v2: fitted Loihi 1 table scaled to the barrier of the rate "
                  f"set {setting.rates}"))
    for start, end, new in sorted(edits, reverse=True):
        text = text[:start] + new + text[end:]
    _check(text, values, table)
    return _header(setting, network) + text


def _check(text, values, table):
    """Every unit of the generated text holds the new value of each replaced attribute."""
    _, architecture = _units(text)
    for tile in architecture["tile"]:
        for core in tile["core"]:
            for key, (seconds, _) in values.items():
                for unit in core.get(_UNIT_OF[key]) or []:
                    held = (unit.get("attributes") or {}).get(key)
                    if held is None or float(held) != seconds:
                        raise ValueError(f"The unit {unit.get('name')} does not hold the v2 value "
                                         f"of {key}")
    if sync_table(text) != table:
        raise ValueError("The latency_sync table of the generated text is not the scaled table")


_PACKET_BITS = COEFFICIENTS_V2["packet_bits"]["value"]
_LINK_BPS = COEFFICIENTS_V2["link_bps"]["value"]
_LINK_BPS_DECIMAL = COEFFICIENTS_V2["link_bps_decimal"]["value"]

NAMED_PROFILES = {
    "nominal": Setting("timcheck", "per_message", "overlapped_upper", 1.0, _PACKET_BITS, _LINK_BPS),
    "fast": Setting("timcheck", "plain", "overlapped_lower", 1.0, _PACKET_BITS, _LINK_BPS),
    "slow": Setting("davies", "per_neuron", "overlapped_upper", 2.0, _PACKET_BITS, _LINK_BPS),
    "added_sensitivity": Setting("timcheck", "per_message", "added", 1.0, _PACKET_BITS, _LINK_BPS),
    "link_slow": Setting("timcheck", "per_message", "overlapped_upper", 1.0, _PACKET_BITS,
                         _LINK_BPS_DECIMAL),
}


def _named(name):
    try:
        return NAMED_PROFILES[name]
    except (KeyError, TypeError):
        raise KeyError(f"profile {name!r} is not one of {tuple(NAMED_PROFILES)}") from None


def _applied_factor(n_chips, crossing_factor):
    """The factor of the band applied to ``n_chips`` chips, ``None`` on one chip or without one."""
    if crossing_factor is None:
        return None
    factor = _real(crossing_factor, "crossing_factor")
    return factor if n_chips > 1 else None


def load_loihi2_v2(name, network, n_chips=1, crossing_factor=None):
    """The architecture of the named profile ``name`` (``NAMED_PROFILES``) under ``network``, on
    ``n_chips`` chips in a row, with a crossing of ``crossing_factor`` times the link part of the
    receive cost, ``packet_bits / link_bps`` of the setting. The builder is given the effective
    factor ``crossing_factor * (packet_bits / link_bps) / latency_message_in``. A factor on one
    chip is not applied. An unknown name raises ``KeyError``, a chip count that is not an
    integer of at least 1 or a factor that is not a finite number above zero ``ValueError``."""
    setting = _named(name)
    text = profile_v2_text(setting, network)
    n = _integer(n_chips, "n_chips", 1)
    factor = _applied_factor(n, crossing_factor)
    effective = None
    if factor is not None:
        effective = factor * (setting.packet_bits / setting.link_bps) / crossing_seconds(1.0, text)
    return load_loihi2_multichip(n, effective, text=text)


def profile_identity(name, network, n_chips, crossing_factor):
    """What identifies a v2 profile in a record: ``profile`` (the name), ``version``
    (``PROFILE_VERSION``), ``setting`` and ``network`` (every field), ``fingerprint`` (of the
    architecture ``load_loihi2_v2`` loads, by ``sanafe.loihi2.architecture_fingerprint``) and
    ``crossing_factor`` (the factor applied, ``None`` on one chip or without one). The values are
    those of JSON. The architecture name is not part of it, since it does not name every field."""
    arch = load_loihi2_v2(name, network, n_chips, crossing_factor)
    return dict(profile=name, version=PROFILE_VERSION, setting=asdict(_named(name)),
                network=asdict(network), fingerprint=architecture_fingerprint(arch),
                crossing_factor=_applied_factor(n_chips, crossing_factor))

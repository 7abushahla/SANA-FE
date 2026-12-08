"""Profile v2 of the Loihi 2 candidate, generated from the v1 text."""
from importlib.resources import files
import re

import pytest

import sanafe
from sanafe import loihi2_v2 as V
from sanafe.loihi2_chips import candidate_text, crossing_seconds, multichip_yaml


def value(text, key):
    """Every float of the uncommented lines ``key: <float>`` of the text."""
    pattern = re.compile(r"^[ \t]*" + re.escape(key) + r":[ \t]*([-+0-9.eE]+)", re.MULTILINE)
    return [float(found) for found in pattern.findall(text)]


def soma_units(text):
    return len(value(text, "energy_access_neuron"))


def test_v1_text_and_fingerprint_unchanged():
    from sanafe.loihi2 import architecture_fingerprint, load_loihi2_candidate
    assert architecture_fingerprint(load_loihi2_candidate()) == \
        "a30997364736668b9b2bb7639c561d808a37ac63bd5a164cd274695d5bc0a849"


def test_every_coefficient_has_provenance():
    for name, c in V.COEFFICIENTS_V2.items():
        assert c["source"] and c["locator"] and c["status"] in V.STATUSES, name


def test_added_form_costs():
    s = V.Setting("timcheck", "per_message", "added", 1.0, 32, 9.05e9)
    t = V.profile_v2_text(s, V.NetworkTerms(bits=8, rounding=0.25))
    assert value(t, "latency_process_spike") == [pytest.approx(0.612e-9 + 8 / 64 * 4.59e-9)]
    assert value(t, "latency_message_in") == [pytest.approx(32 / 9.05e9 + 1.25 * 4.59e-9)]
    # One value per soma unit, all equal (approx is not hashable, so the set is a list).
    assert value(t, "latency_access_neuron") == [pytest.approx(6.27e-9)] * soma_units(t)
    assert set(value(t, "latency_update_neuron")) == {0.0}


def test_overlapped_bracket_on_long_lists():
    lo = V.profile_v2_text(V.Setting("timcheck", "per_message", "overlapped_lower", 1.0, 32, 9.05e9),
                           V.NetworkTerms(8, 0.0))
    hi = V.profile_v2_text(V.Setting("timcheck", "per_message", "overlapped_upper", 1.0, 32, 9.05e9),
                           V.NetworkTerms(8, 0.0))
    assert value(lo, "latency_process_spike") == [pytest.approx(5.7375e-10)]
    assert value(hi, "latency_process_spike") == [pytest.approx(6.12e-10)]


def test_per_neuron_rule_moves_the_read_to_the_neuron():
    t = V.profile_v2_text(V.Setting("davies", "per_neuron", "overlapped_upper", 2.0, 32, 9.05e9),
                          V.NetworkTerms(8, 0.0))
    assert value(t, "latency_access_neuron") == [pytest.approx(2 * 4.4e-9 + 4.59e-9)] * soma_units(t)


def test_barrier_table_scaled_to_rate_set():
    t = V.profile_v2_text(V.Setting("timcheck", "plain", "overlapped_lower", 1.0, 32, 9.05e9), V.NetworkTerms(8, 0.0))
    table = V.sync_table(t)                                   # {tiles: seconds}, parsed from latency_sync
    assert max(table.values()) == pytest.approx(1.15e-6) and table[1] == pytest.approx(1.15e-6 / 3)


def test_energies_are_the_v1_values():
    t = V.profile_v2_text(V.Setting("timcheck", "plain", "overlapped_lower", 1.0, 32, 9.05e9), V.NetworkTerms(8, 0.0))
    for line in ("energy_process_spike: 35.5e-12", "energy_message_out: 111.0e-12", "energy_access_neuron: 51.2e-12"):
        assert line in t


def test_every_substitution_happens_once_and_v1_text_is_not_modified():
    before = candidate_text()
    V.profile_v2_text(V.Setting("timcheck", "plain", "added", 1.0, 32, 9.05e9), V.NetworkTerms(8, 0.0))
    assert candidate_text() == before


# Beyond the brief: the rest of the text, the loader, the refusals and the provenance.

NOMINAL = V.Setting("timcheck", "per_message", "overlapped_upper", 1.0, 32, 9.05e9)


def test_only_the_named_lines_change_and_a_header_is_put_first():
    v1 = candidate_text()
    t = V.profile_v2_text(NOMINAL, V.NetworkTerms(8, 0.25))
    header, body = t.split(V.HEADER_END + "\n", 1)
    assert all(line.startswith("#") for line in header.splitlines())
    prose = " ".join(line.lstrip("#").strip() for line in header.splitlines())
    assert "replaced after the run by the envelope" in prose
    old, new = v1.splitlines(), body.splitlines()
    assert len(old) == len(new)
    changed = [(a, b) for a, b in zip(old, new) if a != b]
    keys = [re.match(r"^[ \t]*(\w+):", b)[1] for _, b in changed]
    units = soma_units(v1)
    assert sorted(keys) == sorted(["name", "latency_sync", "latency_process_spike", "latency_message_in"]
                                  + ["latency_access_neuron"] * units + ["latency_update_neuron"] * units)
    for _, line in changed:
        if not line.lstrip().startswith("name:"):
            assert "# v2:" in line, line


def test_architecture_name_suffix():
    t = V.profile_v2_text(V.Setting("davies", "per_neuron", "overlapped_lower", 2.0, 32, 9.05e9),
                          V.NetworkTerms(8, 0.0))
    assert re.findall(r"^  name: (\S+)$", t, re.MULTILINE) == \
        ["loihi2_candidate_v2_davies_per_neuron_overlapped_lower_p2"]


def test_generated_text_loads_with_its_values(tmp_path):
    from sanafe.loihi2 import architecture_fingerprint, load_loihi2_candidate
    t = V.profile_v2_text(V.Setting("timcheck", "per_neuron", "added", 2.0, 26, 8.42e9),
                          V.NetworkTerms(8, 0.5))
    path = tmp_path / "v2.yaml"
    path.write_text(t)
    arch = sanafe.load_arch(str(path))
    conf = arch.configuration()
    assert conf["name"] == "loihi2_candidate_v2_timcheck_per_neuron_added_p2"
    assert conf["sync_table"] == V.sync_table(t)
    core = conf["tiles"][0]["cores"][0]
    assert core["axon_in"][0][2] == pytest.approx(26 / 8.42e9 + 0.5 * 4.59e-9)
    units = {unit["name"]: unit["attributes"] for unit in core["pipeline"]}
    assert units["loihi_dense_synapse"]["latency_process_spike"] == pytest.approx(0.612e-9 + 8 / 64 * 4.59e-9)
    somas = [a for a in units.values() if "latency_access_neuron" in a]
    assert len(somas) == soma_units(t)
    for attributes in somas:
        assert attributes["latency_access_neuron"] == pytest.approx(2 * 6.27e-9 + 4.59e-9)
        assert attributes["latency_update_neuron"] == 0.0
        assert attributes["energy_access_neuron"] == 51.2e-12
    assert architecture_fingerprint(arch) != architecture_fingerprint(load_loihi2_candidate())


def test_generated_text_is_one_chip_for_the_multichip_builder():
    t = V.profile_v2_text(NOMINAL, V.NetworkTerms(8, 0.3))
    receive = value(t, "latency_message_in")
    assert crossing_seconds(7.5, t) == pytest.approx(7.5 * receive[0])
    two = multichip_yaml(2, 7.5, text=t)
    assert "chip_width: 8" in two and "_v2_timcheck_per_message_overlapped_upper_p1_chips2_x7.5" in two


def test_values_are_written_with_repr():
    t = V.profile_v2_text(V.Setting("timcheck", "per_message", "added", 1.0, 32, 9.05e9),
                          V.NetworkTerms(8, 0.25))
    expected = repr(V.RATE_SETS["timcheck"]["t_so"] + 8 / 64 * V.RATE_SETS["timcheck"]["t_smr"])
    assert re.search(r"^[ \t]*latency_process_spike: " + re.escape(expected) + r"  #", t, re.MULTILINE)


@pytest.mark.parametrize("broken", [
    lambda text: text.replace("  name: loihi2_candidate\n", "  name: loihi2_candidate\n  name: again\n"),
    lambda text: text.replace("latency_process_spike: 0.76e-9", "latency_process_spike: 0.76e-9\n"
                              "                latency_process_spike: 0.76e-9", 1),
    lambda text: text.replace("latency_update_neuron: 1.85e-9", "energy_update_neuron_x: 0.0", 1),
    lambda text: re.sub(r"^    latency_sync: .*$", "    #", text, flags=re.MULTILINE),
    lambda text: text.replace("latency_message_in: 3.536e-9", "latency_message_ix: 3.536e-9"),
])
def test_a_line_not_found_once_per_unit_is_refused(monkeypatch, broken):
    monkeypatch.setattr(V, "candidate_text", lambda: broken(candidate_text()))
    with pytest.raises(ValueError):
        V.profile_v2_text(NOMINAL, V.NetworkTerms(8, 0.0))


@pytest.mark.parametrize("fields", [
    ("intel", "plain", "added", 1.0, 32, 9.05e9),
    ("timcheck", "per_word", "added", 1.0, 32, 9.05e9),
    ("timcheck", "plain", "overlapped", 1.0, 32, 9.05e9),
    ("timcheck", "plain", "added", 0.0, 32, 9.05e9),
    ("timcheck", "plain", "added", 1.5, 32, 9.05e9),
    ("timcheck", "plain", "added", float("nan"), 32, 9.05e9),
    ("timcheck", "plain", "added", 1.0, 0, 9.05e9),
    ("timcheck", "plain", "added", 1.0, 32.0, 9.05e9),
    ("timcheck", "plain", "added", 1.0, True, 9.05e9),
    ("timcheck", "plain", "added", 1.0, 32, 0.0),
    ("timcheck", "plain", "added", 1.0, 32, float("inf")),
])
def test_an_unknown_setting_is_refused(fields):
    with pytest.raises(ValueError):
        V.Setting(*fields)


@pytest.mark.parametrize("fields", [(0, 0.0), (65, 0.0), (8.0, 0.0), (True, 0.0), (8, -0.1), (8, 1.0),
                                    (8, float("nan"))])
def test_unknown_network_terms_are_refused(fields):
    with pytest.raises(ValueError):
        V.NetworkTerms(*fields)


def test_rate_sets_are_the_coefficients():
    c = {name: entry["value"] for name, entry in V.COEFFICIENTS_V2.items()}
    assert V.RATE_SETS["timcheck"] == dict(t_do=6.27e-9, t_so=0.612e-9, t_smr=4.59e-9, link_bps=9.05e9,
                                           packet_bits=32, barrier=1.15e-6)
    assert V.RATE_SETS["davies"] == dict(t_do=4.4e-9, t_so=0.66e-9, t_smr=4.59e-9, link_bps=9.05e9,
                                         packet_bits=32, barrier=0.19e-6)
    for rates, entries in V.RATE_SET_COEFFICIENTS.items():
        for field, name in entries.items():
            assert V.RATE_SETS[rates][field] == c[name], (rates, field)
    # The Davies set borrows the read time and the link from Timcheck, and says so.
    for field in ("t_smr", "link_bps", "packet_bits"):
        assert V.RATE_SET_COEFFICIENTS["davies"][field] == V.RATE_SET_COEFFICIENTS["timcheck"][field]


def test_statuses_and_version():
    assert V.PROFILE_VERSION == 2
    assert set(V.STATUSES) == {"measured", "printed", "derived", "fitted on a named source", "inherited"}
    for name, c in V.COEFFICIENTS_V2.items():
        assert set(c) >= {"value", "unit", "source", "locator", "status"}, name
        assert c["unit"], name


def test_every_cost_of_the_generated_text_has_a_coefficient():
    """Every energy and latency name left in the text at its v1 value has an entry of its own, and
    every replaced name is built from entries that exist."""
    t = V.profile_v2_text(NOMINAL, V.NetworkTerms(8, 0.0))
    names = set(re.findall(r"^[ \t]*((?:energy|latency)_\w+):", t, re.MULTILINE))
    for name in names - set(V.REPLACED):
        assert name in V.COEFFICIENTS_V2, name
    for name, built_from in V.REPLACED.items():
        assert name in names, name
        for coefficient in built_from:
            assert coefficient in V.COEFFICIENTS_V2, (name, coefficient)


def test_inherited_values_in_the_text_equal_their_entries():
    t = V.profile_v2_text(NOMINAL, V.NetworkTerms(8, 0.0))
    for name in set(re.findall(r"^[ \t]*((?:energy|latency)_\w+):", t, re.MULTILINE)) - set(V.REPLACED):
        assert set(value(t, name)) == {V.COEFFICIENTS_V2[name]["value"]}, name


def test_the_barrier_shape_is_the_loihi1_table_and_the_v1_table_agrees():
    shape = V.COEFFICIENTS_V2["sync_table_shape"]
    assert shape["status"] == "inherited"
    assert shape["value"] == {1: 0.6e-6, 2: 1.0e-6, 4: 1.4e-6, 29: 1.8e-6}
    loihi1 = (files("sanafe.examples") / "loihi.yaml").read_text()
    assert V.sync_table(loihi1) == shape["value"]
    v1 = V.sync_table(candidate_text())
    assert set(v1) == set(shape["value"])
    for key, seconds in v1.items():
        assert seconds == pytest.approx(shape["value"][key] / 9, rel=1e-4)

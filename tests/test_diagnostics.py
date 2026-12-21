"""Tests for ArchetypeProfiler diagnostics on synthetic rasters with known outcomes.

Grid (1 x 4 pixels), all unclassified (255):
    pixel 0: CLC 111, EUNIS J1, imperviousness 10  -> B1 matches CLC, fails imperviousness
    pixel 1: CLC 111, EUNIS E1, imperviousness 80  -> B1 matches CLC, fails EUNIS
    pixel 2: CLC 999 (no archetype lists it)        -> no CLC match
    pixel 3: CLC 211, EUNIS I1, coast buffer = 0    -> C1 matches CLC, fails coast requirement
"""
import json

import numpy as np
import pytest

from land_archetypes import ArchetypeClassification, ArchetypeProfiler

# raster value -> code maps (raster values deliberately differ from the codes)
CLC_MAP = {111: np.array([1]), 211: np.array([2]), 999: np.array([9])}
EUNIS_MAP = {"J1": np.array([54]), "E1": np.array([23]), "I1": np.array([52])}


def _rule(name, clc, eunis, imp=(0, 0), coast=None):
    return {
        "archetype": "Test", "name": name,
        "CLC_codes": list(clc), "eunis_codes": list(eunis),
        "coastline_distance_constraint": coast,
        "riverline_distance_constraint": None,
        "elevation_constraint": [0, 0],
        "imperviousness_constraint": list(imp),
        "population_density_constraint": [0, 0],
        "mean_annual_precip_constraint": None,
        "mean_annual_temp_constraint": None,
        "hazard_relevance": [], "kcs": [],
    }


RULES = {
    "B1": _rule("Inland Urban", [111], ["J1"], imp=(60, 100)),
    "C1": _rule("Agricultural Land", [211], ["I1"], coast=1),
}
PREC = ["B1", "C1"]


@pytest.fixture
def scene(make_da):
    f = np.float32
    ras = {
        "clc":                make_da(np.array([[1, 1, 9, 2]], dtype=f)),
        "eunis":              make_da(np.array([[54, 23, 54, 52]], dtype=f)),
        "imperviousness":     make_da(np.array([[10, 80, 0, 0]], dtype=f)),
        "population_density": make_da(np.zeros((1, 4), dtype=f)),
        "coast_buffer":       make_da(np.array([[0, 0, 0, 0]], dtype=f)),
        "river_buffer":       make_da(np.zeros((1, 4), dtype=f)),
    }
    arch = make_da(np.full((1, 4), 255, dtype=np.uint8), dtype=np.uint8)
    arch.attrs["class_id_lookup"] = {"B1": 1, "C1": 2}
    return arch, ras


def _reasons(diag, key):
    return {r["description"]: r["sampled_count"] for r in diag["failures"][key]["reasons"]}


class TestDiagnoseUnclassified:
    def test_counts(self, scene):
        arch, ras = scene
        d = ArchetypeProfiler.diagnose_unclassified(arch, ras, RULES, EUNIS_MAP, CLC_MAP, precedence=PREC)
        assert d["total_unclassified"] == 4
        assert d["unclassified_pct"] == 100.0
        assert d["sample_size"] == 4

    def test_blocking_constraints_identified(self, scene):
        arch, ras = scene
        d = ArchetypeProfiler.diagnose_unclassified(arch, ras, RULES, EUNIS_MAP, CLC_MAP, precedence=PREC)
        b1 = _reasons(d, "B1")
        assert b1["imperviousness=10.0 outside [60,100]"] == 1
        assert any(k.startswith("EUNIS E1") and k.endswith("not in rule") for k in b1)
        assert _reasons(d, "C1") == {"coast required but absent": 1}

    def test_no_clc_match_reported(self, scene):
        arch, ras = scene
        d = ArchetypeProfiler.diagnose_unclassified(arch, ras, RULES, EUNIS_MAP, CLC_MAP, precedence=PREC)
        assert [(e["clc_code"], e["sampled_count"]) for e in d["no_clc_match"]] == [(999, 1)]

    def test_suggestions_are_actionable(self, scene):
        arch, ras = scene
        d = ArchetypeProfiler.diagnose_unclassified(arch, ras, RULES, EUNIS_MAP, CLC_MAP, precedence=PREC)
        sugg = {r["description"]: r["suggestion"] for r in d["failures"]["B1"]["reasons"]}
        eunis_key = next(k for k in sugg if k.startswith("EUNIS"))
        assert "Add 'E1' to B1's eunis_codes" in sugg[eunis_key]
        assert "imperviousness_constraint" in sugg["imperviousness=10.0 outside [60,100]"]
        coast = d["failures"]["C1"]["reasons"][0]["suggestion"]
        assert "coastal buffer" in coast

    def test_skip_eunis_ignores_eunis_failures(self, scene):
        arch, ras = scene
        d = ArchetypeProfiler.diagnose_unclassified(
            arch, ras, RULES, EUNIS_MAP, CLC_MAP, precedence=PREC, skip_eunis=True)
        assert not any(k.startswith("EUNIS") for k in _reasons(d, "B1"))

    def test_sampling_limits_pixels_analysed(self, scene):
        arch, ras = scene
        d = ArchetypeProfiler.diagnose_unclassified(
            arch, ras, RULES, EUNIS_MAP, CLC_MAP, precedence=PREC, sample_size=2)
        assert d["sample_size"] == 2
        assert d["total_unclassified"] == 4

    def test_classified_pixels_are_not_diagnosed(self, scene, make_da):
        arch, ras = scene
        arch = make_da(np.array([[1, 255, 255, 255]], dtype=np.uint8), dtype=np.uint8)
        d = ArchetypeProfiler.diagnose_unclassified(arch, ras, RULES, EUNIS_MAP, CLC_MAP, precedence=PREC)
        assert d["total_unclassified"] == 3
        assert "imperviousness=10.0 outside [60,100]" not in _reasons(d, "B1")

    def test_default_precedence_matches_classifier(self, scene):
        # B6 is in the classifier's default order; the diagnostics must use the same order.
        arch, ras = scene
        rules = {"B6": _rule("Industrial", [111], ["J1"], imp=(60, 100))}
        d = ArchetypeProfiler.diagnose_unclassified(arch, ras, rules, EUNIS_MAP, CLC_MAP)
        assert "B6" in d["failures"]


class TestExportDiagnosisRasters:
    def test_counts_match_sampled_diagnosis(self, scene, tmp_path):
        arch, ras = scene
        d = ArchetypeProfiler.export_diagnosis_rasters(
            arch, ras, RULES, EUNIS_MAP, CLC_MAP, str(tmp_path), precedence=PREC)
        assert d["total_unclassified"] == 4
        assert d["total_diagnosed"] == 4
        reasons = _reasons(d, "B1")
        assert reasons == {"eunis mismatch": 1, "imperviousness out of range": 1}
        assert _reasons(d, "C1") == {"coast required but absent": 1}
        assert d["no_clc_match"][0]["clc_code"] == "999"

    def test_writes_binary_rasters_map_legend_and_style(self, scene, tmp_path):
        import rasterio
        arch, ras = scene
        ArchetypeProfiler.export_diagnosis_rasters(
            arch, ras, RULES, EUNIS_MAP, CLC_MAP, str(tmp_path), precedence=PREC)
        for f in ["B1_eunis_mismatch.tif", "B1_imperviousness_out_of_range.tif",
                  "C1_coast_required_but_absent.tif", "no_clc_match.tif",
                  "diagnosis_map.tif", "diagnosis_map_legend.json", "diagnosis_map.qml"]:
            assert (tmp_path / f).exists(), f
        with rasterio.open(tmp_path / "B1_imperviousness_out_of_range.tif") as ds:
            assert ds.read(1).tolist() == [[1, 255, 255, 255]]

        legend = json.loads((tmp_path / "diagnosis_map_legend.json").read_text(encoding="utf-8"))
        with rasterio.open(tmp_path / "diagnosis_map.tif") as ds:
            codes = ds.read(1)[0].tolist()
        slugs = [legend[str(c)]["slug"] for c in codes]
        assert slugs == ["imperviousness_out_of_range", "eunis_mismatch",
                         "no_clc_match", "coast_required_but_absent"]

    def test_classified_pixels_coded_zero(self, scene, make_da, tmp_path):
        import rasterio
        _, ras = scene
        arch = make_da(np.array([[1, 255, 255, 255]], dtype=np.uint8), dtype=np.uint8)
        ArchetypeProfiler.export_diagnosis_rasters(
            arch, ras, RULES, EUNIS_MAP, CLC_MAP, str(tmp_path), precedence=PREC)
        with rasterio.open(tmp_path / "diagnosis_map.tif") as ds:
            assert ds.read(1)[0, 0] == 0

    def test_outside_study_area_is_nodata(self, scene, make_da, tmp_path):
        import rasterio
        arch, ras = scene
        ras = dict(ras)
        ras["clc"] = make_da(np.array([[1, 1, 9, np.nan]], dtype=np.float32))
        d = ArchetypeProfiler.export_diagnosis_rasters(
            arch, ras, RULES, EUNIS_MAP, CLC_MAP, str(tmp_path), precedence=PREC)
        assert d["total_diagnosed"] == 3
        with rasterio.open(tmp_path / "diagnosis_map.tif") as ds:
            assert ds.read(1)[0, 3] == 255


def test_print_diagnosis(scene, tmp_path, capsys):
    arch, ras = scene
    d = ArchetypeProfiler.export_diagnosis_rasters(
        arch, ras, RULES, EUNIS_MAP, CLC_MAP, str(tmp_path), precedence=PREC)
    ArchetypeProfiler.print_diagnosis(d, output_path=str(tmp_path))
    out = capsys.readouterr().out
    assert "Unclassified pixels : 4" in out
    assert "B1  Inland Urban" in out
    assert "CLC  999" in out
    assert "Diagnosis rasters written to" in out


def test_classification_and_diagnosis_agree(scene, tmp_path):
    """Pixels the classifier leaves unclassified are exactly those the diagnosis explains."""
    _, ras = scene
    arch = ArchetypeClassification().derive_archetype_raster_map(
        str(tmp_path), "arch.tif", ras, RULES,
        eunis_code_map=EUNIS_MAP, clc_code_map=CLC_MAP, precedence=PREC, crs=None,
    )
    assert (arch.values == 255).all()
    d = ArchetypeProfiler.export_diagnosis_rasters(
        arch, ras, RULES, EUNIS_MAP, CLC_MAP, str(tmp_path / "diag"), precedence=PREC)
    explained = sum(r["sampled_count"] for f in d["failures"].values() for r in f["reasons"])
    explained += sum(e["sampled_count"] for e in d["no_clc_match"])
    assert explained == d["total_diagnosed"] == 4


@pytest.mark.parametrize("method", ["sampled", "export"])
def test_archetypes_missing_from_rules_are_skipped(scene, tmp_path, method):
    """An archetype listed in the precedence but absent from the rules (e.g. after
    delete_class) must not claim pixels with an empty rule."""
    arch, ras = scene
    prec = ["A2", "B1", "C1"]  # A2 is not in RULES
    if method == "sampled":
        d = ArchetypeProfiler.diagnose_unclassified(arch, ras, RULES, EUNIS_MAP, CLC_MAP, precedence=prec)
    else:
        d = ArchetypeProfiler.export_diagnosis_rasters(
            arch, ras, RULES, EUNIS_MAP, CLC_MAP, str(tmp_path), precedence=prec)
    assert set(d["failures"]) == {"B1", "C1"}


class TestExportSuggestions:
    """export_diagnosis_rasters returns actionable suggestions derived from the failing pixels."""

    def _sugg(self, d, key):
        return {r["description"]: r["suggestion"] for r in d["failures"][key]["reasons"]}

    def test_eunis_suggestion_names_found_codes(self, scene, tmp_path):
        arch, ras = scene
        d = ArchetypeProfiler.export_diagnosis_rasters(
            arch, ras, RULES, EUNIS_MAP, CLC_MAP, str(tmp_path), precedence=PREC)
        s = self._sugg(d, "B1")["eunis mismatch"]
        assert "EUNIS E1 (1 px)" in s
        assert "B1's eunis_codes" in s
        assert "B1_eunis_mismatch.tif" in s

    def test_range_suggestion_reports_observed_values(self, scene, tmp_path):
        arch, ras = scene
        d = ArchetypeProfiler.export_diagnosis_rasters(
            arch, ras, RULES, EUNIS_MAP, CLC_MAP, str(tmp_path), precedence=PREC)
        s = self._sugg(d, "B1")["imperviousness out of range"]
        assert "ranges from 10.0 to 10.0" in s
        assert "imperviousness_constraint [60, 100]" in s

    def test_range_suggestion_for_missing_values(self, scene, make_da, tmp_path):
        arch, ras = scene
        ras = dict(ras)
        ras["imperviousness"] = make_da(np.array([[np.nan, 80, 0, 0]], dtype=np.float32))
        d = ArchetypeProfiler.export_diagnosis_rasters(
            arch, ras, RULES, EUNIS_MAP, CLC_MAP, str(tmp_path), precedence=PREC)
        s = self._sugg(d, "B1")["imperviousness out of range"]
        assert "no values" in s and "[0, 0]" in s

    def test_buffer_and_no_clc_suggestions(self, scene, tmp_path):
        arch, ras = scene
        d = ArchetypeProfiler.export_diagnosis_rasters(
            arch, ras, RULES, EUNIS_MAP, CLC_MAP, str(tmp_path), precedence=PREC)
        assert "outside the coast buffer" in self._sugg(d, "C1")["coast required but absent"]
        assert "CLC code 999 is not covered" in d["no_clc_match"][0]["suggestion"]

    def test_excluded_buffer_suggestion(self, scene, make_da, tmp_path):
        arch, ras = scene
        rules = {"C1": dict(RULES["C1"], coastline_distance_constraint=None,
                            riverline_distance_constraint=0)}
        ras = dict(ras)
        ras["river_buffer"] = make_da(np.ones((1, 4), dtype=np.float32))
        d = ArchetypeProfiler.export_diagnosis_rasters(
            arch, ras, rules, EUNIS_MAP, CLC_MAP, str(tmp_path), precedence=["C1"])
        assert "inside the river buffer" in self._sugg(d, "C1")["river present but excluded"]

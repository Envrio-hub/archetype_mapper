"""Missing population values inside the study area count as 0 people
(population_nodata_as_zero, default True).

Grid (2 x 2 pixels, row by row):
    pixel 0: CLC 211 (C1), population missing -> 0 people, C1 [0, 5] passes
    pixel 1: CLC 112 (C3), population missing -> 0 people, C3 [1, 20] fails
    pixel 2: CLC 112 (C3), population 10      -> C3 passes
    pixel 3: outside the study area (CLC missing), population missing
"""
import json

import numpy as np
import pytest

from land_archetypes import ArchetypeClassification, ArchetypeProfiler

CLC_MAP = {211: np.array([2]), 112: np.array([3])}
NAN = np.nan


def _rule(name, clc, pop):
    return {
        "archetype": "Rural", "name": name,
        "CLC_codes": list(clc), "eunis_codes": [],
        "coastline_distance_constraint": None,
        "riverline_distance_constraint": None,
        "elevation_constraint": [0, 0],
        "imperviousness_constraint": [0, 0],
        "population_density_constraint": list(pop),
        "mean_annual_precip_constraint": None,
        "mean_annual_temp_constraint": None,
        "hazard_relevance": [], "kcs": [],
    }


RULES = {
    "C3": _rule("Rural Settlements", [112], (1, 20)),
    "C1": _rule("Agricultural Land", [211], (0, 5)),
}
PREC = ["C3", "C1"]           # class IDs: C3 = 1, C1 = 2
EXPECTED_ON = [[2, 255], [1, 255]]
EXPECTED_OFF = [[255, 255], [1, 255]]


@pytest.fixture
def ras(make_da):
    f = np.float32
    return {
        "clc":                make_da(np.array([[2, 3], [3, NAN]], dtype=f)),
        "eunis":              make_da(np.zeros((2, 2), dtype=f)),
        "imperviousness":     make_da(np.zeros((2, 2), dtype=f)),
        "population_density": make_da(np.array([[NAN, NAN], [10, NAN]], dtype=f)),
        "coast_buffer":       make_da(np.zeros((2, 2), dtype=f)),
        "river_buffer":       make_da(np.zeros((2, 2), dtype=f)),
    }


def _classify(tmp_path, ras, **kw):
    return ArchetypeClassification().derive_archetype_raster_map(
        str(tmp_path), "arch.tif", ras, RULES,
        eunis_code_map={}, clc_code_map=CLC_MAP, precedence=PREC, crs=None, **kw,
    )


def _reasons(diag, key):
    return {r["description"]: r for r in diag["failures"].get(key, {}).get("reasons", [])}


class TestHelper:
    def test_fills_only_inside_study_area(self, ras):
        out = ArchetypeClassification.population_nodata_to_zero(
            ras["population_density"], ras["clc"])
        v = out.values.ravel()
        assert v[:3].tolist() == [0.0, 0.0, 10.0]
        assert np.isnan(v[3]), "pixels outside the study area keep their missing value"

    def test_does_not_modify_input(self, ras):
        ArchetypeClassification.population_nodata_to_zero(ras["population_density"], ras["clc"])
        assert np.isnan(ras["population_density"].values[0, 0])


class TestClassification:
    def test_default_counts_missing_as_zero(self, tmp_path, ras):
        assert _classify(tmp_path, ras).values.tolist() == EXPECTED_ON

    def test_switched_off_keeps_old_behaviour(self, tmp_path, ras):
        out = _classify(tmp_path, ras, population_nodata_as_zero=False)
        assert out.values.tolist() == EXPECTED_OFF

    def test_fallback_pass_uses_same_population(self, tmp_path, ras):
        import rasterio
        _classify(tmp_path, ras, clc_fallback=True)
        with rasterio.open(tmp_path / "arch_clc_fallback.tif") as ds:
            assert ds.read(1).tolist() == EXPECTED_ON

    @pytest.mark.parametrize("flag", [True, False])
    def test_recorded_in_provenance(self, tmp_path, ras, flag):
        _classify(tmp_path, ras, population_nodata_as_zero=flag)
        rec = json.loads((tmp_path / "arch_provenance.json").read_text(encoding="utf-8"))
        assert rec["population_nodata_as_zero"] is flag

    def test_preview_rule_change_uses_option(self, ras):
        clf = ArchetypeClassification()
        on = clf.preview_rule_change(RULES, RULES, ras, {}, CLC_MAP, precedence=PREC)
        off = clf.preview_rule_change(RULES, RULES, ras, {}, CLC_MAP, precedence=PREC,
                                      population_nodata_as_zero=False)
        c1_on = on.set_index("code").loc["C1", "before_px"]
        c1_off = off.set_index("code").loc["C1", "before_px"] if "C1" in set(off["code"]) else 0
        assert (c1_on, c1_off) == (1, 0)


class TestDiagnostics:
    def test_diagnosis_matches_default_classification(self, tmp_path, ras):
        arch = _classify(tmp_path, ras)
        d = ArchetypeProfiler.diagnose_unclassified(arch, ras, RULES, {}, CLC_MAP, precedence=PREC)
        assert "C1" not in d["failures"]
        assert set(_reasons(d, "C3")) == {"pop_density=0.0 outside [1,20]"}

    def test_diagnosis_off_reports_missing_and_suggests_option(self, tmp_path, ras):
        arch = _classify(tmp_path, ras, population_nodata_as_zero=False)
        d = ArchetypeProfiler.diagnose_unclassified(
            arch, ras, RULES, {}, CLC_MAP, precedence=PREC, population_nodata_as_zero=False)
        reason = _reasons(d, "C1")["pop_density=NaN"]
        assert "population_nodata_as_zero=True" in reason["suggestion"]

    def test_export_matches_default_classification(self, tmp_path, ras):
        arch = _classify(tmp_path, ras)
        d = ArchetypeProfiler.export_diagnosis_rasters(
            arch, ras, RULES, {}, CLC_MAP, str(tmp_path / "diag"), precedence=PREC)
        assert d["total_diagnosed"] == 1
        assert "C1" not in d["failures"]
        c3 = _reasons(d, "C3")["pop density out of range"]
        assert c3["sampled_count"] == 1
        assert "no population density value" not in c3["suggestion"]

    def test_export_off_suggests_option(self, tmp_path, ras):
        arch = _classify(tmp_path, ras, population_nodata_as_zero=False)
        d = ArchetypeProfiler.export_diagnosis_rasters(
            arch, ras, RULES, {}, CLC_MAP, str(tmp_path / "diag"), precedence=PREC,
            population_nodata_as_zero=False)
        c1 = _reasons(d, "C1")["pop density out of range"]
        assert "population_nodata_as_zero=True" in c1["suggestion"]

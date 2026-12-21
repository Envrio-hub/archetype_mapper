import copy

import numpy as np
import pytest

from land_archetypes.archetype_classification import ArchetypeClassification


class TestGetRange:
    def test_returns_tuple_from_list(self):
        rule = {"elevation_constraint": [100, 500]}
        assert ArchetypeClassification._get_range(rule, ["elevation_constraint"]) == (100.0, 500.0)

    def test_returns_none_for_null_value(self):
        rule = {"mean_annual_precip_constraint": None}
        assert ArchetypeClassification._get_range(rule, ["mean_annual_precip_constraint"]) is None

    def test_returns_none_when_key_absent(self):
        assert ArchetypeClassification._get_range({}, ["elevation_constraint"]) is None

    def test_tries_fallback_key(self):
        rule = {"imperviousness_constraints": [40, 80]}
        result = ArchetypeClassification._get_range(
            rule, ["imperviousness_constraint", "imperviousness_constraints"]
        )
        assert result == (40.0, 80.0)

    def test_returns_floats(self):
        rule = {"elevation_constraint": [300, 2000]}
        lo, hi = ArchetypeClassification._get_range(rule, ["elevation_constraint"])
        assert isinstance(lo, float)
        assert isinstance(hi, float)


class TestAsInt01:
    def test_true_returns_1(self):
        assert ArchetypeClassification._as_int01(True) == 1

    def test_false_returns_0(self):
        assert ArchetypeClassification._as_int01(False) == 0

    def test_int_1_passthrough(self):
        assert ArchetypeClassification._as_int01(1) == 1

    def test_int_0_passthrough(self):
        assert ArchetypeClassification._as_int01(0) == 0


class TestApplyOverrides:
    def test_field_is_updated(self, minimal_rules):
        result = ArchetypeClassification._apply_overrides(
            minimal_rules, {"B1": {"imperviousness_constraint": [70, 100]}}
        )
        assert result["B1"]["imperviousness_constraint"] == [70, 100]

    def test_unrelated_fields_unchanged(self, minimal_rules):
        original_name = minimal_rules["B1"]["name"]
        result = ArchetypeClassification._apply_overrides(
            minimal_rules, {"B1": {"imperviousness_constraint": [70, 100]}}
        )
        assert result["B1"]["name"] == original_name

    def test_original_not_mutated(self, minimal_rules):
        snapshot = copy.deepcopy(minimal_rules)
        ArchetypeClassification._apply_overrides(
            minimal_rules, {"B1": {"imperviousness_constraint": [70, 100]}}
        )
        assert minimal_rules == snapshot

    def test_unknown_key_raises_value_error(self, minimal_rules):
        with pytest.raises(ValueError, match="unknown archetype keys"):
            ArchetypeClassification._apply_overrides(minimal_rules, {"INVALID": {}})

    def test_multiple_archetypes_overridden(self, minimal_rules):
        result = ArchetypeClassification._apply_overrides(
            minimal_rules,
            {
                "B1": {"imperviousness_constraint": [70, 100]},
                "C4": {"elevation_constraint": [0, 400]},
            },
        )
        assert result["B1"]["imperviousness_constraint"] == [70, 100]
        assert result["C4"]["elevation_constraint"] == [0, 400]


class TestDeriveArchetypeRasterMap:
    def test_missing_required_rasters_raises(self, tmp_path, minimal_rules, make_da):
        clf = ArchetypeClassification()
        incomplete = {"clc": make_da(np.zeros((2, 3)))}
        with pytest.raises(ValueError, match="Missing required rasters"):
            clf.derive_archetype_raster_map(
                str(tmp_path), "out.tif", incomplete, minimal_rules,
                eunis_code_map={}, clc_code_map={},
            )

    def test_basic_classification(self, tmp_path, minimal_rules, base_ras, make_da):
        # row 0: imp=80 → B1 (id=1),  row 1: imp=15 → C4 (id=2)
        base_ras["imperviousness"] = make_da(
            np.array([[80, 80, 80], [15, 15, 15]], dtype=np.float32)
        )
        result = ArchetypeClassification().derive_archetype_raster_map(
            str(tmp_path), "test.tif", base_ras, minimal_rules,
            eunis_code_map={}, clc_code_map={},
            precedence=["B1", "C4"],
        )
        assert np.all(result.values[0] == 1), "Row 0 should be classified as B1"
        assert np.all(result.values[1] == 2), "Row 1 should be classified as C4"

    def test_unmatched_pixel_gets_nodata(self, tmp_path, minimal_rules, base_ras, make_da):
        # imp=50 falls outside both B1 [60,100] and C4 [0,30]
        base_ras["imperviousness"] = make_da(np.full((2, 3), 50, dtype=np.float32))
        result = ArchetypeClassification().derive_archetype_raster_map(
            str(tmp_path), "test.tif", base_ras, minimal_rules,
            eunis_code_map={}, clc_code_map={},
            precedence=["B1", "C4"],
        )
        assert np.all(result.values == 255)

    def test_first_match_wins(self, tmp_path, make_da):
        # Both archetypes accept the full imperviousness range [0, 100].
        # The first archetype in the precedence list should claim all pixels.
        wide_rules = {
            "B1": {
                "archetype": "Urban", "name": "B1",
                "eunis_codes": [], "CLC_codes": [],
                "coastline_distance_constraint": None,
                "riverline_distance_constraint": None,
                "elevation_constraint": [0, 0],
                "imperviousness_constraint": [0, 100],
                "population_density_constraint": [0, 0],
                "mean_annual_precip_constraint": None,
                "mean_annual_temp_constraint": None,
                "hazard_relevance": [], "kcs": [],
            },
            "C4": {
                "archetype": "Rural", "name": "C4",
                "eunis_codes": [], "CLC_codes": [],
                "coastline_distance_constraint": None,
                "riverline_distance_constraint": None,
                "elevation_constraint": [0, 0],
                "imperviousness_constraint": [0, 100],
                "population_density_constraint": [0, 0],
                "mean_annual_precip_constraint": None,
                "mean_annual_temp_constraint": None,
                "hazard_relevance": [], "kcs": [],
            },
        }
        zeros = make_da(np.zeros((2, 3), dtype=np.float32))
        ras = {k: zeros for k in (
            "clc", "eunis", "coast_buffer", "river_buffer",
            "imperviousness", "population_density",
        )}
        result = ArchetypeClassification().derive_archetype_raster_map(
            str(tmp_path), "test.tif", ras, wide_rules,
            eunis_code_map={}, clc_code_map={},
            precedence=["B1", "C4"],
        )
        # B1 is first → every pixel assigned to B1 (id=1); C4 never reached
        assert np.all(result.values == 1)

    def test_class_id_lookup_stored_in_attrs(self, tmp_path, minimal_rules, base_ras):
        result = ArchetypeClassification().derive_archetype_raster_map(
            str(tmp_path), "test.tif", base_ras, minimal_rules,
            eunis_code_map={}, clc_code_map={},
            precedence=["B1", "C4"],
        )
        assert "class_id_lookup" in result.attrs
        assert result.attrs["class_id_lookup"] == {"B1": 1, "C4": 2}

    def test_climate_constraint_skipped_when_raster_absent(
        self, tmp_path, minimal_rules, base_ras, make_da
    ):
        # Adding a climate constraint to the rule but NOT supplying the raster
        # must produce the same result as having no climate constraint.
        rules = copy.deepcopy(minimal_rules)
        rules["C4"]["mean_annual_precip_constraint"] = [100, 800]

        base_ras["imperviousness"] = make_da(
            np.array([[80, 80, 80], [15, 15, 15]], dtype=np.float32)
        )
        result = ArchetypeClassification().derive_archetype_raster_map(
            str(tmp_path), "test.tif", base_ras, rules,
            eunis_code_map={}, clc_code_map={},
            precedence=["B1", "C4"],
        )
        assert np.all(result.values[0] == 1)
        assert np.all(result.values[1] == 2)

    def test_rule_overrides_applied(self, tmp_path, minimal_rules, base_ras, make_da):
        # Default B1 range is [60, 100]; override to [50, 100].
        # A pixel with imp=55 must match B1 after the override but not before.
        base_ras["imperviousness"] = make_da(np.full((2, 3), 55, dtype=np.float32))
        result = ArchetypeClassification().derive_archetype_raster_map(
            str(tmp_path), "test.tif", base_ras, minimal_rules,
            eunis_code_map={}, clc_code_map={},
            precedence=["B1", "C4"],
            rule_overrides={"B1": {"imperviousness_constraint": [50, 100]}},
        )
        assert np.all(result.values == 1)

    def test_custom_precedence_changes_ids(self, tmp_path, minimal_rules, base_ras, make_da):
        # With reversed precedence the id mapping flips: C4=1, B1=2
        base_ras["imperviousness"] = make_da(
            np.array([[80, 80, 80], [15, 15, 15]], dtype=np.float32)
        )
        result = ArchetypeClassification().derive_archetype_raster_map(
            str(tmp_path), "test.tif", base_ras, minimal_rules,
            eunis_code_map={}, clc_code_map={},
            precedence=["C4", "B1"],
        )
        assert result.attrs["class_id_lookup"] == {"C4": 1, "B1": 2}
        assert np.all(result.values[0] == 2)  # B1 pixels now carry id 2
        assert np.all(result.values[1] == 1)  # C4 pixels now carry id 1


class TestDefaultPrecedence:
    def test_covers_every_builtin_archetype_once(self):
        import json
        from importlib.resources import files
        path = files("land_archetypes") / "archetype_classes" / "archetype_classes.json"
        rules = json.loads(path.read_text(encoding="utf-8"))
        order = ArchetypeClassification.DEFAULT_PRECEDENCE
        assert len(order) == len(set(order))
        assert set(order) == set(rules)


class TestRulesTable:
    RULES = {
        "A1": {
            "archetype": "Coastal", "name": "Marine", "CLC_codes": ["523"], "eunis_codes": ["A3"],
            "coastline_distance_constraint": 1, "riverline_distance_constraint": None,
            "elevation_constraint": [-3, 1], "imperviousness_constraint": [0, 0],
            "population_density_constraint": None,
            "mean_annual_precip_constraint": None, "mean_annual_temp_constraint": [0, 0],
        },
        "B1": {
            "archetype": "Urban", "name": "Inland Urban", "CLC_codes": ["111"], "eunis_codes": ["J1"],
            "coastline_distance_constraint": 0, "riverline_distance_constraint": 0,
            "elevation_constraint": [0, 300], "imperviousness_constraints": [30, 100],
            "population_density_constraint": [10, 10000],
            "mean_annual_precip_constraint": [100, 750], "mean_annual_temp_constraint": [10, 30],
        },
    }

    def test_priority_follows_default_precedence(self):
        df = ArchetypeClassification.rules_table(self.RULES).set_index("code")
        order = ArchetypeClassification.DEFAULT_PRECEDENCE
        assert df.loc["A1", "priority"] == order.index("A1") + 1
        assert df.loc["B1", "priority"] == order.index("B1") + 1

    def test_priority_follows_custom_precedence(self):
        df = ArchetypeClassification.rules_table(self.RULES, precedence=["B1"]).set_index("code")
        assert df.loc["B1", "priority"] == 1
        assert df.loc["A1", "priority"] == "—"

    def test_climate_columns(self):
        df = ArchetypeClassification.rules_table(self.RULES).set_index("code")
        assert df.loc["B1", "mean_annual_precip"] == "[100, 750]"
        assert df.loc["B1", "mean_annual_temp"] == "[10, 30]"
        assert df.loc["A1", "mean_annual_precip"] == "—"
        # [0, 0] is a real climate range, unlike for imperviousness
        assert df.loc["A1", "mean_annual_temp"] == "[0, 0]"
        assert df.loc["A1", "imperviousness"] == "—"

    def test_buffers_and_plural_imperviousness_key(self):
        df = ArchetypeClassification.rules_table(self.RULES).set_index("code")
        assert df.loc["A1", "coast"] == "required"
        assert df.loc["B1", "coast"] == "excluded"
        assert df.loc["A1", "river"] == "—"
        assert df.loc["B1", "imperviousness"] == "[30, 100]"


class TestRasterIds:
    """CLC/EUNIS codes must match regardless of int/str type in the JSON."""

    def test_string_rule_codes_match_int_keyed_map(self):
        code_map = {331: np.array([30]), 523: np.array([44])}
        ids = ArchetypeClassification._raster_ids("A2", "CLC_codes", ["331"], code_map)
        assert ids.tolist() == [30]

    def test_int_rule_codes_match_str_keyed_map(self):
        code_map = {"331": np.array([30])}
        ids = ArchetypeClassification._raster_ids("A2", "CLC_codes", [331], code_map)
        assert ids.tolist() == [30]

    def test_empty_codes_mean_no_constraint(self):
        assert ArchetypeClassification._raster_ids("B1", "CLC_codes", [], {1: np.array([1])}) is None

    def test_no_matching_code_warns(self):
        with pytest.warns(UserWarning, match="A2"):
            ids = ArchetypeClassification._raster_ids("A2", "CLC_codes", [999], {331: np.array([30])})
        assert ids is None

    def test_builtin_clc_codes_all_in_packaged_map(self):
        import json
        from importlib.resources import files
        import pandas as pd
        from land_archetypes.input_layers_mapping.mapping_tools import build_clc_code_map

        pkg = files("land_archetypes")
        code_map = build_clc_code_map(pd.read_csv(pkg / "input_layers_mapping" / "clc_mapping.csv"))
        rules = json.loads((pkg / "archetype_classes" / "archetype_classes.json").read_text(encoding="utf-8"))
        for key, rule in rules.items():
            ids = ArchetypeClassification._raster_ids(key, "CLC_codes", rule["CLC_codes"], code_map)
            assert ids is not None and len(ids) > 0, key


def test_builtin_eunis_codes_match_packaged_map():
    """Every built-in archetype must have at least one EUNIS code in the packaged map."""
    import json
    from importlib.resources import files
    import pandas as pd
    from land_archetypes.input_layers_mapping.mapping_tools import build_eunis_code_map

    pkg = files("land_archetypes")
    code_map = build_eunis_code_map(pd.read_csv(pkg / "input_layers_mapping" / "eunis_l2_mapping.csv"))
    rules = json.loads((pkg / "archetype_classes" / "archetype_classes.json").read_text(encoding="utf-8"))
    for key, rule in rules.items():
        ids = ArchetypeClassification._raster_ids(key, "eunis_codes", rule["eunis_codes"], code_map)
        assert ids is not None and len(ids) > 0, key


class TestProvenance:
    def test_default_rules_have_no_changes(self):
        rules = ArchetypeClassification.default_rules()
        assert ArchetypeClassification.rule_changes(rules) == []

    def test_rule_changes_reports_field_added_and_removed(self):
        defaults = ArchetypeClassification.default_rules()
        rules = copy.deepcopy(defaults)
        rules["D1"]["elevation_constraint"] = [300, 2500]
        rules["X1"] = {"name": "custom"}
        del rules["B6"]
        changes = ArchetypeClassification.rule_changes(rules)
        assert {"archetype": "D1", "field": "elevation_constraint",
                "default": defaults["D1"]["elevation_constraint"],
                "applied": [300, 2500]} in changes
        assert {"archetype": "X1", "field": "*", "default": None, "applied": "added"} in changes
        assert {"archetype": "B6", "field": "*", "default": "present", "applied": None} in changes
        assert len(changes) == 3

    @pytest.mark.filterwarnings("ignore:Archetype .* code map:UserWarning")
    def test_run_writes_provenance_json_and_tag(self, tmp_path, base_ras, make_da):
        import json
        import rasterio

        rules = ArchetypeClassification.default_rules()
        base_ras["imperviousness"] = make_da(np.full((2, 3), 80, dtype=np.float32))
        overrides = {"B1": {"elevation_constraint": [0, 0]}}
        ArchetypeClassification().derive_archetype_raster_map(
            str(tmp_path), "arch.tif", base_ras, rules,
            eunis_code_map={}, clc_code_map={},
            rule_overrides=overrides, clc_fallback=True, crs=None,
        )
        rec = json.loads((tmp_path / "arch_provenance.json").read_text(encoding="utf-8"))
        assert rec["library"] == "landarchetypes"
        assert rec["clc_fallback"] is True
        assert rec["clc_fallback_map"] == "arch_clc_fallback.tif"
        assert rec["precedence_is_default"] is True
        assert rec["rule_overrides"] == overrides
        assert rec["rules_are_default"] is False
        assert [(c["archetype"], c["field"]) for c in rec["changes_from_default"]] == [
            ("B1", "elevation_constraint")]
        for name in ("arch.tif", "arch_clc_fallback.tif"):
            with rasterio.open(tmp_path / name) as ds:
                assert json.loads(ds.tags()["provenance"])["changes_from_default"] == rec["changes_from_default"]


class TestBuiltinVocabulary:
    def test_hazard_names_are_spelled_consistently(self):
        import re
        rules = ArchetypeClassification.default_rules()
        names = {h for r in rules.values() for h in r["hazard_relevance"]}
        norm = {}
        for h in names:
            key = re.sub(r"[sz]", "s", re.sub(r"[^a-z]", "", h.lower()))
            norm.setdefault(key, set()).add(h)
        variants = [v for v in norm.values() if len(v) > 1]
        assert not variants, f"Inconsistent hazard spellings: {variants}"

    def test_kcs_categories_exist_in_catalogue(self):
        import json
        from importlib.resources import files
        catalogue = json.loads((files("land_archetypes") / "kcs_catalogue.json").read_text(encoding="utf-8"))
        rules = ArchetypeClassification.default_rules()
        for key, rule in rules.items():
            unknown = set(rule["kcs"]) - set(catalogue)
            assert not unknown, f"{key}: KCS categories not in catalogue: {unknown}"


class TestRuleEditing:
    """update_class / add_class / delete_class / insert_into_precedence / _validate_rule."""

    def test_update_class_returns_new_dict(self, minimal_rules):
        clf = ArchetypeClassification()
        new = clf.update_class(minimal_rules, "B1", imperviousness_constraint=[50, 100])
        assert new["B1"]["imperviousness_constraint"] == [50, 100]
        assert minimal_rules["B1"]["imperviousness_constraint"] == [60, 100]

    def test_update_class_unknown_key(self, minimal_rules):
        with pytest.raises(KeyError):
            ArchetypeClassification().update_class(minimal_rules, "Z9", name="x")

    @pytest.mark.parametrize("field,value,msg", [
        ("coastline_distance_constraint", 2, "0, 1, or null"),
        ("coastline_distance_constraint", "yes", "0, 1, or null"),
        ("elevation_constraint", [100, 0], "must be ≤"),
        ("elevation_constraint", [1, 2, 3], r"\[lo, hi\]"),
        ("elevation_constraint", ["a", "b"], "numeric"),
        ("CLC_codes", "111", "must be a list"),
    ])
    def test_invalid_values_rejected(self, minimal_rules, field, value, msg):
        with pytest.raises(ValueError, match=msg):
            ArchetypeClassification().update_class(minimal_rules, "B1", **{field: value})

    def test_update_class_saves_json(self, minimal_rules, tmp_path):
        import json
        path = tmp_path / "sub" / "rules.json"
        ArchetypeClassification().update_class(minimal_rules, "B1", name="Renamed", save_path=str(path))
        assert json.loads(path.read_text(encoding="utf-8"))["B1"]["name"] == "Renamed"

    def test_add_class_warns_and_rejects_duplicates(self, minimal_rules):
        clf = ArchetypeClassification()
        with pytest.warns(UserWarning, match="precedence"):
            new = clf.add_class(minimal_rules, "E1", name="Wetland", CLC_codes=[411])
        assert new["E1"]["CLC_codes"] == [411]
        assert "E1" not in minimal_rules
        with pytest.raises(ValueError, match="already exists"):
            clf.add_class(new, "E1", name="again")

    def test_delete_class(self, minimal_rules):
        clf = ArchetypeClassification()
        new = clf.delete_class(minimal_rules, "C4")
        assert "C4" not in new and "C4" in minimal_rules
        with pytest.raises(KeyError):
            clf.delete_class(new, "C4")

    def test_insert_into_precedence(self):
        ins = ArchetypeClassification.insert_into_precedence
        base = ["A", "B", "C"]
        assert ins(base, "X", after="A") == ["A", "X", "B", "C"]
        assert ins(base, "X", before="C") == ["A", "B", "X", "C"]
        assert ins(base, "X", position=0) == ["X", "A", "B", "C"]
        with pytest.raises(ValueError):
            ins(base, "X")
        with pytest.raises(ValueError):
            ins(base, "A", position=0)
        with pytest.raises(KeyError):
            ins(base, "X", after="Q")
        with pytest.raises(KeyError):
            ins(base, "X", before="Q")


class TestPreviewRuleChange:
    def test_reports_pixel_shift(self, minimal_rules, base_ras, make_da, capsys):
        # row 0 imperviousness 50 (unclassified), row 1 = 10 (C4)
        base_ras["imperviousness"] = make_da(np.array([[50, 50, 50], [10, 10, 10]], dtype=np.float32))
        clf = ArchetypeClassification()
        after = clf.update_class(minimal_rules, "B1", imperviousness_constraint=[40, 100])
        df = clf.preview_rule_change(minimal_rules, after, base_ras, {}, {}, precedence=["B1", "C4"])
        row = df.set_index("code")
        assert row.loc["B1", "before_px"] == 0 and row.loc["B1", "after_px"] == 3
        assert row.loc["(unclassified)", "Δ_px"] == -3
        assert row.loc["C4", "Δ_px"] == 0
        assert "B1" in capsys.readouterr().out

    def test_no_change_message(self, minimal_rules, base_ras, capsys):
        clf = ArchetypeClassification()
        clf.preview_rule_change(minimal_rules, minimal_rules, base_ras, {}, {}, precedence=["B1", "C4"])
        assert "No pixel counts changed" in capsys.readouterr().out

    @pytest.mark.filterwarnings("ignore:Archetype .* code map:UserWarning")
    def test_default_precedence_used(self, base_ras):
        rules = {k: v for k, v in ArchetypeClassification.default_rules().items() if k == "B6"}
        df = ArchetypeClassification().preview_rule_change(rules, rules, base_ras, {}, {})
        assert "B6" in set(df["code"])


class TestOptionalLayers:
    def test_elevation_and_climate_constraints_applied(self, tmp_path, base_ras, make_da):
        rule = {
            "archetype": "Mountainous", "name": "D1",
            "eunis_codes": [], "CLC_codes": [],
            "coastline_distance_constraint": None, "riverline_distance_constraint": None,
            "elevation_constraint": [300, 2000],
            "imperviousness_constraint": [0, 0], "population_density_constraint": [0, 0],
            "mean_annual_precip_constraint": [400, 900],
            "mean_annual_temp_constraint": [-3, 12],
            "hazard_relevance": [], "kcs": [],
        }
        f = np.float32
        base_ras["dem"] = make_da(np.array([[500, 100, 500], [500, 500, 500]], dtype=f))
        base_ras["mean_precip"] = make_da(np.array([[600, 600, 300], [600, 600, 600]], dtype=f))
        base_ras["mean_temp"] = make_da(np.array([[10, 10, 10], [20, 10, 10]], dtype=f))
        out = ArchetypeClassification().derive_archetype_raster_map(
            str(tmp_path), "d.tif", base_ras, {"D1": rule},
            eunis_code_map={}, clc_code_map={}, precedence=["D1"], crs=None,
        )
        # fails: elevation (0,1), precipitation (0,2), temperature (1,0)
        assert out.values.tolist() == [[1, 255, 255], [255, 1, 1]]

    def test_buffer_constraints(self, tmp_path, base_ras, make_da):
        rule = {
            "archetype": "Coastal", "name": "A2",
            "eunis_codes": [], "CLC_codes": [],
            "coastline_distance_constraint": 1, "riverline_distance_constraint": 0,
            "elevation_constraint": [0, 0], "imperviousness_constraint": [0, 0],
            "population_density_constraint": [0, 0],
            "mean_annual_precip_constraint": None, "mean_annual_temp_constraint": None,
            "hazard_relevance": [], "kcs": [],
        }
        base_ras["coast_buffer"] = make_da(np.array([[1, 1, 0], [1, 1, 0]], dtype=np.float32))
        base_ras["river_buffer"] = make_da(np.array([[0, 1, 0], [0, 1, 0]], dtype=np.float32))
        out = ArchetypeClassification().derive_archetype_raster_map(
            str(tmp_path), "a.tif", base_ras, {"A2": rule},
            eunis_code_map={}, clc_code_map={}, precedence=["A2"], crs=None,
        )
        assert out.values.tolist() == [[1, 255, 255], [1, 255, 255]]

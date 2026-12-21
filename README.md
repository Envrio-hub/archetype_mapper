# archetype_mapper

[![tests](https://github.com/Envrio-hub/archetype_mapper/actions/workflows/tests.yml/badge.svg)](https://github.com/Envrio-hub/archetype_mapper/actions/workflows/tests.yml)

A Python library for deriving Landscape Archetype and Climate-Land Unit rasters
as geospatial **exposure layers** in support of climate risk assessment.

---

## Conceptual framework

In climate risk assessment, **exposure** describes what is present in a location that
could be adversely affected — the landscape, its structural character, and the communities
and systems embedded within it. `LandArchetypes` operationalises this by classifying
the landscape into discrete, spatially explicit exposure units.

Two levels of exposure characterisation are available:

**Land Archetype** — a structural and morphological unit defined by land cover, habitat
type, elevation, imperviousness, population density, and proximity to coastlines and river
networks. It describes *what the land is*, which community systems are most likely present within it,
and which hazards pose the highest threat to it — serving as the primary exposure layer.
The concept builds on archetype analysis in sustainability research, where archetypes are
recurrent patterns described at an intermediate level of abstraction ([Oberlack et al., 2019](https://doi.org/10.5751/ES-10747-240226)), and on
land-system and landscape classification ([Václavík et al., 2013](https://doi.org/10.1016/j.gloenvcha.2013.09.004); [Mücher et al., 2010](https://doi.org/10.1016/j.ecolind.2009.03.018)).

**Climate-Land Unit (CLU)** — an optional refinement that adds the climatic envelope
(mean annual precipitation and temperature) under which an archetype operates. CLUs are
derived by unsupervised clustering within each archetype class and carry labels of the
form `C4-1`, `C4-2`, encoding both structural identity and climate variant.
The approach follows statistical climatic stratification, in which regions are grouped by
clustering climate variables into relatively homogeneous zones ([Metzger et al., 2005](https://doi.org/10.1111/j.1466-822x.2005.00190.x); [Metzger et al., 2013](https://doi.org/10.1111/geb.12022)).
The concept was developed in the DesirMED project (Deliverable D4.1).

> **Terminology note**: a land archetype is a structural/morphological descriptor.
> A CLU is a distinct concept combining structural identity with climatic context.
> Both are exposure layers. Neither is a hazard map or a vulnerability indicator.

### Key references

- DesirMED (2026). *Deliverable D4.1 – Landscape Characterization on Climate Resilience, Resources and Ecosystem Services.* Horizon Europe project DesirMED, Grant Agreement No. 101112972. [www.desirmed.eu](https://www.desirmed.eu)
- Metzger, M.J., Bunce, R.G.H., Jongman, R.H.G., Mücher, C.A., Watkins, J.W. (2005). A climatic stratification of the environment of Europe. *Global Ecology and Biogeography*, 14(6), 549–563. [https://doi.org/10.1111/j.1466-822x.2005.00190.x](https://doi.org/10.1111/j.1466-822x.2005.00190.x)
- Metzger, M.J., Bunce, R.G.H., Jongman, R.H.G., Sayre, R., Trabucco, A., Zomer, R. (2013). A high-resolution bioclimate map of the world: a unifying framework for global biodiversity research and monitoring. *Global Ecology and Biogeography*, 22(5), 630–638. [https://doi.org/10.1111/geb.12022](https://doi.org/10.1111/geb.12022)
- Mücher, C.A., Klijn, J.A., Wascher, D.M., Schaminée, J.H.J. (2010). A new European Landscape Classification (LANMAP): a transparent, flexible and user-oriented methodology to distinguish landscapes. *Ecological Indicators*, 10(1), 87–103. [https://doi.org/10.1016/j.ecolind.2009.03.018](https://doi.org/10.1016/j.ecolind.2009.03.018)
- Oberlack, C., Sietz, D., Bürgi Bonanomi, E., et al. (2019). Archetype analysis in sustainability research: meanings, motivations, and evidence-based policy making. *Ecology and Society*, 24(2), 26. [https://doi.org/10.5751/ES-10747-240226](https://doi.org/10.5751/ES-10747-240226)
- Václavík, T., Lautenbach, S., Kuemmerle, T., Seppelt, R. (2013). Mapping global land system archetypes. *Global Environmental Change*, 23(6), 1637–1647. [https://doi.org/10.1016/j.gloenvcha.2013.09.004](https://doi.org/10.1016/j.gloenvcha.2013.09.004)

---

## Installation

```bash
pip install landarchetypes
```

Requires Python ≥ 3.12. The package is pure Python and operating system independent;
it has been tested on Windows and Linux.

### Running the tests

The unit tests (pytest) are in `tests/`. They check each documented behaviour on small
synthetic rasters with known outcomes: rule matching, precedence, overrides, the CLC
fallback, diagnostics, profiling, the climate-land units and preprocessing (resampling,
buffers, clipping). From a clone of the repository:

```bash
pip install -e ".[dev]"
python -m pytest --cov=land_archetypes
```

The tests run automatically on every push through GitHub Actions on Windows and Linux
with Python 3.12 and 3.13 (`.github/workflows/tests.yml`); the build fails if line
coverage drops below 85 %.

## Dependencies

- `xarray >= 2026.2.0`
- `rioxarray >= 0.22.0`
- `pandas >= 3.0.1`
- `geopandas >= 1.1.3`
- `numpy >= 2.0`
- `rasterio >= 1.4`
- `scikit-learn >= 1.5.0`
- `dask[array] >= 2024.1.0`

---

## Stage 1 — Land Archetype map (mandatory)

The 16 built-in archetype classes span four groups:

| Group | Classes | Key discriminators |
|---|---|---|
| Coastal | A1–A4 | Coastal proximity, EUNIS marine/transitional codes |
| Urban | B1–B6 | Imperviousness, population density, elevation, river/coastal proximity |
| Rural | C1–C4 | CLC agricultural/natural codes, low imperviousness |
| Mountainous | D1–D2 | Elevation ≥ 300 m, alpine EUNIS codes |

### Input data

Input datasets are **not included** in this repository: they are large and distributed
under their providers' own licences. Download them from the sources below (the datasets
used in the DesirMED project), or use equivalent datasets for your study area.

| Spatial evidence | Indicative dataset (download) | Spatial resolution | Version | Last updated | Required | Used for |
|---|---|---|---|---|---|---|
| CORINE Land Cover | [CORINE Land Cover](https://doi.org/10.2909/960998c1-1870-4e82-8051-6485205ebbac) | 100 × 100 m | 20.01 | 2020-05-13 | Yes | `clc` raster |
| European Nature Information System (EUNIS) | [Ecosystem Types of Europe 2012](https://sdi.eea.europa.eu/catalogue/srv/eng/catalog.search#/metadata/faff2281-1fca-4548-89d8-c8ec0c507bc7) | 100 × 100 m | 3.1 | 2019-02-26 | Yes | `eunis` raster |
| Surface Imperviousness Density | [Imperviousness Density 2021, Europe (10 m and 100 m), 3-yearly](https://doi.org/10.2909/569736fc-5b1b-4df0-8742-f4098640e1fb) | 10 × 10 m | 1.00 | 2025-08-01 | Yes | `imperviousness` raster |
| Population Density | [WorldPop Age and Sex Structures](https://hub.worldpop.org/geodata/listing?id=138) | 100 × 100 m | 1 | — | Yes | `population_density` raster (people per 100 m cell) |
| Coast Line | [OpenStreetMap Coastlines](https://osmdata.openstreetmap.de/data/coastlines.html) | — | — | 2026-02-20 | Yes | `coast_buffer` raster (derived) |
| River Network | [HydroRIVERS](https://www.hydrosheds.org/products/hydrorivers) | — | 1.00 | — | Yes | `river_buffer` raster (derived) |
| Digital Elevation Model | [Copernicus GLO-30 Digital Elevation Model](https://portal.opentopography.org/raster?opentopoID=OTSDEM.032021.4326.3) | 30 × 30 m | — | 2015-01-07 | Recommended | `dem` raster (elevation constraints are skipped without it) |
| Study area boundary | User-supplied polygon (e.g. GeoPackage) | — | — | — | Yes | Clipping all inputs |

The demo notebook (`notebooks/demo_workflow.ipynb`) expects the following layout under
an `input_data/` folder in the project root:

```text
input_data/
├── corine/
│   └── U2018_CLC2018_V2020_20u1.tif                  # CORINE Land Cover
├── eunis/
│   └── eea_r_3035_100_m_etm-full_2012_v3-1_r00.tif   # EUNIS ecosystem types
├── copernicus_imperviousness/
│   └── copernicus_imperviousness.tif                 # Imperviousness density
├── dem.tif                                           # Digital elevation model
├── grc_T_T_2021_CN_100m_R2025A_v1.tif                # Population density (WorldPop)
├── coastline_and_rivers.gpkg                         # layers: "coastline", "rivers"
└── remth.gpkg                                        # study area, layer: "thrace_fixed_coastlines"
```

- File names may differ from the ones above; edit the paths in the notebook's configuration cell to match your files.
- The coastline and river network lines are read from one GeoPackage with two layers named `coastline` and `rivers`. Clip them to your study area (or a slightly larger extent) to keep processing fast.
- The study area polygon and its layer name are set by `STUDY_AREA_GPKG` and `STUDY_AREA_LAYER`.
- Inputs may be in any coordinate reference system: the workflow clips, reprojects (EPSG:3035 by default) and resamples them to a common 100 m grid.
- **Empty population cells mean no people.** WorldPop's constrained estimates (the `CN` files) assign
  people only to built-up settlement cells and leave every other cell empty; in the Thrace case
  study 99 % of the region has no population value. Two settings handle this:
  - `reproject_rasters(..., nodata_as_zero_keys={"population_density"})` sets empty cells to 0
    *before* resampling, so a target cell that touches an empty source cell keeps the people of
    its other source cells. The demo notebook uses it.
  - `derive_archetype_raster_map(..., population_nodata_as_zero=True)` (the default) counts any
    population value still missing inside the study area as 0 in the
    `population_density_constraint` checks. Set it to `False` if a missing value in your
    population layer means "unknown" rather than "no people". `diagnose_unclassified`,
    `export_diagnosis_rasters` and `preview_rule_change` take the same option.

Classification follows a first-match-wins precedence order over a configurable JSON rule set.
Climate constraints (mean annual precipitation and temperature) are optional — include the
corresponding rasters in `ras` to activate them; omit them and they are silently skipped.
The default climate ranges in `archetype_classes.json` (temperature for B1, B3, C4, D1 and D2;
precipitation for C4) are indicative values based on the authors' experience in Mediterranean
areas. Adapt them to your study area and climate dataset — whose reference period (e.g. a
30-year climate normal) you choose — through the rule file or `rule_overrides`. The same
applies to the climate rasters used for the Climate-Land Unit sub-typing (Stage 2).

```python
import json
from land_archetypes.archetype_classification import ArchetypeClassification

with open("archetype_classes/archetype_classes.json") as f:
    rules = json.load(f)

clf = ArchetypeClassification()
archetype_raster = clf.derive_archetype_raster_map(
    output_path="outputs/",
    archetype_map_name="archetypes.tif",
    ras={
        "clc":                clc_da,
        "eunis":              eunis_da,
        "coast_buffer":       coast_da,
        "river_buffer":       river_da,
        "imperviousness":     imp_da,
        "population_density": pop_da,
        "dem":                dem_da,
        # optional — activate mean_annual_precip_constraint / mean_annual_temp_constraint
        # fields defined in archetype_classes.json for selected archetypes
        "mean_precip":        precip_da,
        "mean_temp":          temp_da,
    },
    rules=rules,
    eunis_code_map=eunis_map,
    clc_code_map=clc_map,
)
```

### Classification precedence

Because a pixel can satisfy the rules of more than one archetype — for example, an urban
area on the coast satisfies both Coastal Urban and Inland Urban constraints — the
classifier uses a **first-match-wins** strategy: each pixel is assigned to the first
archetype in the precedence list whose rule it satisfies, and is then excluded from all
subsequent evaluations.

The default precedence is ordered from most spatially constrained to most general,
ensuring that specialised archetypes are not absorbed by broader ones:

| Priority | Code | Name |
|---|---|---|
| 1 | A2 | Beach-Dune System |
| 2 | A3 | Transitional Coastal Water System |
| 3 | A1 | Marine/Subtidal |
| 4 | A4 | Coastal Natural Plains & Forests |
| 5 | B3 | Coastal Urban |
| 6 | B2 | Riverine Urban |
| 7 | B1 | Inland Urban |
| 8 | B4 | Suburban |
| 9 | B5 | Mountainous Urban |
| 10 | B6 | Industrial / Commercial |
| 11 | C2 | Inland Waterbody Systems |
| 12 | C3 | Rural Settlements |
| 13 | C1 | Agricultural Land |
| 14 | C4 | Inland Natural Plains & Forests |
| 15 | D1 | Mountainous/Forested |
| 16 | D2 | High-Altitude Meadows & Scrub |

The default order is available in code as `ArchetypeClassification.DEFAULT_PRECEDENCE`, and
`ArchetypeClassification.rules_table(rules)` prints every archetype's rules together with its
priority, including the optional climate constraints.

The order can be changed by passing a custom list to the `precedence` parameter:

```python
archetype_raster = clf.derive_archetype_raster_map(
    ...,
    precedence=["B5", "B6", "B3", "B2", "B1", "A2", "A3", "A1",
                "A4", "B4", "C2", "C3", "C1", "C4", "D1", "D2"],
)
```

### Overriding default rule thresholds

Per-archetype constraint values (elevation, imperviousness, population density, climate
ranges) can be overridden at call time without modifying the JSON file. Only the specified
fields are updated; all others retain their default values.

```python
archetype_raster = clf.derive_archetype_raster_map(
    ...,
    rule_overrides={
        "C4": {"elevation_constraint": [0, 400]},
        "B1": {"imperviousness_constraints": [40, 100]},
        "D2": {"mean_annual_temp_constraint": [-5, 4]},
    },
)
```

The coastline and riverline buffer distances are controlled at preprocessing time via
`GeospatialProcessingUtilities.create_line_buffer_raster(buffer_distance=...)`.

### CLC fallback for data-inconsistency pixels

In some study areas, CLC and EUNIS disagree at the pixel level (e.g. a pixel mapped as
agricultural land in CLC but as broadleaved woodland in EUNIS). Such pixels remain
unclassified (255) after the standard pass because the classifier requires both layers
to match. The `clc_fallback` option runs a second pass on those pixels only, ignoring
the EUNIS constraint and relying on CLC and all other spatial/thematic constraints.
Outside-study-area pixels (CLC = NaN) are never affected.

```python
archetype_raster = clf.derive_archetype_raster_map(
    ...,
    clc_fallback=True,
    # first pass  → archetypes.tif            (CLC + EUNIS)
    # second pass → archetypes_clc_fallback.tif  (CLC only for remaining 255 pixels)
)
```

### Provenance record

Every call to `derive_archetype_raster_map` writes `<map stem>_provenance.json` next to the
archetype map (e.g. `archetypes_provenance.json`) and embeds the same record as a `provenance`
GeoTIFF tag in each output map, including the CLC-fallback map. The record contains the
library version, a UTC timestamp, the precedence order (and whether it is the default),
whether the CLC fallback was used, which optional rasters (DEM, climate) were supplied,
the `rule_overrides` passed, and every difference between the applied rules and the
built-in default rule set. Keeping the record of each run documents how the rule set was
refined from one run to the next.

```python
import json
rec = json.load(open("outputs/archetypes_provenance.json"))
rec["rules_are_default"]      # False
rec["changes_from_default"]
# [{"archetype": "D1", "field": "elevation_constraint",
#   "default": [300, 2000], "applied": [300, 2500]}]
```

The same comparison is available for any rule dict, e.g. one edited and saved with
`update_class`: `ArchetypeClassification.rule_changes(rules)`; the defaults themselves are
returned by `ArchetypeClassification.default_rules()`.

### Diagnosing unclassified pixels

Two complementary tools are provided. Use `diagnose_unclassified` for a fast
statistical summary during rule tuning, and `export_diagnosis_rasters` for a full
spatial audit once you are ready to inspect the results in a GIS.

#### `diagnose_unclassified` — fast statistical report (sampled)

For each unclassified pixel (up to `sample_size`, default 50 000) walks the precedence
list, finds the first archetype whose CLC codes match, and reports which constraint
blocks assignment — together with an actionable suggestion for each failure type.
EUNIS descriptions are included inline (e.g. `"EUNIS I1 (Arable land and market
gardens) not in rule"`).

```python
from land_archetypes import ArchetypeProfiler

diag = ArchetypeProfiler.diagnose_unclassified(
    archetype_raster=archetype_raster,
    ras=ras,
    rules=rules,
    eunis_code_map=eunis_map,
    clc_code_map=clc_map,
)

print(f"Unclassified: {diag['total_unclassified']:,}  ({diag['unclassified_pct']:.1f}%)")

for arch_key, info in diag["failures"].items():
    print(f"\n{arch_key}  {info['name']}")
    for r in info["reasons"]:
        print(f"  {r['sampled_count']:>6,}  {r['description']}")
        print(f"           → {r['suggestion']}")
```

#### `export_diagnosis_rasters` — full spatial export (all pixels)

Processes **every** unclassified pixel (no sampling) and writes GeoTIFF rasters to
`output_path`. Outputs:

- **`{archetype}_{constraint}.tif`** — binary raster (1 = failure, 255 = nodata) for
  every (archetype, constraint) failure category
- **`diagnosis_map.tif`** — combined raster encoding the primary failure per pixel as
  an integer value (0 = classified, 255 = outside study area)
- **`diagnosis_map_legend.json`** — maps each integer to archetype code, slug, and
  human-readable description
- **`diagnosis_map.qml`** — QGIS-ready style file for `diagnosis_map.tif`

```python
report = ArchetypeProfiler.export_diagnosis_rasters(
    archetype_raster=archetype_raster,
    ras=ras,
    rules=rules,
    eunis_code_map=eunis_map,
    clc_code_map=clc_map,
    output_path="outputs/diagnosis/",
)

print(f"Total diagnosed: {report['total_diagnosed']:,}")
for arch_key, info in report["failures"].items():
    print(f"{arch_key}  {info['name']}  —  {info['sampled_count']:,} pixels")
    for r in info["reasons"]:
        print(f"  {r['sampled_count']:>8,}  {r['description']}")
        print(f"            → {r['suggestion']}")
```

Each reason carries an actionable suggestion derived from the failing pixels: the EUNIS
codes they actually have, or their observed value range compared with the rule's range,
together with the raster that maps them. `ArchetypeProfiler.print_diagnosis(report)`
prints the same report.

### Profiling a study area

Once you have an archetype raster, `ArchetypeProfiler` surfaces the domain knowledge
encoded in the rule set — which hazard layers are needed for your specific study area
and which community systems are at risk — without manual inspection of the JSON file.

```python
from land_archetypes.archetype_profiler import ArchetypeProfiler

profiler = ArchetypeProfiler()
report = profiler.profile(archetype_raster, rules)

# Complete set of hazard maps needed for this study area
print(report["required_hazard_layers"])
# ["coastal floods", "drought", "heatwaves", "slope instability/landslides", "wildfires"]

# Community systems at risk across the study area
print(report["community_systems_at_risk"])
# ["education", "environmental & ecosystem", "food", "health", "transportation", "water"]

# Per-archetype breakdown with pixel count and coverage
for key, info in report["archetypes_present"].items():
    print(f"{key} ({info['name']}): {info['coverage_pct']}% — hazards: {info['hazard_relevance']}")
```

The same profiler works on CLU rasters, adding climate centroids per variant:

```python
report = profiler.profile_clu(clu_raster, lookup, rules)

print(report["archetypes_present"]["C4"]["climate_variants"])
# {
#   "C4-1": {"pixel_count": 8200, "centroid": {"mean_precip": 320.4, "mean_temp": 17.8}},
#   "C4-2": {"pixel_count": 4250, "centroid": {"mean_precip": 680.1, "mean_temp": 11.2}},
# }
```

### Expanding community systems

`community_systems_at_risk` returns category names. Call `expand_community_systems`
to resolve those categories into a specific inventory of systems at risk, drawn from
the built-in KCS catalogue (32 systems across 8 categories).

```python
details = profiler.expand_community_systems(report["community_systems_at_risk"])
# {
#   "health": [
#       {"id": 19, "name": "hospitals",                  "description": "Medical institutions ..."},
#       {"id": 20, "name": "pharmacies",                 "description": "Facilities dispensing ..."},
#       {"id": 21, "name": "emergency medical services", "description": "Rapid-response ..."},
#   ],
#   "water": [
#       {"id": 1, "name": "drinking water distribution network", "description": "..."},
#       ...
#   ],
#   ...
# }
```

The KCS catalogue covers the following categories and systems:

| Category | Systems |
|---|---|
| Water | Drinking water distribution network; drinking water treatment plants; wastewater treatment plants; stormwater drainage system; irrigation water distribution system |
| Transportation | Ports/harbors; railways; airports; public transport systems; road networks |
| Energy | Power plants; transmission and distribution grid; renewable energy infrastructure; refineries |
| Food | Agricultural production; storages (e.g., silos); food processing facilities; local markets |
| Health | Hospitals; pharmacies; emergency medical services |
| Communication | Telecommunications (mobile, internet) |
| Education | Schools; universities; athletic centers |
| Environmental & Ecosystem | Wetlands, rivers, floodplains; soil; urban green spaces; dunes, reefs; forests; lagoons and freshwater lakes; groundwater resources |

---

## Stage 2 — Climate-Land Unit map (optional)

Requires the archetype raster from Stage 1. Within each archetype class, pixels are
clustered on mean annual precipitation and temperature to produce climate sub-types
(e.g. `C4-1`, `C4-2`). Features are z-score standardised before clustering so that
precipitation (mm) and temperature (°C) contribute equally.

```python
from land_archetypes.climate_land_unit_classification import ClimateLandUnitClassification

clf_clu = ClimateLandUnitClassification()
clu_raster, lookup = clf_clu.derive_climate_land_unit_map(
    output_path="outputs/",
    output_name="climate_land_units.tif",
    archetype_raster=archetype_raster,
    ras={
        "mean_precip": precip_da,   # mean annual precipitation (mm/year)
        "mean_temp":   temp_da,     # mean annual temperature (°C)
    },
    target_archetypes=["C4", "D1", "D2"],   # sub-type only these; others pass through
    n_clusters={"C4": 3},                    # fix k for C4; auto-select for the rest
    method="kmeans",                         # "kmeans" (silhouette) or "gmm" (BIC)
)
```

The returned `lookup` dict maps each CLU integer ID to its metadata:

```python
{
    1: {"archetype": "C4", "cluster": 1, "label": "C4-1",
        "centroid": {"mean_precip": 320.4, "mean_temp": 17.8}},
    2: {"archetype": "C4", "cluster": 2, "label": "C4-2",
        "centroid": {"mean_precip": 680.1, "mean_temp": 11.2}},
    ...
}
```

---

## Changelog

### 0.2.3

#### Fix: empty population cells failed every population constraint

- Population layers such as the WorldPop constrained estimates leave uninhabited cells
  empty. An empty cell failed every `population_density_constraint`, even a range that
  starts at 0, so with the default rules C1 (Agricultural Land, `[0, 5]`) rejected almost
  all farmland. In the Thrace case study 44 % of the region stayed unclassified, against
  12 % now.
- `derive_archetype_raster_map` and `preview_rule_change` gain
  `population_nodata_as_zero` (default `True`): inside the study area (where CLC has a
  value) a missing population value counts as 0 people. Outside it the value stays
  missing. The provenance record stores the setting.
- `diagnose_unclassified` and `export_diagnosis_rasters` take the same option, so the
  diagnosis matches the classification. Their suggestions for missing population values
  now point to it.
- **Results change** for archetypes with a population range that includes 0 (C1) wherever
  the population layer has empty cells. Archetypes whose range starts above 0, such as C3
  (`[1, 20]`) and the urban archetypes, still reject cells with no people.
- Setting C1 and C3 `population_density_constraint` to `[0, 0]` through `rule_overrides`, a
  workaround for this problem, is no longer needed; it switches the population check off
  rather than applying it.

#### New: fill empty cells before resampling

- `reproject_rasters` gains `nodata_as_zero_keys`: the listed layers have their missing
  cells (NaN, or a numeric nodata value) set to 0 before they are resampled. With bilinear
  resampling, a target cell that touches one empty source cell otherwise becomes empty and
  loses the people of its other source cells: in the Thrace case study (WorldPop at about
  80 m resampled to the 100 m CORINE grid) 13.7 % of the region's population was lost this way.
- The demo notebook passes `nodata_as_zero_keys={"population_density"}` in Step 3.

### 0.2.2

#### Fix: profiler failed on rasters opened with `masked=True`

- A raster read with `rioxarray.open_rasterio(..., masked=True)` reports its nodata
  value as NaN, so `export_diagnosis_rasters` and `diagnose_unclassified` failed with
  `ValueError: cannot convert float NaN to integer`, and `profile`, `profile_clu` and
  `area_summary` failed the same way. The demo notebook hit this in Step 5d when it
  reloaded the CLC-fallback map.
- The profiler now takes the nodata value from the raster's encoded nodata when it is
  NaN, and falls back to 255 when the raster has none. Masked (NaN) pixels count as
  nodata, so masked and unmasked rasters give the same results.
- The demo notebook reads the CLC-fallback map in Step 5d with `masked=False`, like the
  cells around it.

### 0.2.1

#### Fix: CLC rule ignored for A1, A2 and A3

- `archetype_classes.json` stored the CLC codes of A1–A3 as strings (`"331"`)
  while the CLC code map uses integer keys, so none of them matched and the CLC
  constraint of these three archetypes was silently skipped. A1–A3 pixels were
  therefore classified without their land-cover condition; maps produced with
  earlier versions may differ for these archetypes.
- CLC and EUNIS codes are now compared by their string form, so integer and
  string codes both work, and the A1–A3 codes are stored as integers like the
  other archetypes.
- A `UserWarning` is raised when an archetype lists codes but none of them is
  in the code map (the constraint is then not applied), instead of failing silently.

#### Fix: marine EUNIS codes of A1 and A3

- A1 listed the EUNIS 2012 marine classes A3–A6 and A3 listed A2 and A5, but the
  Ecosystem Types of Europe raster encodes marine areas by zone and substrate
  (A100–A306), so these codes never matched and A1's EUNIS constraint was never
  applied. A1 now uses the infralittoral and circalittoral classes (A200, A205,
  A206, A300, A305, A306); A3 uses the littoral classes (A100, A105, A106) instead
  of A2, and no longer lists sublittoral sediment (A5), which belongs to A1.

#### Fix: diagnostics and rule preview used a different default precedence

- `diagnose_unclassified`, `export_diagnosis_rasters` and `preview_rule_change` had their own
  default order, which omitted B6 and evaluated D1/D2 before the rural archetypes. They now use
  `ArchetypeClassification.DEFAULT_PRECEDENCE`, so diagnoses match the classification.
- The diagnostics no longer let an archetype that is in the precedence but missing from the
  rules (e.g. after `delete_class`) claim every pixel.
- The profiler and Climate-Land Unit classification now handle single-row rasters.

#### Fix: consistent hazard names

- A3 listed "salinization" and A4 "salinisation", so `required_hazard_layers` could report
  the same hazard twice. Both now use "salinisation".

#### New: provenance record for each classification run

- `derive_archetype_raster_map` writes `<stem>_provenance.json` and a `provenance` GeoTIFF
  tag with the library version, timestamp, precedence, CLC-fallback flag, optional inputs,
  `rule_overrides` and all differences from the default rule set.
- New `ArchetypeClassification.rule_changes(rules)` and `ArchetypeClassification.default_rules()`.

#### New: default precedence and complete rules table

- New `ArchetypeClassification.DEFAULT_PRECEDENCE` holds the default evaluation order.
- `rules_table()` now also reports each archetype's priority and its mean annual
  precipitation and temperature constraints.
- Demo notebook: the documented default precedence now matches the library.

#### Diagnostics: actionable suggestions in `export_diagnosis_rasters`

- Each reason now has a suggestion derived from the failing pixels (EUNIS codes found, or the
  observed value range against the rule's range), instead of only the name of its raster.

#### Testing and continuous integration

- Unit tests extended from 91 to 145 (line coverage 41 % → 93 %), adding the diagnostics,
  preprocessing (resampling, buffers, clipping), rule editing and rule preview.
- GitHub Actions runs the tests on Windows and Linux with Python 3.12 and 3.13.
- `pytest-cov` added to the `dev` extra.

#### Documentation: requirements and default climate ranges

- README: Python and operating system requirements and how to run the tests;
  `pyproject.toml` declares the package OS independent.
- The README states that the default mean annual precipitation and temperature ranges are
  indicative Mediterranean values to be adapted to each study area and climate dataset.

### 0.2.0

#### Fix: complete dependency declarations

- `geopandas`, `numpy` and `rasterio` are now declared in `pyproject.toml`.
  Previously `geopandas` was missing, so `import land_archetypes` failed after
  `pip install landarchetypes`; `numpy` and `rasterio` were only installed
  indirectly through other packages.
- The README dependency list now matches `pyproject.toml` (adds `numpy`,
  `rasterio` and `dask[array]`).
- `land_archetypes.__version__` now matches the package version.
- License metadata now uses an SPDX expression (`license = "MIT"`), replacing
  the deprecated license table and classifier.

#### Notebook: distinguish in-region unclassified pixels from outside-study-area pixels

- `demo_workflow.ipynb` (Step 5c summary cell) previously reported "unclassified"
  pixel counts (`archetypes.tif` / `archetypes_clc_fallback.tif` value `255`)
  without separating pixels that are genuinely unclassified from pixels that
  simply fall outside the study area boundary — both share the nodata value `255`.
- The cell now derives an in-region mask from `clc_clipped.tif` (`NaN` outside
  the study area) and reports total raster pixels, pixels within the study
  area, and first-pass/fallback unclassified counts restricted to in-region
  pixels only.

### 0.1.9

#### Fix: nodata and CRS correctly embedded in output GeoTIFFs

- `derive_archetype_raster_map` now calls `rio.write_nodata` before `rio.to_raster`
  for both the first-pass (`archetypes.tif`) and the CLC fallback
  (`archetypes_clc_fallback.tif`) outputs. Previously, nodata was only written on
  the returned in-memory DataArray, leaving the saved files without an explicit
  nodata value.
- `rio.write_crs` is now also applied before `rio.to_raster` for the fallback file.
  `xr.where` operations inside `_run_pass` can silently drop the CRS coordinate
  loaded from the first-pass file; the explicit call ensures the projection is always
  embedded in `archetypes_clc_fallback.tif`.

---

### 0.1.8

#### Enhancement: `crs` parameter in `derive_archetype_raster_map`

- `ArchetypeClassification.derive_archetype_raster_map` now accepts a `crs` keyword
  argument (default `"EPSG:3035"`). The CRS is written into the output DataArray via
  `rio.write_crs`, ensuring the projection is embedded in the GeoTIFF metadata.
  Pass `crs=None` to skip the step when the input rasters already carry the correct CRS.

```python
archetype_raster = clf.derive_archetype_raster_map(
    ...,
    crs="EPSG:3035",   # default; pass None to inherit from inputs
)
```

#### Fix: nodata encoding on returned DataArray

- `derive_archetype_raster_map` now calls `rio.write_nodata(output_nodata, inplace=False)`
  before returning, so the caller always receives a DataArray with nodata correctly
  encoded regardless of which classification path was taken (standard or CLC fallback).
  Previously, callers had to apply `write_nodata` manually after the call.

---

### 0.1.5

#### New: B6 — Industrial / Commercial archetype

- Added `B6` to the Urban group in `archetype_classes.json`. Covers industrial and
  commercial areas (CLC 121) with low or zero residential population that do not meet
  the population density threshold of B1–B5. No elevation, imperviousness, or
  population density constraint — classification is driven entirely by CLC 121 and
  EUNIS J1–J4.
- Default precedence updated to include B6 at priority 10 (after B5, before D1).

#### New: `GeospatialProcessingUtilities.clear_buffer_overlap`

- Zeros out pixels in a binary buffer raster wherever a second buffer raster is active.
  Typical use: remove the river buffer in delta zones where it overlaps with the coast
  buffer, so that coastal archetypes (e.g. A2 Beach-Dune) are not blocked by the
  river-absence constraint at river mouths.

```python
geo.clear_buffer_overlap(
    "river_buffer_cleared.tif",
    source_buffer_path=str(RIVER_BUF),
    mask_buffer_path=str(COAST_BUF),
)
```

---

### 0.1.4

#### New: CLC fallback classification pass

- `ArchetypeClassification.derive_archetype_raster_map` accepts `clc_fallback: bool = False`.
  When `True`, a second classification pass runs on pixels that remain unclassified (255)
  after the first pass. The second pass ignores the EUNIS constraint, relying solely on CLC
  and all other spatial/thematic constraints. This resolves pixels where CLC and EUNIS disagree
  due to input data inconsistencies (e.g. agricultural CLC with forest EUNIS).
  Outside-study-area pixels (CLC = NaN) are never affected.
  The first-pass result is saved under `archetype_map_name`; the second-pass result is saved
  as `<stem>_clc_fallback<ext>` (e.g. `archetypes_clc_fallback.tif`).

```python
archetype_raster = clf.derive_archetype_raster_map(
    ...,
    clc_fallback=True,  # saves archetypes_clc_fallback.tif alongside archetypes.tif
)
```

#### Enhancement: EUNIS descriptions in diagnostic output

- `ArchetypeProfiler.diagnose_unclassified` now includes the human-readable EUNIS L2
  label in each failure description, sourced from `eunis_l2_mapping.csv`.
  Output now reads e.g. `"EUNIS I1 (Arable land and market gardens) not in rule"`
  instead of `"EUNIS I1 not in rule"`.

---

### 0.1.3

#### New: classification diagnostics

- `ArchetypeProfiler.diagnose_unclassified(archetype_raster, ras, rules, eunis_code_map, clc_code_map)` —
  identifies why pixels remain unclassified (value 255). For each unclassified pixel (up to
  `sample_size`, default 50 000) walks the classification precedence list, finds the first
  archetype whose CLC codes match, and records which constraint blocks assignment.
  Returns a structured report with per-archetype failure counts, descriptions, and
  actionable suggestions (e.g. missing EUNIS codes, NaN layers, buffer distance issues).

```python
diag = ArchetypeProfiler.diagnose_unclassified(
    archetype_raster, ras, rules, eunis_map, clc_map
)
print(diag["unclassified_pct"])          # % of study area still unclassified
for key, info in diag["failures"].items():
    for r in info["reasons"]:
        print(r["description"], "→", r["suggestion"])
```

#### Updated: archetype rule set (`archetype_classes.json`)

- **C1** — added EUNIS G5 (small woodlands within agricultural matrix);
  elevation constraint set to `[0, 0]` (unconstrained).
- **C3** — added EUNIS G1 (broadleaved deciduous woodland in rural settlements);
  elevation constraint set to `[0, 0]`.
- **C4** — added EUNIS F4, F5, F6, F7 (Mediterranean and montane shrublands at
  elevations below 300 m) and G5.
- **A4** — added EUNIS G5.
- **D1** — added EUNIS H2 (screes) and H3 (inland cliffs and rock pavements).
- **D2** — added EUNIS H4 (snow/ice-dominated habitats).

#### New dependency

- `dask[array] >= 2024.1.0` added to package dependencies to support lazy
  raster loading via `chunks="auto"` in `GeospatialProcessingUtilities`.

---

### 0.1.2

#### New: archetype area summary

- `ArchetypeProfiler.area_summary(archetype_raster, rules)` — returns a
  `pandas.DataFrame` with pixel count, area in hectares, and coverage
  percentage for each archetype present in the raster, sorted by coverage
  in descending order.
- Raises `ValueError` if the raster CRS is geographic (degrees); a projected
  CRS with metre units (e.g. EPSG:3035) is required for accurate area
  calculation.

```python
summary = profiler.area_summary(archetype_raster, rules)
print(summary)
#   code                          name  pixel_count   area_ha  coverage_pct
# 0   C4  Inland Natural Plains & ...        38200  38200.00         62.95
# 1   B1                  Inland Urban        22500  22500.00         37.07
```

---

### 0.1.1

#### New: Climate-Land Unit classification

- Added `climate_land_unit_classification.py` — `ClimateLandUnitClassification` class
  implementing the Stage 2 two-stage workflow:
  - Within-archetype unsupervised clustering on mean annual precipitation and temperature.
  - Supports `"kmeans"` (silhouette-based auto-k) and `"gmm"` (BIC-based auto-k).
  - Per-archetype fixed k via `n_clusters` dict; `target_archetypes` controls which
    archetypes are sub-typed vs. passed through.
  - Returns a UInt16 CLU raster (NoData = 65535) and a `lookup` dict with centroids.
  - `scikit-learn >= 1.5.0` added as a dependency.

#### New: archetype profiler

- Added `archetype_profiler.py` — `ArchetypeProfiler` class with two methods:
  - `profile(archetype_raster, rules)` — for archetype rasters: returns per-archetype
    pixel count, coverage %, `hazard_relevance`, and `kcs`; plus study-area-wide
    `required_hazard_layers` and `community_systems_at_risk` as sorted union sets.
  - `profile_clu(clu_raster, clu_lookup, rules)` — same as above for CLU rasters,
    with an additional `climate_variants` sub-dict per archetype showing per-CLU
    pixel counts and climate centroids.

#### New: per-archetype rule overrides

- `ArchetypeClassification.derive_archetype_raster_map` accepts
  `rule_overrides: Dict[str, Dict[str, Any]]` — a per-archetype dict that
  deep-merges with the loaded JSON rules at call time.
- Unknown archetype keys raise a `ValueError` with the list of valid keys.
- The original rules dict is never mutated (deep-copied before merging).

#### New: climate constraints in archetype rules

- `archetype_classes.json` includes `mean_annual_precip_constraint` and
  `mean_annual_temp_constraint` fields for all 15 archetypes. Indicative ranges
  set for B1, B3, C4, D1, D2; `null` for all others.
- `archetype_classification.py` supports optional `mean_precip` and `mean_temp`
  rasters. If absent from `ras`, climate constraints are silently skipped.

#### Fix: `GeospatialProcessingUtilities` (geoprocessing_tools.py)

- **Class rename**: `GeospacialProcessingUntilities` → `GeospatialProcessingUtilities`.
- **Bug — integer overflow**: `add_two_rasters` widens integer inputs to `int32` before
  addition to prevent silent `uint8` wraparound.
- **Bug — float transform comparison**: Replaced exact `Affine !=` equality with
  `np.allclose` on the six transform coefficients.
- **Bug — double processing of reference raster**: `reproject_rasters` collapsed two
  `reproject` calls into a single pass; reference key skipped inside the loop.
- **Pitfall — geometry repair**: `make_valid()` used consistently across all methods
  (previously `buffer(0)` in two methods, `make_valid()` in one).
- **Pitfall — deprecated `unary_union`**: Replaced with `union_all()` (Shapely 2.x).
- **Pitfall — unreliable CRS equality**: `!=` replaced with `.equals()`.
- **Pitfall — missing band-dim guard**: `_as_1band` promoted to class-level `@staticmethod`.
- **Performance — eager raster loading**: `chunks="auto"` added to all
  `rxr.open_rasterio` calls.
- **Performance — unnecessary `clip_box`**: Moved inside the `mask_outside_vector` branch.
- **Missing feature**: `compress` parameter added to `clip_raster_by_vector`.

### 0.1.0

- Initial release.

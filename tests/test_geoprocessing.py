"""Tests for GeospatialProcessingUtilities on synthetic data with known outcomes.

All data are in EPSG:3035 around (X0, Y0); the study area is a 1 km square.
"""
import geopandas as gpd
import numpy as np
import pytest
import rasterio
import rioxarray as rxr
import xarray as xr
from shapely.geometry import LineString, Polygon, box

from land_archetypes import GeospatialProcessingUtilities

X0, Y0 = 4_500_000.0, 2_900_000.0
CRS = "EPSG:3035"


def _grid(values, res, x0=X0, y0=Y0 + 1000, crs=CRS, nodata=None):
    """North-up DataArray whose top-left corner is (x0, y0)."""
    arr = np.asarray(values)
    h, w = arr.shape
    da = xr.DataArray(
        arr, dims=("y", "x"),
        coords={"y": y0 - res / 2 - np.arange(h) * res, "x": x0 + res / 2 + np.arange(w) * res},
    ).rio.write_crs(crs)
    return da.rio.write_nodata(nodata) if nodata is not None else da


@pytest.fixture
def study_area(tmp_path):
    p = tmp_path / "study_area.gpkg"
    gpd.GeoDataFrame(geometry=[box(X0, Y0, X0 + 1000, Y0 + 1000)], crs=CRS).to_file(p)
    return str(p)


@pytest.fixture
def gpu(tmp_path, study_area):
    out = tmp_path / "out"
    out.mkdir()
    return GeospatialProcessingUtilities(output_path=str(out), study_area_path=study_area)


def _read(path):
    with rasterio.open(path) as ds:
        return ds.read(1), ds


class TestCreateLineBufferRaster:
    def _line(self, tmp_path, x):
        p = tmp_path / "line.gpkg"
        gpd.GeoDataFrame(geometry=[LineString([(x, Y0 - 500), (x, Y0 + 1500)])], crs=CRS).to_file(p)
        return str(p)

    def test_pixels_within_distance_are_one(self, gpu, tmp_path):
        # vertical line at x = 200 m, buffer 150 m -> covers x in [50, 350] m:
        # with all_touched the first four 100 m columns are 1, the rest 0
        gpu.create_line_buffer_raster("buf.tif", self._line(tmp_path, X0 + 200), 150, pixel_size=100)
        arr, _ = _read(f"{gpu.output_path}/buf.tif")
        assert arr.shape == (10, 10)
        assert (arr[:, :4] == 1).all()
        assert (arr[:, 4:] == 0).all()

    def test_outside_study_area_is_nodata(self, tmp_path):
        tri = tmp_path / "tri.gpkg"
        gpd.GeoDataFrame(geometry=[Polygon([(X0, Y0), (X0 + 1000, Y0), (X0, Y0 + 1000)])], crs=CRS).to_file(tri)
        out = tmp_path / "o"
        out.mkdir()
        g = GeospatialProcessingUtilities(output_path=str(out), study_area_path=str(tri))
        g.create_line_buffer_raster("buf.tif", self._line(tmp_path, X0 + 200), 150, pixel_size=100)
        arr, ds = _read(f"{out}/buf.tif")
        assert ds.nodata == 255
        assert arr[0, -1] == 255     # top-right corner lies outside the triangle
        assert arr[-1, 0] == 1       # bottom-left corner is inside and next to the line

    def test_line_outside_study_area_gives_all_zero(self, gpu, tmp_path):
        gpu.create_line_buffer_raster("buf.tif", self._line(tmp_path, X0 + 5000), 150, pixel_size=100)
        arr, _ = _read(f"{gpu.output_path}/buf.tif")
        assert (arr == 0).all()

    def test_grid_from_reference_raster(self, gpu, tmp_path):
        ref = tmp_path / "ref.tif"
        _grid(np.zeros((20, 20), dtype=np.uint8), 50).rio.to_raster(ref)
        gpu.create_line_buffer_raster("buf.tif", self._line(tmp_path, X0 + 200), 150,
                                      reference_raster_path=str(ref))
        arr, ds = _read(f"{gpu.output_path}/buf.tif")
        assert arr.shape == (20, 20)
        assert ds.res == (50.0, 50.0)

    def test_requires_grid_definition(self, gpu, tmp_path):
        with pytest.raises(ValueError, match="pixel_size"):
            gpu.create_line_buffer_raster("buf.tif", self._line(tmp_path, X0 + 200), 150)


class TestClearBufferOverlap:
    def test_zeroes_source_where_mask_active_and_keeps_nodata(self, gpu, tmp_path):
        src = _grid(np.array([[1, 1, 0, 255]], dtype=np.uint8), 100, nodata=255)
        msk = _grid(np.array([[1, 0, 1, 1]], dtype=np.uint8), 100, nodata=255)
        src.rio.to_raster(tmp_path / "src.tif")
        msk.rio.to_raster(tmp_path / "msk.tif")
        gpu.clear_buffer_overlap("res.tif", str(tmp_path / "src.tif"), str(tmp_path / "msk.tif"))
        arr, ds = _read(f"{gpu.output_path}/res.tif")
        assert arr.tolist() == [[0, 1, 0, 255]]
        assert ds.nodata == 255


class TestClipRasterByVector:
    def test_pixels_outside_polygon_are_masked_and_cropped(self, gpu, tmp_path):
        # 20 x 20 grid of 100 m covering 2 km; study area is the lower-left 1 km square
        vals = np.arange(400, dtype=np.float32).reshape(20, 20)
        _grid(vals, 100, y0=Y0 + 2000).rio.to_raster(tmp_path / "r.tif")
        gpu.clip_raster_by_vector("clip.tif", str(tmp_path / "r.tif"), all_touched=False)
        da = rxr.open_rasterio(f"{gpu.output_path}/clip.tif", masked=True).squeeze()
        assert da.shape == (10, 10)
        # top-left pixel of the clipped raster is row 10, col 0 of the source
        assert float(da.values[0, 0]) == vals[10, 0]

    def test_reprojects_output_when_requested(self, gpu, tmp_path):
        _grid(np.ones((10, 10), dtype=np.float32), 100).rio.to_raster(tmp_path / "r.tif")
        gpu.clip_raster_by_vector("clip.tif", str(tmp_path / "r.tif"), output_crs="EPSG:4326")
        with rasterio.open(f"{gpu.output_path}/clip.tif") as ds:
            assert ds.crs.to_epsg() == 4326

    def test_raster_without_crs_raises(self, gpu, tmp_path):
        da = xr.DataArray(np.ones((2, 2), dtype=np.float32), dims=("y", "x"),
                          coords={"y": [1.5, 0.5], "x": [0.5, 1.5]})
        da.rio.to_raster(tmp_path / "nocrs.tif")
        with pytest.raises(ValueError, match="no CRS"):
            gpu.clip_raster_by_vector("clip.tif", str(tmp_path / "nocrs.tif"))


class TestClipVectorByVector:
    def test_lines_clipped_to_study_area(self, gpu, tmp_path):
        p = tmp_path / "rivers.gpkg"
        gpd.GeoDataFrame(geometry=[LineString([(X0 - 500, Y0 + 500), (X0 + 1500, Y0 + 500)])],
                         crs=CRS).to_file(p)
        gpu.clip_vector_by_vector("rivers_clip.gpkg", str(p))
        out = gpd.read_file(f"{gpu.output_path}/rivers_clip.gpkg")
        assert len(out) == 1
        assert out.geometry.iloc[0].length == pytest.approx(1000)


class TestAddTwoRasters:
    def test_sum_and_threshold_mask(self, gpu, tmp_path):
        _grid(np.array([[1, 2], [3, 4]], dtype=np.float32), 100).rio.to_raster(tmp_path / "a.tif")
        _grid(np.array([[10, 20], [30, 40]], dtype=np.float32), 100).rio.to_raster(tmp_path / "b.tif")
        gpu.add_two_rasters("sum", str(tmp_path / "a.tif"), str(tmp_path / "b.tif"), CRS, min_value=20)
        da = rxr.open_rasterio(f"{gpu.output_path}/sum.tif", masked=True).squeeze()
        assert np.isnan(da.values[0, 0])                     # 11 < 20 -> masked
        assert da.values[1, 1] == 44

    def test_grid_mismatch_raises(self, gpu, tmp_path):
        _grid(np.ones((2, 2), dtype=np.float32), 100).rio.to_raster(tmp_path / "a.tif")
        _grid(np.ones((3, 3), dtype=np.float32), 100).rio.to_raster(tmp_path / "b.tif")
        with pytest.raises(ValueError):
            gpu.add_two_rasters("sum", str(tmp_path / "a.tif"), str(tmp_path / "b.tif"), CRS)


class TestReprojectRasters:
    """Documented behaviour: all layers are aligned to the reference grid at pixel_size;
    categorical layers use nearest-neighbour, continuous layers bilinear resampling."""

    @pytest.fixture
    def rasters(self):
        clc = _grid(np.repeat(np.array([[111, 211, 311, 411]], dtype=np.float32), 4, axis=0).repeat(5, axis=1), 50)
        eunis = _grid(np.where(np.arange(20) < 10, 23, 54)[None, :].repeat(4, axis=0).astype(np.float32), 50)
        ramp = _grid(np.tile(np.arange(20, dtype=np.float32) * 10, (4, 1)), 50)
        return {"clc": clc, "eunis": eunis, "imperviousness": ramp}

    def test_common_grid(self, gpu, rasters):
        out = gpu.reproject_rasters(rasters, CRS, reference_key="clc", pixel_size=100)
        ref = out["clc"]
        assert ref.rio.resolution() == (100.0, -100.0)
        for k, da in out.items():
            assert da.shape == ref.shape, k
            assert da.rio.transform() == ref.rio.transform(), k

    def test_categorical_layers_keep_class_codes(self, gpu, rasters):
        out = gpu.reproject_rasters(rasters, CRS, reference_key="clc", pixel_size=100)
        assert set(np.unique(out["clc"].values[~np.isnan(out["clc"].values)])) <= {111, 211, 311, 411}
        assert set(np.unique(out["eunis"].values[~np.isnan(out["eunis"].values)])) <= {23, 54}

    def test_continuous_layers_are_interpolated(self, gpu, rasters):
        out = gpu.reproject_rasters(rasters, CRS, reference_key="clc", pixel_size=100)
        vals = out["imperviousness"].values
        vals = vals[~np.isnan(vals)]
        # bilinear resampling produces values between the original 10-unit steps
        assert np.any(vals % 10 != 0)
        assert vals.min() >= 0 and vals.max() <= 190

    @staticmethod
    def _sparse_population(nodata=None):
        """50 m population layer with people in every other column, empty cells
        between them (like WorldPop constrained), aligned with the clc fixture."""
        vals = np.where(np.arange(20) % 2 == 0, 4.0, np.nan)[None, :].repeat(4, axis=0).astype(np.float32)
        if nodata is not None:
            vals = np.where(np.isnan(vals), nodata, vals).astype(np.float32)
        return _grid(vals, 50, nodata=nodata)

    def test_empty_cells_spread_without_zero_fill(self, gpu, rasters):
        rasters["population_density"] = self._sparse_population()
        out = gpu.reproject_rasters(rasters, CRS, reference_key="clc", pixel_size=100)
        assert np.isnan(out["population_density"].values).any()

    def test_nodata_as_zero_fills_before_resampling(self, gpu, rasters):
        rasters["population_density"] = self._sparse_population()
        out = gpu.reproject_rasters(rasters, CRS, reference_key="clc", pixel_size=100,
                                    nodata_as_zero_keys={"population_density"})
        pop = out["population_density"].values
        assert not np.isnan(pop).any()
        # every 100 m cell covers populated and empty 50 m cells: none is 0
        assert (pop > 0).all() and (pop <= 4).all()
        # layers not listed are resampled exactly as without the option
        plain = gpu.reproject_rasters(rasters, CRS, reference_key="clc", pixel_size=100)
        np.testing.assert_array_equal(out["imperviousness"].values, plain["imperviousness"].values)

    def test_nodata_as_zero_handles_numeric_nodata(self, gpu, rasters):
        rasters["population_density"] = self._sparse_population(nodata=-99999)
        out = gpu.reproject_rasters(rasters, CRS, reference_key="clc", pixel_size=100,
                                    nodata_as_zero_keys=["population_density"])
        pop = out["population_density"].values
        assert not np.isnan(pop).any() and pop.min() >= 0

    def test_nodata_as_zero_does_not_modify_input(self, gpu, rasters):
        rasters["population_density"] = self._sparse_population()
        gpu.reproject_rasters(rasters, CRS, reference_key="clc", pixel_size=100,
                              nodata_as_zero_keys={"population_density"})
        assert np.isnan(rasters["population_density"].values).any()

    def test_nodata_as_zero_rejects_unknown_and_reference_keys(self, gpu, rasters):
        with pytest.raises(KeyError, match="population_density"):
            gpu.reproject_rasters(rasters, CRS, reference_key="clc", pixel_size=100,
                                  nodata_as_zero_keys={"population_density"})
        with pytest.raises(ValueError, match="reference layer"):
            gpu.reproject_rasters(rasters, CRS, reference_key="clc", pixel_size=100,
                                  nodata_as_zero_keys={"clc"})

    def test_missing_crs_raises(self, gpu, rasters):
        e = rasters["eunis"]
        rasters["eunis"] = xr.DataArray(e.values, dims=("y", "x"),
                                        coords={"y": e.y.values, "x": e.x.values})
        with pytest.raises(ValueError, match="no CRS"):
            gpu.reproject_rasters(rasters, CRS, reference_key="clc", pixel_size=100)

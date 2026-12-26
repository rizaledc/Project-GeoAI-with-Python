"""Sample data for chapter 3 of the book "GeoAI dengan Python".

Only the study-area corners come from the paper (doi: 10.30630/joiv.7.3-2.1401).
Plots, canal, units, sample points, raster, and data cube are generated with a
fixed seed.
"""
from pathlib import Path

import numpy as np
import geopandas as gpd
import rasterio
from rasterio.features import rasterize
from rasterio.transform import from_origin
from shapely import affinity
from shapely.geometry import LineString, Point, Polygon, box

SEED = 42
UTM_EPSG = 32749
ROI_LONLAT = [
    (112.1469, -7.9308), (112.2065, -7.9308),
    (112.2065, -7.8642), (112.1469, -7.8642),
    (112.1469, -7.9308),
]
CLASS_COUNTS = {"sugarcane": 30, "other_crop": 24, "bare_soil": 24, "built_up": 7}
PIXEL_SIZE_M = 30
RASTER_ORIGIN = (626400.0, 9130560.0)
RASTER_SHAPE = (247, 221)  # rows, cols
SCALE, OFFSET = 0.0000275, -0.2


def _roi_utm():
    roi = gpd.GeoSeries([Polygon(ROI_LONLAT)], crs=4326).to_crs(UTM_EPSG)
    return roi.iloc[0]


def _plots_utm():
    """Twelve rotated sugarcane plots in a 4 x 3 grid (about 63 ha each)."""
    rng = np.random.default_rng(SEED)
    x0, y0, width_m, height_m, gap_m = 627700, 9125300, 900, 700, 100
    cells = []
    for row in range(3):
        for col in range(4):
            xmin = x0 + col * (width_m + gap_m)
            ymin = y0 + row * (height_m + gap_m)
            cells.append(box(xmin, ymin, xmin + width_m, ymin + height_m))
    center = (x0 + 2 * (width_m + gap_m), y0 + 1.5 * (height_m + gap_m))
    cells = [affinity.rotate(c, 12, origin=center) for c in cells]
    months = rng.choice([10, 11, 12], size=len(cells))
    plots = gpd.GeoDataFrame({
        "plot_id": [f"P{i + 1:02d}" for i in range(len(cells))],
        "planting_month": months.astype(int),
    }, geometry=cells, crs=UTM_EPSG)
    return plots


def _units_utm():
    """Two management units (afdeling) split along a slanted line."""
    roi = _roi_utm()
    xmin, ymin, xmax, ymax = roi.bounds
    north = Polygon([(xmin, 9126900), (xmax, 9127500), (xmax, ymax), (xmin, ymax)])
    south = Polygon([(xmin, ymin), (xmax, ymin), (xmax, 9127500), (xmin, 9126900)])
    return gpd.GeoDataFrame({"unit": ["Afdeling A", "Afdeling B"]},
                            geometry=[north.intersection(roi), south.intersection(roi)],
                            crs=UTM_EPSG)


def _canal_utm():
    line = LineString([(627000, 9129900), (629600, 9127600), (630300, 9127300), (632700, 9124400)])
    return gpd.GeoDataFrame({"name": ["primary canal"]}, geometry=[line], crs=UTM_EPSG)


def _samples_utm(plots):
    rng = np.random.default_rng(SEED + 1)
    roi = _roi_utm()
    plot_union = plots.union_all()
    outside = roi.difference(plot_union.buffer(60))
    xmin, ymin, xmax, ymax = roi.bounds
    records = []
    for label, n_points in CLASS_COUNTS.items():
        area = plot_union.buffer(-60) if label == "sugarcane" else outside
        found = 0
        while found < n_points:
            pt = Point(rng.uniform(xmin, xmax), rng.uniform(ymin, ymax))
            if area.contains(pt):
                records.append({"label": label, "geometry": pt})
                found += 1
    samples = gpd.GeoDataFrame(records, crs=UTM_EPSG)
    samples.insert(0, "sample_id", [f"S{i + 1:03d}" for i in range(len(samples))])
    return samples


def write_sample_vectors(gpkg_path):
    """Write the four vector layers (EPSG:4326) to one GeoPackage."""
    gpkg_path = Path(gpkg_path)
    if gpkg_path.exists():
        gpkg_path.unlink()
    plots = _plots_utm()
    layers = {
        "plots": plots,
        "samples": _samples_utm(plots),
        "canal": _canal_utm(),
        "units": _units_utm(),
    }
    for name, gdf in layers.items():
        gdf.to_crs(4326).to_file(gpkg_path, layer=name, driver="GPKG")
    return gpkg_path


def write_sample_landsat(tif_path):
    """Write a two-band (red, NIR) Landsat-like Level-2 window in EPSG:32749."""
    rng = np.random.default_rng(SEED + 2)
    rows, cols = RASTER_SHAPE
    transform = from_origin(*RASTER_ORIGIN, PIXEL_SIZE_M, PIXEL_SIZE_M)

    # Background: mixed crops and settlements with smooth spatial variation
    yy, xx = np.mgrid[0:rows, 0:cols]
    ndvi = 0.38 + 0.10 * np.sin(xx / 23.0) * np.cos(yy / 31.0)
    ndvi += rng.normal(0, 0.05, size=(rows, cols))

    # Sugarcane plots: NDVI depends on planting month; P07 is stressed
    plots = _plots_utm()
    month_ndvi = {10: 0.78, 11: 0.70, 12: 0.58}
    for _, plot in plots.iterrows():
        target = 0.43 if plot.plot_id == "P07" else month_ndvi[plot.planting_month]
        inside = rasterize([(plot.geometry, 1)], out_shape=(rows, cols),
                           transform=transform, fill=0, dtype="uint8").astype(bool)
        ndvi[inside] = target + rng.normal(0, 0.035, size=inside.sum())
    ndvi = np.clip(ndvi, 0.02, 0.92)

    nir = np.clip(0.24 + 0.16 * ndvi + rng.normal(0, 0.01, size=ndvi.shape), 0.05, 0.6)
    red = nir * (1 - ndvi) / (1 + ndvi)
    to_dn = lambda refl: np.round((refl - OFFSET) / SCALE).astype(np.uint16)
    red_dn, nir_dn = to_dn(red), to_dn(nir)

    # Cloud-masked corner stored as nodata (0)
    cloud = (yy - 20) ** 2 / 18 ** 2 + (xx - 190) ** 2 / 26 ** 2 < 1
    red_dn[cloud] = 0
    nir_dn[cloud] = 0

    profile = {
        "driver": "GTiff", "dtype": "uint16", "count": 2,
        "height": rows, "width": cols, "crs": f"EPSG:{UTM_EPSG}",
        "transform": transform, "nodata": 0, "compress": "deflate",
    }
    with rasterio.open(tif_path, "w", **profile) as dst:
        dst.write(red_dn, 1)
        dst.write(nir_dn, 2)
        dst.set_band_description(1, "red (B4)")
        dst.set_band_description(2, "nir (B5)")
    return Path(tif_path)


def make_ndvi_cube():
    """Monthly NDVI cube (Oct 2019 to Sep 2020) on the same 30 m grid.

    Sugarcane plots follow a simple phenology curve that starts at the
    planting month; plot P07 is stressed from January 2020 onwards. Rainy
    season months contain cloud gaps stored as NaN.
    """
    import pandas as pd
    import xarray as xr

    rng = np.random.default_rng(SEED + 3)
    rows, cols = RASTER_SHAPE
    transform = from_origin(*RASTER_ORIGIN, PIXEL_SIZE_M, PIXEL_SIZE_M)
    times = pd.date_range("2019-10-01", periods=12, freq="MS")
    yy, xx = np.mgrid[0:rows, 0:cols]
    base = 0.36 + 0.08 * np.sin(xx / 23.0) * np.cos(yy / 31.0)

    plots = _plots_utm()
    masks = [rasterize([(geom, 1)], out_shape=(rows, cols), transform=transform,
                       fill=0, dtype="uint8").astype(bool) for geom in plots.geometry]

    cube = np.empty((len(times), rows, cols), dtype=np.float32)
    for k, time in enumerate(times):
        season = 0.07 * np.cos(2 * np.pi * (time.month - 2) / 12)
        layer = base + season + rng.normal(0, 0.04, size=(rows, cols))
        for mask, (_, plot) in zip(masks, plots.iterrows()):
            months_since = (time.month - plot.planting_month) % 12
            value = 0.22 + 0.58 * np.sin(np.pi * (months_since + 0.5) / 12)
            if plot.plot_id == "P07" and time >= pd.Timestamp("2020-01-01"):
                value *= 0.62
            layer[mask] = value + rng.normal(0, 0.03, size=mask.sum())
        cloud_fraction = {11: 0.10, 12: 0.25, 1: 0.35, 2: 0.30, 3: 0.15}.get(time.month, 0.0)
        if cloud_fraction > 0:
            cy, cx = rng.uniform(0, rows), rng.uniform(0, cols)
            radius = np.sqrt(cloud_fraction * rows * cols / np.pi)
            cloud = (yy - cy) ** 2 + (xx - cx) ** 2 < radius ** 2
            layer[cloud] = np.nan
        cube[k] = np.clip(layer, 0.02, 0.92)

    x_centres = RASTER_ORIGIN[0] + (np.arange(cols) + 0.5) * PIXEL_SIZE_M
    y_centres = RASTER_ORIGIN[1] - (np.arange(rows) + 0.5) * PIXEL_SIZE_M
    return xr.DataArray(
        cube, dims=("time", "y", "x"),
        coords={"time": times, "y": y_centres, "x": x_centres},
        name="ndvi", attrs={"crs": f"EPSG:{UTM_EPSG}", "units": "unitless",
                            "source": "synthetic sample data (data contoh)"})

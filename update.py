"""Monthly update: newest satellite and rainfall data in, warnings out.

Usage: python update.py            (the month that has just ended)
       python update.py 2026-11    (a given month)
"""
import sys
import time

import numpy as np
import pandas as pd

from drought import (DATA, features, forecast, indicators, load_model,
                     read_tables)

STAC_URL = "https://planetarycomputer.microsoft.com/api/stac/v1"
RAIN_URL = "https://data.chc.ucsb.edu/products/CHIRPS/v3.0/"
SATELLITES = {"terra": "MOD13Q1", "aqua": "MYD13Q1"}
TERRA_END = pd.Period("2026-11")           # last full month of Terra
AQUA_OFFSET = {"ndvi": -0.012, "evi": -0.002, "ndwi": 0.031}
WEST, EAST, SOUTH, NORTH = 520_000, 600_000, 9_190_000, 9_250_000
BANDS = {"250m_16_days_" + k: v for k, v in {
    "NDVI": "ndvi", "EVI": "evi", "NIR_reflectance": "nir",
    "MIR_reflectance": "mir", "pixel_reliability": "rel"}.items()}


def patient(work, tries=6, pause=10):
    """Run a download again when the server is busy."""
    for attempt in range(tries):
        try:
            return work()
        except Exception:
            if attempt == tries - 1:
                raise
            time.sleep(pause * (attempt + 1))


def region_mean(values, fields, chosen, n=20):
    """Mean of the field pixels in every chosen 5 km region."""
    h, w = values.shape
    cut = np.where(fields, values, np.nan).reshape(h // n, n, w // n, n)
    seen = np.isfinite(cut).sum(axis=(1, 3))
    size = fields.reshape(h // n, n, w // n, n).sum(axis=(1, 3))
    mean = np.nansum(cut, axis=(1, 3)) / np.maximum(seen, 1)
    return np.where(seen >= 0.25 * size, mean, np.nan)[chosen]


def vegetation(month, satellite):
    """Regional NDVI, EVI, and NDWI from composites completed in a month."""
    import odc.stac
    import planetary_computer
    import pystac_client

    mask = np.load(DATA / "regions.npz")
    catalog = pystac_client.Client.open(
        STAC_URL, modifier=planetary_computer.sign_inplace)
    start = month.start_time - pd.Timedelta(days=20)
    items = {}
    for item in catalog.search(
            collections=["modis-13Q1-061"], bbox=[111.2, -7.3, 111.9, -6.8],
            datetime=f"{start:%Y-%m-%d}/{month.end_time:%Y-%m-%d}").items():
        name, day, tile = item.id.split(".")[:3]
        ends = pd.to_datetime(day, format="A%Y%j") + pd.Timedelta(days=15)
        if (name == SATELLITES[satellite] and tile == "h29v09"
                and ends.to_period("M") == month):
            items[day] = item
    rows = []
    for item in items.values():
        scene = odc.stac.load(
            [item], bands=list(BANDS), crs="EPSG:32749", resolution=250,
            x=(WEST + 1, EAST - 1), y=(SOUTH + 1, NORTH - 1),
            dtype="int16", nodata=-3000).isel(time=0).load().rename(BANDS)
        clear = scene.rel.isin([0, 1])
        b = {k: scene[k].where(clear & (scene[k] > -2000)).values / 1e4
             for k in ["ndvi", "evi", "nir", "mir"]}
        b["ndwi"] = (b["nir"] - b["mir"]) / (b["nir"] + b["mir"])
        rows.append([region_mean(b[k], mask["fields"], mask["chosen"])
                     for k in ["ndvi", "evi", "ndwi"]])
    if not rows:
        raise RuntimeError(f"no {satellite} composite for {month}")
    count = np.isfinite(rows).sum(axis=0)
    mean = np.nansum(rows, axis=0) / np.where(count > 0, count, np.nan)
    mean = dict(zip(["ndvi", "evi", "ndwi"], mean))
    if satellite == "aqua":                # brought to the scale of Terra
        mean = {k: v + AQUA_OFFSET[k] for k, v in mean.items()}
    return mean, len(rows)


def rainfall(month):
    """Regional rainfall in mm; the early version when needed."""
    import rasterio
    from rasterio.windows import from_bounds
    from scipy.interpolate import RegularGridInterpolator

    place = pd.read_csv(DATA / "regions.csv")
    name = f"chirps-v3.0.{month:%Y.%m}"
    versions = {"final": f"monthly/global/cogs/{name}.cog",
                "early": f"prelim/monthly/global/tifs/{name}.tif"}
    for version, path in versions.items():
        try:
            with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR"), \
                    rasterio.open(RAIN_URL + path) as src:
                window = from_bounds(111.0, -7.5, 112.1, -6.6,
                                     src.transform).round_offsets(
                                     ).round_lengths()
                rain = src.read(1, window=window).astype(float)
                at = src.window_transform(window)
            break
        except rasterio.errors.RasterioIOError:
            if version == "early":
                raise
    rain[rain < 0] = np.nan
    y = at.f + at.e * (np.arange(rain.shape[0]) + 0.5)
    x = at.c + at.a * (np.arange(rain.shape[1]) + 0.5)
    grid = RegularGridInterpolator((-y, x), rain)
    return grid(np.column_stack([-place.lat, place.lon])), version


def warn(tables):
    """Status and priority for the month after the newest data."""
    model, card = load_model()
    table, _ = features(indicators(tables))
    newest = table[table.month == table.month.max()]
    warning = forecast(newest, model, card)
    place = pd.read_csv(DATA / "regions.csv")
    warning = warning.merge(place, on="region")
    warning["priority"] = (warning.chance * warning.risk).round(3)
    return warning.sort_values("priority", ascending=False)


def update(month):
    """Add one month to the tables and write the warnings."""
    tables = read_tables()
    assert month <= tables["ndvi"].index[-1] + 1, "a month is missing"
    satellite = "terra" if month <= TERRA_END else "aqua"
    seen, count = patient(lambda: vegetation(month, satellite))
    for name, row in seen.items():
        tables[name].loc[month] = np.round(row, 4)
    for m in [month - 1, month]:           # the final version replaces
        rain, version = patient(lambda: rainfall(m))         # the early
        tables["rain"].loc[m] = np.round(rain, 1)
    for name, table in tables.items():
        table.to_csv(DATA / f"{name}.csv")
    warning = warn(tables)
    old = pd.read_csv(DATA / "status.csv")
    old = old[old.month != str(warning.month.iloc[0])]
    pd.concat([old, warning]).to_csv(DATA / "status.csv", index=False)
    print(f"{month}: {count} composite(s) from {satellite}, "
          f"rainfall version {version}")
    return warning


if __name__ == "__main__":
    ended = pd.Timestamp.now(tz="Asia/Jakarta").tz_localize(None)
    month = pd.Period(sys.argv[1] if len(sys.argv) > 1
                      else ended.to_period("M") - 1, "M")
    result = update(month)
    print("warnings for", result.month.iloc[0],
          result.status.value_counts().to_dict())

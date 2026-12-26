"""Early warning of agricultural drought: indicators, features, forecast.

Method: chapter 15 of "GeoAI dengan Python" (Sudianto and Pratama).
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy import stats

HERE = Path(__file__).parent
DATA, MODEL = HERE / "data", HERE / "model"
VARIABLES = ["ndvi", "evi", "ndwi", "rain"]
BASE = 2018                                # normals come from 2001 to 2018
STATUS = ["Normal", "Waspada", "Siaga", "Awas"]
STEPS = [0.2, 0.4, 0.6]                    # chance of the high level
LIMITS = {"ndvi": (0.6, 0.4), "nddi": (0.25, 0.38), "ndwi": (0.3, 0.2),
          "evi": (0.3, 0.2)}               # low | middle | high drought


def read_tables(folder=DATA):
    """One table per variable: a row per month, a column per region."""
    tables = {}
    for name in VARIABLES:
        table = pd.read_csv(folder / f"{name}.csv", index_col=0)
        table.index = pd.PeriodIndex(table.index, freq="M")
        table.columns = table.columns.astype(int)
        tables[name] = table
    return tables


def spi(rain, months, k):
    """Standardized rainfall of the last k months, from a gamma fit."""
    total = rain.rolling(k).sum().clip(lower=0.1)
    index = total * np.nan
    for month in range(1, 13):
        rows = total.index.month == month
        for region in total:
            base = total.loc[rows & (total.index.year <= BASE), region]
            shape, _, scale = stats.gamma.fit(base.dropna(), floc=0)
            chance = stats.gamma.cdf(total.loc[rows, region], shape,
                                     scale=scale)
            index.loc[rows, region] = stats.norm.ppf(
                chance.clip(0.001, 0.999))
    return index.loc[months]


def drought_level(data, limits=LIMITS):
    """Median vote of the indicators: 0 low, 1 middle, 2 high."""
    votes = []
    for name, (mild, severe) in limits.items():
        side = 1 if severe > mild else -1
        value = data[name] * side
        votes.append(np.where(value.isna(), np.nan,
                              1.0 * (value >= mild * side)
                              + (value >= severe * side)))
    votes = np.stack(votes)
    middle = np.full(votes.shape[1:], np.nan)
    enough = np.isfinite(votes).sum(axis=0) >= len(limits) - 1
    middle[enough] = np.nanmedian(votes[:, enough], axis=0)
    return pd.DataFrame(middle, data["ndvi"].index,
                        data["ndvi"].columns).round()


def indicators(tables):
    """Everything the model needs, from the four stored tables."""
    data = {k: tables[k] for k in ["ndvi", "evi", "ndwi"]}
    data["nddi"] = ((data["ndvi"] - data["ndwi"])
                    / (data["ndvi"] + data["ndwi"]))
    months = data["ndvi"].index
    data |= {f"spi{k}": spi(tables["rain"], months, k) for k in [1, 3, 6]}
    data["rain"] = tables["rain"].loc[months]
    data["level"] = drought_level(data)
    return data


def features(data):
    """One row per region and month; the target is the level a month on."""
    known = {k: v.ffill(limit=3) for k, v in data.items()}  # past only
    months = data["level"].index
    goal, past, columns = months + 1, months.year <= BASE, {}
    for name, value in known.items():
        columns[name] = value
        columns |= {f"{name}_{k}": value.shift(k) for k in [1, 2]}
        usual = value[past].groupby(months[past].month).mean()
        columns[name + "_gap"] = (
            value - usual.loc[months.month].set_axis(months))
        columns[name + "_goal"] = usual.loc[goal.month].set_axis(months)
    for name in ["level", "spi3", "ndvi"]:         # state of the whole area
        mean = known[name].mean(axis=1)
        columns[name + "_area"] = known["level"].mul(0).add(mean, axis=0)
    regions = data["level"].columns
    table = pd.DataFrame({k: v.values.ravel() for k, v in columns.items()})
    angle = np.repeat(2 * np.pi * goal.month / 12, len(regions))
    table["sin"], table["cos"] = np.sin(angle), np.cos(angle)
    names = list(table)
    table["month"] = np.repeat(goal, len(regions))
    table["region"] = np.tile(regions, len(months))
    table["target"] = data["level"].shift(-1).values.ravel()
    return table.dropna(subset=names), names


def load_model(folder=MODEL):
    """The saved model with its card."""
    card = json.loads((folder / "card.json").read_text())
    return joblib.load(folder / card["file"]), card


def forecast(table, model, card):
    """Chance of the high level and the status of every row."""
    chance = model.predict_proba(table[card["features"]])[:, 2]
    result = table[["month", "region"]].copy()
    result["chance"] = chance.round(3)
    result["status"] = np.array(STATUS)[np.digitize(chance, STEPS)]
    return result

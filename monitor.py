"""Watch the inputs and the warnings of the system.

Usage: python monitor.py
"""
import pandas as pd

from drought import BASE, DATA, indicators, read_tables
from train import score


def season_shift(tables, months=(7, 8, 9, 10)):
    """Dry-season mean of each input, in standard deviations from normal."""
    shift = {}
    for name, table in tables.items():
        rows = table[table.index.month.isin(months)]
        yearly = rows.groupby(rows.index.year).mean().mean(axis=1)
        normal = yearly.loc[2001:BASE]
        shift[name] = (yearly - normal.mean()) / normal.std()
    return pd.DataFrame(shift).T


def warning_scores(status, level):
    """Compare past warnings with what the satellites saw afterwards."""
    status = status.assign(month=pd.PeriodIndex(status.month, freq="M"))
    seen = level.stack().rename("level")
    seen.index.names = ["month", "region"]
    both = status.merge(seen.reset_index(), on=["month", "region"])
    said = both.status.isin(["Siaga", "Awas"]) * 2
    return score(both.level, said)


if __name__ == "__main__":
    tables = read_tables()
    data = indicators(tables)
    shift = season_shift({k: data[k] for k in ["ndvi", "evi", "ndwi"]})
    print(shift.iloc[:, -4:].round(1).to_string())
    status = pd.read_csv(DATA / "status.csv")
    print("warnings so far:", warning_scores(status, data["level"]))

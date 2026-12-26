"""Train the warning model and write its card.

Usage: python train.py 2025    (last year used for training)
"""
import hashlib
import json
import sys
from datetime import date

import joblib
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score, precision_score, recall_score

from drought import MODEL, features, indicators, read_tables


def new_forest():
    return RandomForestClassifier(
        300, min_samples_leaf=3, class_weight="balanced", n_jobs=-1,
        random_state=42)


def score(truth, guess):
    """How well the high level is announced a month before."""
    high, said = truth == 2, guess == 2
    return {"f1": round(f1_score(high, said, average="macro"), 3),
            "found": round(recall_score(high, said), 3),
            "right": round(precision_score(high, said), 3),
            "cases": int(len(truth))}


def test_scores(table, names, tests):
    """Scores on years that come after the training years."""
    year, result = table.month.dt.year, {}
    for last, first, end in tests:
        model = new_forest().fit(table[year <= last][names],
                                 table[year <= last].target)
        rows = table[year.between(first, end)]
        label = f"{first}-{end}" if end > first else f"{end}"
        result[label] = {
            "trained_to": last, **score(rows.target,
                                        model.predict(rows[names]))}
    return result


def save(model, names, last, scores, version, folder=MODEL):
    """The model file and a card that says what it is."""
    folder.mkdir(exist_ok=True)
    path = folder / f"drought_v{version}.joblib"
    joblib.dump(model, path, compress=3)
    card = {
        "file": path.name, "version": version,
        "created": f"{date.today()}",
        "purpose": "chance of high agricultural drought one month ahead",
        "area": "Blora, Tuban, Bojonegoro; 121 regions of 5 km",
        "trained_on": f"2001-{last}",
        "features": names, "scores": scores,
        "limits": "not for other areas or for single fields",
        "scikit_learn": sklearn.__version__,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    (folder / "card.json").write_text(json.dumps(card, indent=1))
    return card


if __name__ == "__main__":
    last = int(sys.argv[1])
    table, names = features(indicators(read_tables()))
    table = table.dropna()
    scores = test_scores(table, names, [(2018, 2021, 2025),
                                        (2025, 2026, 2026)])
    rows = table[table.month.dt.year <= last]
    model = new_forest().fit(rows[names], rows.target)
    card = save(model, names, last, scores, "2.0")
    print(card["file"], card["scores"])

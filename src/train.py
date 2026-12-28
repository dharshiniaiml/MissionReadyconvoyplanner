"""Train, test on unseen engines, and export the model for the browser demo.

Run:  python -m src.train
"""
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .features import FEATURES, SENSORS, load, test_table, training_table
from .model import expand, fit, p_complete

ROOT = Path(__file__).resolve().parents[1]
HORIZONS = [10, 20, 30, 50, 75, 100]


def age_only(train_life, age, h):
    """Today's rule of thumb: of past engines that got this far, how many went H further?"""
    alive = (train_life[None, :] >= age[:, None])
    on = (train_life[None, :] >= (age + h)[:, None])
    return (on.sum(1) + 1) / (alive.sum(1) + 2)


def score(y, p):
    return {"brier": round(float(brier_score_loss(y, p)), 4),
            "auc": round(float(roc_auc_score(y, p)), 4)}


def backtest(p, q, age, left, h, need=8, fleet=20, trials=5000, seed=11):
    """Draw random fleets of test engines, send `need`, count what really happened."""
    rng = np.random.default_rng(seed)
    out = {k: [] for k in ("random", "least_used", "logistic", "missionready")}
    for _ in range(trials):
        f = rng.choice(len(left), fleet, replace=False)
        picks = {"random": f[:need], "least_used": f[np.argsort(age[f])[:need]],
                 "logistic": f[np.argsort(-q[f])[:need]],
                 "missionready": f[np.argsort(-p[f])[:need]]}
        for k, s in picks.items():
            out[k].append(int((left[s] < h).sum()))
    return {k: {"breakdowns_per_mission": round(float(np.mean(v)), 3),
                "missions_with_no_breakdown": round(float(np.mean(np.array(v) == 0)), 4)}
            for k, v in out.items()}


def export_trees(model):
    trees = []
    for (t,) in model._predictors:
        n = t.nodes
        trees.append([[int(a), float(b), int(l), int(r)] if not leaf else [-1, float(v), 0, 0]
                      for a, b, l, r, leaf, v in zip(n["feature_idx"], n["num_threshold"],
                                                     n["left"], n["right"], n["is_leaf"], n["value"])])
    return {"base": float(np.ravel(model._baseline_prediction)[0]), "trees": trees}


def main():
    x, left, unit = training_table()
    life = load("train").groupby("unit").size().to_numpy()

    # 1. Cross-validation, whole engines held out so no engine is in both sides.
    oof = {h: np.zeros(len(x)) for h in HORIZONS}
    for tr, va in GroupKFold(5).split(x, groups=unit):
        m = fit(x[tr], left[tr])
        for h in HORIZONS:
            oof[h][va] = p_complete(m, x[va], h)
    cv = {h: score(left >= h, oof[h]) for h in HORIZONS}

    # 2. Final fit, then the official test engines, looked at once.
    model = fit(x, left)
    logit = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)).fit(*expand(x, left))
    xt, lt = test_table()
    test, pooled = {}, []
    for h in HORIZONS:
        y, p = lt >= h, p_complete(model, xt, h)
        pooled += list(zip(p, y))
        test[h] = {"completed": int(y.sum()), "missionready": score(y, p),
                   "logistic": score(y, p_complete(logit, xt, h)),
                   "age_only": score(y, age_only(life, xt[:, 0], h))}
    pooled = np.array(pooled, float)
    bins = []
    for a, b in [(0, .1), (.1, .3), (.3, .5), (.5, .7), (.7, .9), (.9, 1.01)]:
        s = pooled[(pooled[:, 0] >= a) & (pooled[:, 0] < b)]
        if len(s):
            bins.append({"from": a, "to": min(b, 1), "n": len(s),
                         "said": round(s[:, 0].mean(), 3), "happened": round(s[:, 1].mean(), 3)})
    plan = {h: backtest(p_complete(model, xt, h), p_complete(logit, xt, h), xt[:, 0], lt, h)
            for h in (30, 50, 75)}

    report = {"dataset": "NASA C-MAPSS FD001", "train_engines": 100, "test_engines": 100,
              "cross_validation": cv, "test": test, "calibration": bins, "fleet_backtest": plan}
    (ROOT / "results.json").write_text(json.dumps(report, indent=2))

    # 3. Everything the browser needs.
    fresh = np.median(x[x[:, 0] <= 40], axis=0)
    worn = np.median(x[left <= 10], axis=0)
    logs = load("test")
    fleet = [{"id": int(u), "x": [float(f"{v:.7g}") for v in xt[i]], "left": int(lt[i]),
              "s": {k: [round(v, 3) for v in g[k].rolling(5, min_periods=1).mean().iloc[::3]]
                    for k in ("s4", "s11", "s12")}}
             for i, (u, g) in enumerate(logs.groupby("unit"))]
    # Reference answers, so a test can prove the browser copy matches Python.
    check = [[float(p_complete(model, np.array(fleet[i]["x"]), h)[0]) for h in (10, 50, 100)] for i in range(100)]
    blob = {"model": export_trees(model), "features": FEATURES, "sensors": SENSORS,
            "fresh": fresh.tolist(), "worn": worn.tolist(), "fleet": fleet, "check": check,
            "report": report}
    (ROOT / "docs" / "model.js").write_text("window.MR=" + json.dumps(blob, separators=(",", ":")) + ";\n")
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()

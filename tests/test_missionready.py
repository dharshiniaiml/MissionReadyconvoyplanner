import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from src.features import FEATURES, load, test_table as held_out, training_table, vehicle_features
from src.model import expand

ROOT = Path(__file__).resolve().parents[1]


def blob():
    return json.loads((ROOT / "docs/model.js").read_text()[len("window.MR="):].rstrip(";\n"))


def test_features_use_only_the_past():
    log = load("train").query("unit == 1")
    changed = log.copy()
    changed.loc[changed.cycle > 60, "s4"] = 9999
    a, b = (vehicle_features(d[d.cycle <= 60]) for d in (log, changed))
    assert np.array_equal(a, b)


def test_training_table_matches_single_vehicle_path():
    x, left, unit = training_table()
    i = np.flatnonzero(unit == 3)[50]
    log = load("train").query("unit == 3")
    age = len(log) - left[i]
    np.testing.assert_allclose(x[i], vehicle_features(log[log.cycle <= age]))


def test_refuses_short_history():
    with pytest.raises(ValueError):
        vehicle_features(load("train").query("unit == 1").head(5))


def test_labels():
    x, y = expand(np.zeros((500, len(FEATURES))), np.full(500, 40))
    assert np.array_equal(y == 1, x[:, -1] <= 40)


def test_held_out_shape():
    x, left = held_out()
    assert x.shape == (100, len(FEATURES)) and len(left) == 100


@pytest.mark.skipif(not shutil.which("node"), reason="node not installed")
def test_browser_model_matches_python_and_never_rises_with_length():
    js = """
    const fs=require('fs'),E=require('./docs/engine.js');global.window={};eval(fs.readFileSync('docs/model.js','utf8'));
    const M=window.MR;let gap=0,rise=0;
    M.fleet.forEach((f,i)=>{[10,50,100].forEach((h,k)=>gap=Math.max(gap,Math.abs(E.chance(M.model,f.x,h)-M.check[i][k])));
      let last=2;for(let h=1;h<=120;h++){const p=E.chance(M.model,f.x,h);rise=Math.max(rise,p-last);last=p}});
    const r=E.plan([.9,.1,.5,.7],2,1);console.log(JSON.stringify({gap,rise,go:r.go,fix:r.fix}))"""
    out = json.loads(subprocess.run(["node", "-e", js], cwd=ROOT, capture_output=True, text=True, check=True).stdout)
    assert out["gap"] < 1e-6
    assert out["rise"] < 1e-9
    assert out["go"] == [0, 3] and out["fix"] == [1]


def test_results_beat_the_usage_rule():
    r = json.loads((ROOT / "results.json").read_text())
    for h in r["test"].values():
        assert h["missionready"]["brier"] < h["age_only"]["brier"]
    assert blob()["report"]["test"] == r["test"]

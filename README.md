# MissionReady

**An AI convoy planner that asks: will this vehicle finish the mission?**

Set the mission length, the trucks needed and the workshop bays. The model picks the convoy. Run the mission and see what really happened to those engines.

<a href="https://dharshiniaiml.github.io/MissionReadyconvoyplanner/"><img src="assets/preview.gif" width="100%" alt="Choosing trucks for a mission and running it. Open the live demo."></a>

<p align="center"><a href="https://dharshiniaiml.github.io/MissionReadyconvoyplanner/"><img src="assets/open-demo.svg" height="52" alt="Plan a convoy"></a></p>

It runs in the browser, on a phone or computer. Nothing to install.

| How 8 of 20 vehicles were chosen (75 cycles) | Missions with no breakdown | Breakdowns per mission |
|---|---|---|
| Random | 0.8% | 3.44 |
| Least-used first | 45.2% | 0.94 |
| Logistic regression | 89.5% | 0.13 |
| **MissionReady** | **95.4%** | **0.06** |

5,000 random fleets drawn from 100 held-out test engines. Read the [problem statement](PROBLEM_STATEMENT.md) for the full case.

## Things to try in the demo

1. Press **Run the mission** and compare with choosing the least-used trucks.
2. Drag mission length from 30 to 120 and watch the convoy change.
3. Tap a weak truck, add it to the convoy, and see the overall chance fall.
4. Drag **Try a different condition** to see the same truck overhauled or worn out.

## How it works

```mermaid
flowchart LR
  A[Sensor logs] --> B[Recent level and trend for 14 sensors]
  B --> C[Boosted trees]
  M[Mission length] --> C
  C --> D[Chance of finishing]
  D --> E[Convoy, reserve, workshop]
  E --> F[Officer accepts or overrules]
```

- **Model:** scikit-learn `HistGradientBoostingClassifier`, 160 trees. Mission length is an input, with a constraint so longer missions never look safer.
- **No leakage:** cross-validation keeps whole engines apart, and features use only past readings.
- **In the browser:** the trees are exported to JSON and run by `docs/engine.js`. A test checks that its answers match Python.

## Prediction quality on 100 unseen engines

Brier score: lower is better.

| Mission (cycles) | MissionReady | Logistic regression | Usage only |
|---|---|---|---|
| 10 | **0.020** | 0.053 | 0.041 |
| 20 | **0.027** | 0.057 | 0.093 |
| 30 | **0.022** | 0.025 | 0.149 |
| 50 | **0.018** | 0.020 | 0.155 |
| 75 | **0.038** | 0.058 | 0.162 |
| 100 | **0.091** | 0.108 | 0.147 |

## Run it yourself

```bash
pip install -r requirements.txt
python -m src.train      # retrains, rewrites results.json and docs/model.js
python -m pytest -q
```

## Limits

- The data is simulated jet engines, not Army vehicles. The method transfers. The trained model does not.
- FD001 has one operating condition and one failure type. It is the easiest of NASA's four sets.
- The backtest redraws the same 100 engines, so its 5,000 fleets are not independent evidence.
- It is too cautious on long missions. At 75 cycles it gave its convoys a 68% average chance of zero breakdowns, and 95% had none.
- The convoy figure assumes vehicles fail independently.
- Sensor explanations show what the model reacted to, not a confirmed fault.

## Files

| Path | What it is |
|---|---|
| `docs/` | Interactive demo |
| `src/features.py` | Sensor logs to features |
| `src/model.py` | The model |
| `src/train.py` | Training, testing, export |
| `tests/` | Seven checks |
| `results.json` | Every reported number |
| `data/` | NASA C-MAPSS FD001 |

## Data

A. Saxena, K. Goebel, D. Simon, N. Eklund, "Damage Propagation Modeling for Aircraft Engine Run-to-Failure Simulation", PHM 2008. Published by the NASA Prognostics Center of Excellence.

## More of my projects

[Hospital readmission risk](https://github.com/dharshiniaiml/Hospital-readmission-risk) · [Blood cell counter](https://github.com/dharshiniaiml/Blood-cell-counter) · [Dengue early warning](https://github.com/dharshiniaiml/Dengue-early-warning) · [All projects](https://github.com/dharshiniaiml/dharshiniaiml)

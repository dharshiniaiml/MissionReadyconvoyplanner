# MissionReady: will this vehicle finish the mission?

**Theme:** Defence Systems (also fits Logistics)

## Problem statement

> Before a convoy leaves, a maintenance officer must choose which vehicles go, which stay, and which get the few workshop bays available. Usage hours and fixed service dates do not show which engine is about to fail. How might we use sensor data to give each vehicle an honest chance of completing *this specific mission*, and turn those chances into a convoy and workshop plan the officer can question and overrule?

## Why it matters

A breakdown on a supply route can stop the vehicles behind it and expose the crew. The workshop queue makes each wrong choice expensive. India's national auditor (CAG, Report 36 of 2016) found:

| Vehicle | Overhaul norm | Longest reported |
|---|---|---|
| BMP infantry combat vehicle | 153 days | 1,512 days |
| T-72 tank | 144 days | 836 days |

These figures cover 2010-11 to 2015-16. They show how costly a bay can be. They are not a claim about today's backlog.

## The gap

Most predictive maintenance tools estimate how much life is left. A commander asks something else: *can it do 75 cycles, starting now?* A single "days left" number hides the uncertainty and does not choose a convoy.

## Our solution

1. **Predict.** One model takes sensor levels, sensor trends and mission length, and returns the chance of finishing. A longer mission can never score safer than a shorter one.
2. **Plan.** It ranks the fleet, fills the convoy and sends the weakest vehicles to the open bays.
3. **Explain.** It shows which readings pulled a vehicle down.
4. **Overrule.** The officer can swap any vehicle and see the convoy's chance change at once.

It runs in the browser with no server, so it can work without a network.

## Evidence so far

Tested on 100 engines the model never saw (NASA C-MAPSS FD001). We drew 5,000 random fleets of 20, sent 8 for 75 cycles, and checked what really happened.

| How the 8 were chosen | Missions with no breakdown |
|---|---|
| Random | 0.8% |
| Least-used first | 45.2% |
| Logistic regression | 89.5% |
| **MissionReady** | **95.4%** |

## What is new here

- Mission length is an input to the model, not a threshold added afterwards.
- We measure missions completed, as well as prediction error.
- We state where it is wrong. See "Limits" in the README.

## Next step

Replace simulated engine data with OBD-II or CAN-bus logs from a real truck or bus fleet, then retrain and test again. A college or state transport fleet is a practical first pilot.

## 60-second pitch

"Eight trucks have to leave tonight. You have twenty. Which eight? Today the safe-looking answer is the ones with the least use. We tested that rule on engines with known outcomes. Fewer than half the missions finished without a breakdown. MissionReady reads the sensors and asks one question: will this vehicle finish this mission? On the same engines, 95 out of 100 missions had no breakdown. The officer can see why, and can overrule it. This is simulated engine data today. Our next step is a real fleet."

## Questions judges may ask

**Is this Army data?** No. It is public NASA simulation data. The method transfers. The trained model must be retrained.

**Why not deep learning?** With 100 training engines, boosted trees train in seconds, run offline in a browser and are easier to inspect.

**Does it really beat something simple?** Yes, modestly. Logistic regression reaches 89.5% against our 95.4% at 75 cycles. At 30 and 50 cycles the two are level.

**What if it is wrong?** On long missions it errs towards caution. The officer makes the final decision.

## Sources

- CAG press release, Report No. 36 of 2016: https://cag.gov.in/uploads/PressRelease/PR-Press-Release-Report-No-36-of-2016-05f6063e6d5a396-18287449.pdf
- T-72 norm of 144 days: Millennium Post, 11 March 2017, reporting the same audit
- A. Saxena, K. Goebel, D. Simon, N. Eklund, "Damage Propagation Modeling for Aircraft Engine Run-to-Failure Simulation", PHM 2008

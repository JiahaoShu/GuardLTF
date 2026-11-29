# Method and code map

This page maps the components of the technical report (Section 3, Fig. 1) to the code. Every parameter of the
decision layer is in [`configs/guardltf.yaml`](../configs/guardltf.yaml) with its unit and meaning; the groups of that
file follow the components below.

## Components

At each replan the frozen LTF planner produces the *nominal plan* and a BEV map; the road-boundary-aware decoder
produces the *refined plan* from the same backbone features. The decision layer selects one plan and passes it to the
controller.

| Component of the report | Module | Config group |
|---|---|---|
| Frozen LTF planner: the driven plan representation, reading its output | `guardltf/planner.py` | `planner` |
| BEV map: off-road and vehicle maps, the vehicle footprint, the lead vehicle in the lane ahead (the *strip*) | `guardltf/bev.py` | `strip` |
| Road-boundary-aware decoder: the second decoder next to the public one | `guardltf/planner.py` | `decoder_gate.weights` |
| Decoder gate: first replan, proximity gate, speed gate | `guardltf/decoder_gate.py` | `decoder_gate` |
| Moving-safety module: stop behind a lead vehicle and ahead of a road user in the planned footprint | `guardltf/moving_safety.py` | `moving_safety.lead_stop` |
| Moving-safety module: guard on the predicted road | `guardltf/road_guard.py` | `safeguards` |
| Moving-safety module: braking cap | `guardltf/moving_safety.py` | `moving_safety.braking_cap` |
| Moving-safety module: launch for rolling starts | `guardltf/standstill.py` | `moving_safety.rolling_launch` |
| Moving-safety module: pace gain | `guardltf/moving_safety.py` | `moving_safety.pace_gain` |
| Standstill module: hold, release and launch | `guardltf/standstill.py` | `standstill` |
| Standstill module: free-space creep, creep behind a far lead | `guardltf/standstill.py` | `standstill` |
| Near-field detector | `guardltf/detector.py` | `detector` |
| Planner gate: whether the standstill module owns a replan | `standstill.owns_replan`, `standstill.leaves_replan` | |
| Targeted checks (Appendix C): turn-follow exemption and latches of the decoder gate, rotation cap after the hand-over, hold at a dead end, close-up to a standing lead, drift correction beside a vehicle | `guardltf/decoder_gate.py`, `guardltf/road_guard.py`, `guardltf/targeted_checks.py` | `decoder_gate`, `safeguards`, `moving_safety.close_up`, `moving_safety.drift_correction` |
| Plans in the rig frame and in the local frame (cutting, re-timing, creep and launch profiles) | `guardltf/plans.py` | |
| Per-scene state and the sequence of one replan | `guardltf/decision_layer.py`, `guardltf/replan.py` | |
| AlpaSim driver service | `guardltf/alpasim/` | |

The *basic safeguards* of the report are the hold of a standing car, its release once the lead vehicle has moved away,
the stop behind a lead vehicle or a crossing road user, and the guard on the predicted road. GuardLTF (safeguards) is
the frozen planner with only these; GuardLTF (lite), the entry with which the team took first place, has the hold,
the release and the road guard.

## One replan

The driver replans every 0.5 s. `GuardLTFDriverMixin._replan` (`guardltf/alpasim/mixin.py`) runs one replan in three
steps, under one lock per scene:

1. **Before the planner runs** (`DecisionLayer.replanning`): the planner gate decides from the earlier replans whether
   the standstill module owns this replan (a held car) and whether the moving-safety module may stop the car.
2. **Plan stage, in the rig frame** (`DecisionLayer.forwards` and `after_plan`):
   1. the decoder gate chooses the decoder, and the planner runs with it;
   2. the driven plan representation is selected and the BEV maps are read;
   3. the guard on the predicted road checks the plan and, if it leaves the road, replaces it by the closest candidate
      that stays on it;
   4. the moving-safety module shortens the plan behind a lead vehicle or ahead of a crossing road user.
3. **Serve stage, in the local frame** (`DecisionLayer.serve`):
   1. the standstill module decides for a car that stood at the hand-over: hold, creep (with the near-field detector),
      release, launch; a rolling start may get its launch;
   2. for a car that drives the planner's plan: close-up, hold at a dead end, braking cap, pace gain.

An internal error in a module leaves the plan as it was before that module; a failing gate selects the nominal plan,
and a failing detector leaves the basic creep of 1 m.

## Training code

| Component | Code | Page |
|---|---|---|
| Road-boundary-aware decoder: boundary hinge, road-user hinge, the preliminary, intermediate and final decoder, weight interpolation (Table 4) | `guardltf/training/decoder/` | [`training.md`](training.md#road-boundary-aware-decoder) |
| Near-field detector: data set, training, evaluation, export (Table 5) | `guardltf/training/detector/` | [`training.md`](training.md#near-field-detector) |
| Metrics, paired comparison, scene lists (Appendix A) | `guardltf/evaluation/`, `splits/` | [`evaluation.md`](evaluation.md) |

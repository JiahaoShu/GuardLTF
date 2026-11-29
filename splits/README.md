# Scene lists

The scene sets of the report (Appendix A) and the log lists of the near-field detector. Each scene list has one
scene id per line, sorted.

| File | Scenes | Use |
|---|---:|---|
| `validation.txt` | 3,625 | the validation set: every table and paired comparison of the report on local scenes |
| `development.txt` | 7,521 | the development scenes: diagnosis, gates of the preliminary decoder, rollouts for the final decoder |
| `rejected.txt` | 71 | scenes of the original lists that the simulator rejects (21 validation, 50 development); for the record |

The files contain scene ids and log names only: no sensor data, maps, trajectories or results. A scene id is

    <nuPlan log name>-<16 hex digits>      for example  2021.05.25.14.24.08_veh-25_00934_01067-42c1346e9b585c5b

and refers to a scene of the public AlpaSim nuPlan scene packages (Hugging Face dataset
`OpenDriveLab/AlpasimChallenge2026_nuplan_track`). The nuPlan log name is
`<date and time>_veh-<vehicle>_<start>_<end>`. We call `<date and time>_veh-<vehicle>` the *recording session*: one
drive of one vehicle, which nuPlan stores as several log files. `guardltf.evaluation.results.session_of` derives it.

## Valid scenes

The original lists have 3,646 and 7,571 scenes. For 21 and 50 of them the simulator stops before the rollout starts
(71 scenes; 70 because the route fails the simulator's sanity check, "route folds back on itself", and one with an
indexing error). These scenes have no metrics in any run of any configuration, so the filter is a property of the scene
and of the simulator version (see `docs/evaluation.md`), not of the driver. They are listed in `rejected.txt` and are
in neither list. `guardltf.evaluation.results` applies the same rule to any run: a result is valid if it has a score
and an `offroad` metric.

## How the validation set was chosen

Our pool of locally renderable scenes of the public packages has 10,940 scenes from 44 recording sessions in four
cities. The sessions were divided into two groups by a rule that depends only on their names: within each city the
sessions are ordered by a salted SHA-256 hash of the session name and assigned alternately to the two groups. This
gives 23 and 21 sessions. The validation set is every pool scene of the 21 sessions of the second group that was not
already a development scene at that time: 4,754 minus 1,108 scenes, 3,646 before and 3,625 after the validity filter.

| City | Validation sessions | Validation scenes |
|---|---:|---:|
| Las Vegas | 10 | 814 |
| Boston | 5 | 1,098 |
| Pittsburgh | 5 | 1,035 |
| Singapore | 1 | 678 |

## What the two lists share

Checked on the files (`tests/test_evaluation.py` repeats the check):

* **No scene is in both lists.**
* The lists are *not* disjoint by recording session or by log file. 1,214 of the 7,521 development scenes come from
  the 21 validation sessions (they were drawn before the sessions were divided), and 50 of the 59 log files of the
  validation set also contain development scenes. The other 6,307 development scenes come from the 23 sessions
  without a validation scene; the rollouts for the final decoder come from these sessions.

The 1,214 scenes are the "development scenes whose log files are excluded from the training of both decoders" of the
report (Appendix C). To list them:

```python
from guardltf.evaluation.results import read_scene_list, session_of

validation_sessions = {session_of(s) for s in read_scene_list("splits/validation.txt")}
shared = [s for s in read_scene_list("splits/development.txt") if session_of(s) in validation_sessions]
```

## Log lists of the near-field detector

`detector_train_logs.txt`, `detector_val_logs.txt` and `detector_test_logs.txt` list the log files on which the
near-field detector is trained, selected and tested: one nuPlan log name per line, sorted; 54, 46 and 47 log files.
The detector's data are split by log file, so that no log file contributes to two splits (`docs/training.md`).

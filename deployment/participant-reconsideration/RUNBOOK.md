# Local recipient-reconsideration experiment

Primary MAB participant is the retained **moderate** score calibration. The
combined_always assistant is unchanged. The four response mechanisms are legacy,
own immediate, own half-life 5, and own half-life 20. TBS runs alongside MAB using
its retained participant and public contextual observer. See DESIGN.md for
the recipient signal equations, matching, controls and interpretation limits.

From the project directory, initial local run or resume:

```bash
cd "/Users/martinlopeznores/Desktop/Irena Danilovska"
export RECON_WORKERS=4
set -o pipefail
caffeinate -i bash deployment/participant-reconsideration/run_local.sh 2>&1 | tee -a deployment/participant-reconsideration/local-run.log
```

The saved `local-run.txt` belongs to this new experiment. It does not replace
the dual-participant pointer. The runner resumes its own sealed checkpoints;
after preparation it uses the archived package copy of the experiment and
original runtime, preserving reproducibility if the main working tree evolves.
Do not edit the archived code or frozen inputs. The source remains available
at the original dual-participant run, but resuming the new package does not
require reading those old trajectories again.

For explicit engineering validation before a scientific run:

```bash
.venv/bin/python -B -m unittest discover -s deployment/participant-reconsideration -p 'test_*.py' -v
.venv/bin/python -B -u deployment/participant-reconsideration/reconsideration_study.py --engineering --output-dir deployment/participant-reconsideration/validation/engineering --workers 4
```

Full scientific scope: 60 people x six paired repetitions=360 jobs,122 sessions
per job, 43,920 full sessions. Full replay takes approximately another calculation
pass. A measured engineering job should be used for runtime estimates. There
is no external model service, network or fitting dependency for the experiment.

Run the calculation from a normal Mac terminal and leave that window open.
Starting it through a short-lived tool session does not guarantee that background
processes will survive that session. Completed checkpoints remain resumable.

Monitor from the project directory using the coordinator lock and log activity:

```bash
bash deployment/participant-reconsideration/check_local.sh
```

A held lock indicates a process owns the run; advancing job counts and fresh
Completed/Replayed messages establish progress. A saved running flag alone is
not proof that the process is still alive. During verification the job count
stays360 while Replayed messages continue. A completed verified run needs no lock.

For raw progress or a live log:

```bash
cat "$(cat deployment/participant-reconsideration/local-run.txt)/status.json"
tail -n 15 deployment/participant-reconsideration/local-run.log
tail -f deployment/participant-reconsideration/local-run.log
```

Completion requires status complete, verified true and 360 fully replayed jobs.
Read REPORT.txt for main contrasts and summary.json for paired mechanism changes,
specificity, harm/help, exposure and profiles. Improvements remain conditional on
the authored response mechanisms. The unassisted moderate actor is unchanged.

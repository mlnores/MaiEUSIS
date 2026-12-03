#!/usr/bin/env bash
# Operational monitor only; does not change frozen experiment code or results.
set -euo pipefail
cd "$(dirname "$0")/../.."
"$PWD/.venv/bin/python" -B - <<'PY'
import datetime,fcntl,json,pathlib
pointer=pathlib.Path('deployment/participant-reconsideration/local-run.txt')
if not pointer.exists():
    raise SystemExit('No local run has been recorded.')
root=pathlib.Path(pointer.read_text().strip())
if not (root/'status.json').exists():
    raise SystemExit('Run preparation has not yet written status.json; inspect the preparation log.')
status=json.load(open(root/'status.json'))
locked=False
with (root/'.runner.lock').open('a') as handle:
    try:
        fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:
        locked=True
    else:
        fcntl.flock(handle,fcntl.LOCK_UN)
now=datetime.datetime.now().astimezone()
log=pathlib.Path('deployment/participant-reconsideration/local-run.log')
print('Run:',root)
if status.get('status')=='complete' and status.get('verified'):
    print('COMPLETE AND VERIFIED.')
elif locked:
    print('COORDINATOR LOCK HELD: a process owns the run. Check that progress keeps advancing.')
else:
    print('NOT RUNNING: no process holds the coordinator lock. Resume from a normal Mac terminal.')
print('Saved status:',status['status'],'| jobs:',str(status['completed_jobs'])+'/'+str(status['total_jobs']),'| verified:',status['verified'])
print('Checkpoint files:',len(list((root/'jobs').glob('*.json.gz'))))
if log.exists():
    print('Last log activity:',datetime.datetime.fromtimestamp(log.stat().st_mtime).astimezone().isoformat(timespec='seconds'))
    print('Seconds since log activity:',round(now.timestamp()-log.stat().st_mtime))
    print('Recent log lines:')
    print('\n'.join(log.read_text().splitlines()[-6:]))
PY

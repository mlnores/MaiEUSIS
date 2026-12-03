#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
"${STYLE_PY:-$PWD/.venv/bin/python}" -B - <<'PY'
import datetime,fcntl,json,pathlib
pointer=pathlib.Path('deployment/proactive-style-pilot/local-run.txt')
if not pointer.exists():raise SystemExit('No local pilot has been recorded.')
root=pathlib.Path(pointer.read_text().strip())
if not (root/'status.json').exists():raise SystemExit('Preparing; inspect the preparation log.')
status=json.load(open(root/'status.json'));active=False
with (root/'.runner.lock').open('a') as h:
    try:fcntl.flock(h,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:active=True
    else:fcntl.flock(h,fcntl.LOCK_UN)
print('Run:',root)
print('COMPLETE AND VERIFIED' if status.get('verified') and status['status']=='complete' else 'COORDINATOR LOCK HELD' if active else 'NO ACTIVE COORDINATOR; saved state can be resumed')
print(status)
log=pathlib.Path('deployment/proactive-style-pilot/local-run.log')
if log.exists():
    print('Last log activity:',datetime.datetime.fromtimestamp(log.stat().st_mtime).astimezone().isoformat(timespec='seconds'))
    print('\n'.join(log.read_text().splitlines()[-8:]))
PY

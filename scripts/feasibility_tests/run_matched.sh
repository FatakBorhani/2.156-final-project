#!/bin/bash
# Test 23 (matched-budget ML vs. no-ML comparison), detached and kept awake. Resumable:
# rerunning skips finished runs and restarts an interrupted one. With a pid, waits for that
# process (e.g. another test) to exit first so runs don't compete for cores.
#   nohup caffeinate -i bash scripts/feasibility_tests/run_matched.sh [pid] > /dev/null 2>&1 < /dev/null & disown
cd "$(dirname "$0")/../.." || exit 1
PY=/Users/leifakerley/miniforge3/envs/stellarator/bin/python
LOG=data/feasibility_tests/matched_run.log
if [ -n "$1" ]; then
  echo "=== $(date): Test 23 queued, waiting for process $1 ===" >> $LOG
  while kill -0 "$1" 2>/dev/null; do sleep 60; done
fi
echo "=== $(date): Test 23 start ===" >> $LOG
HF_HUB_OFFLINE=1 $PY scripts/feasibility_tests/matched_test.py 2>&1 \
  | grep --line-buffered -vE 'RuntimeWarning|fsolve|improvement from the last' >> $LOG
echo "=== $(date): Test 23 end ===" >> $LOG

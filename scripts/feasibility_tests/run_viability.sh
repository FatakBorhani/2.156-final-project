#!/bin/bash
# Viability pipeline, stages 2-3 (see viability.py), detached and kept awake. Resumable: every
# stage skips work already in its ledger. With a pid, waits for that process (stage 1, the beta
# scan) to exit first so runs don't compete for cores.
#   nohup caffeinate -i bash scripts/feasibility_tests/run_viability.sh [pid] > /dev/null 2>&1 < /dev/null & disown
cd "$(dirname "$0")/../.." || exit 1
PY=/Users/leifakerley/miniforge3/envs/stellarator/bin/python
DPY=/Users/leifakerley/miniforge3/envs/desc/bin/python
LOG=data/feasibility_tests/viability_run.log
# Stages 2-3 run on the designs that hold the design beta (2%) in stage 1. Concurrency is kept
# below the 16 cores and memory is logged: 8 VMEC++ workers plus 3 DESC chains hung the machine
# (kernel watchdog panic, 2026-11-28).
IDS=$($PY scripts/feasibility_tests/viability.py --ids --min-beta 0.02)
MEMLOG=data/feasibility_tests/viability_memory.log
( while true; do echo "$(date +%H:%M) $(memory_pressure -Q | tail -1) $(sysctl -n vm.swapusage)" >> $MEMLOG; sleep 120; done ) &
MEMPID=$!
LADDER=f268a78916,55b35e9f0c,025a48ab59  # compact, middle and large aspect ratio
quiet() { grep --line-buffered -vE 'RuntimeWarning|fsolve|improvement from the last|warn\(|UserWarning'; }
if [ -n "$1" ]; then
  echo "=== $(date): queued, waiting for process $1 ===" >> $LOG
  while kill -0 "$1" 2>/dev/null; do sleep 60; done
fi
echo "=== $(date): stage 2 (resolution, 5 workers) and stage 3 (DESC, 2 chains) start ===" >> $LOG
HF_HUB_OFFLINE=1 $PY scripts/feasibility_tests/resolution_check.py --ids "$IDS" --variant all --workers 5 2>&1 | quiet >> $LOG &
R=$!
# DESC: two chains, about 3 threads each
export XLA_FLAGS="--xla_cpu_multi_thread_eigen=true intra_op_parallelism_threads=3" OMP_NUM_THREADS=3
for k in 0 1; do
  CHUNK=$(echo "$IDS" | tr , '\n' | awk -v k=$k 'NR % 2 == k' | paste -sd, -)
  ( for i in $(echo "$CHUNK" | tr , ' '); do  # one design at a time, so results land as they finish
      HF_HUB_OFFLINE=1 $PY scripts/feasibility_tests/desc_check.py --ids "$i" --M 10 2>&1 | quiet | grep -v 'VMEC++ -> DESC'
      $DPY scripts/feasibility_tests/desc_physics.py "$i" 2>&1 | quiet
    done ) >> $LOG &
  CHAINS="$CHAINS $!"
done
wait $R
echo "=== $(date): stage 2 done; convergence ladder start ===" >> $LOG
for v in m12 modes radial; do
  HF_HUB_OFFLINE=1 $PY scripts/feasibility_tests/resolution_check.py --ids $LADDER --variant $v --workers 3 2>&1 | quiet >> $LOG
done
wait $CHAINS  # not a bare wait: that would also wait on the memory logger forever
kill $MEMPID
$PY scripts/feasibility_tests/viability.py --report >> $LOG 2>&1
echo "=== $(date): stages 2-3 end ===" >> $LOG

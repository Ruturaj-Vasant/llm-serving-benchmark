#!/bin/bash
# Show what finished and pack the results into ~/llmbench_results.tar.gz.
cd "${B:-$PWD}" || exit 1
echo "Still in queue:"; squeue -u "$USER" -o "%i %j %T %r %M" | grep -E "JOBID|llmb-" || true
TOTAL=$(( $(grep -vc '^#' slurm/configs.txt) * 3 ))
DONE=$(ls results/done 2>/dev/null | wc -l)
echo; echo "Finished: $DONE of $TOTAL"; ls results/done 2>/dev/null | tr '\n' ' '; echo
grep -h "FAILED\|SETUP_OK missing" logs/llmb-*.out 2>/dev/null | sort | uniq -c
# Prompt-cache check: every level uses new prompts, so this should be close to 0.
awk -F, 'NR==1{for(i=1;i<=NF;i++) if($i=="prefix_cache_hit_pct") c=i; next}
  c && $c!="" && $c+0>m {m=$c+0} END{if(c) printf "Highest prompt-cache hit rate: %.1f%% (should be near 0)\n", m}' results/summary.csv 2>/dev/null
OUT=~/llmbench_results.tar.gz
tar -czf $OUT results logs slurm/configs.txt SETUP_OK 2>/dev/null
ls -lh $OUT
if [ "$DONE" -lt "$TOTAL" ]; then
  echo; echo "Not everything finished. If nothing is still in the queue, run:  bash slurm/start_all.sh"
  echo "It resends only the unfinished parts."
fi

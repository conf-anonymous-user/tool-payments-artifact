#!/bin/sh
# Rerun an experiment until no episode is pending; failed episodes stay pending in the log.
# Usage: scripts/run_until_done.sh <pod model> <attempts> <wice.experiment run arguments...>
# The pod model (qwen3-8b-think, qwen3-8b, gpt-oss-20b) selects the endpoint written by scripts/pod.py.
set -u
pod_model=$1
attempts=$2
shift 2
eval "$(python3 "$(dirname "$0")/pod.py" env "$pod_model")"
i=1
while [ "$i" -le "$attempts" ]; do
    if caffeinate -i .venv/bin/python -m wice.experiment run "$@"; then
        exit 0
    fi
    echo "attempt $i left episodes pending; retrying in 30 s" >&2
    i=$((i + 1))
    sleep 30
done
echo "episodes still pending after $attempts attempts" >&2
exit 1

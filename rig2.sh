#!/bin/sh
# Run 2 of the assessment: same rig as rig.sh, but the lookup model, the refitted uncertainty and the
# still-air gate (all fitted + validated by calibration/build_model.py). Extra flags pass on, e.g.
#   sh rig2.sh --record --name run2
cd "$(dirname "$0")" || exit 1
exec sh rig.sh --model lookup --sigma refit --still-gate "$@"

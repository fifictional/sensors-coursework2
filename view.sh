#!/bin/sh
# Live camera view with the tag overlay, in a window on the Pi's desktop (open a terminal there,
# e.g. via PiConnect screen sharing). For aligning: no serial, files go to runs/view_* (delete later).
# Press q in the window to close. Extra flags are passed on, e.g.  sh view.sh --top-id 0 --bottom-id 1
cd "$(dirname "$0")" || exit 1
export LIBCAMERA_LOG_LEVELS="*:ERROR"   # hide the camera start-up INFO lines
exec python3 collect_data.py --top-id 4 --bottom-id 3 --base-id 5 --exposure-us 4000 --gain 8 \
  --name view "$@"

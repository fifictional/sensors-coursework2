#!/bin/sh
# Short launcher for the tunnel rig. Rig settings from cal1; any extra flags are passed on and
# override these (argparse keeps the last value), e.g.
#   sh rig.sh --name deskA
#   sh rig.sh --record --name deskB
#   sh rig.sh --record --protocol low --name cal2
# Started from a terminal on the Pi's desktop (e.g. PiConnect screen sharing) it opens the camera
# window with the tag overlay (keys: q stop, z re-zero); from a plain shell it runs headless.
# The terminal status line and typed commands (vdas 3.5, q, z, notes) work either way.
cd "$(dirname "$0")" || exit 1
HEADLESS=""
if [ -z "$DISPLAY" ] && [ -z "$WAYLAND_DISPLAY" ]; then HEADLESS="--headless"; fi
export LIBCAMERA_LOG_LEVELS="*:ERROR"   # hide the camera start-up INFO lines
exec python3 collect_data.py --top-id 4 --bottom-id 3 --base-id 5 --exposure-us 4000 --gain 8 \
  --serial /dev/ttyUSB0 --stream 8000 $HEADLESS "$@"

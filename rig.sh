#!/bin/sh
# Short launcher for the tunnel rig (PiConnect shell friendly). Rig settings from cal1; any extra
# flags are passed on and override these (argparse keeps the last value), e.g.
#   sh rig.sh --name deskA
#   sh rig.sh --record --name deskB
#   sh rig.sh --record --protocol low --name cal2
cd "$(dirname "$0")" || exit 1
exec python3 collect_data.py --top-id 4 --bottom-id 3 --base-id 5 --exposure-us 4000 --gain 8 \
  --serial /dev/ttyUSB0 --headless --stream 8000 "$@"

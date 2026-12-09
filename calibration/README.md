# Calibrating the pendulum wind speed

`apriltag_detect.py` turns a pendulum angle into a wind speed with `v = K * sqrt(tan|θ|)`.
The physical model in `wind_model.py` gives `K ≈ 18.2`, but the model has guessed masses and
drag coefficients, so we fit the real `K` against the wind tunnel. Everything for that lives here.

## Files
- `fit_wind.py` — fits `K` (and the Pi/laptop clock lag) from a pendulum angle CSV + a
  ground-truth speed log. Run `python3 calibration/fit_wind.py --selftest` to check it.
- `apriltag_detect.py` (repo root) — writes the angle CSV (with an `epoch` column) and, on demo
  day, streams the live speed to the laptop over serial.

## One-time setup
- **Pi:** camera + tags working in `apriltag_detect.py` (`--top-id` / `--bottom-id`).
- **Pi serial (official set-up, [pi_serial_cable](https://github.com/Dkaka/COMP0219_Tutorials/tree/main/pi_serial_cable)):**
  Adafruit USB-TTL cable, Pi powered off: black → pin 6 (GND), white → pin 8 (TXD), green → pin 10
  (RXD), **red → nothing (tape it)**. Once: `echo "dtparam=uart0=on" | sudo tee -a /boot/firmware/config.txt`,
  reboot, check `ls -l /dev/ttyAMA0`. The port is always **`/dev/ttyAMA0`** on the Pi.
- **Laptop:** Wind Tunnel Logger **1.1.0 or newer** (released 3 Dec; needed for `speed,uncertainty`) (`python3 -m wind_tunnel_logger`), and
  `numpy` + `matplotlib` (already in `/opt/miniconda3/bin/python3`).

## Collecting the calibration data (whole rig: pendulum + ball)
`collect_data.py` (repo root) runs both sensors from one camera and logs the **raw** values
per frame (`angle_deg`, `raw_line_deg`, tag positions/sizes, `ball_y`, `ball_height_px/_mm`,
`epoch`, a typed `note`), streams `speed,uncertainty` to the logger at 200 Hz, and writes
`runs/<name>_<time>.csv` + `_meta.json` (zero, ball base, camera settings, fps, NTP status).

```
python3 collect_data.py --top-id <T> --bottom-id <B> --serial /dev/ttyAMA0 --headless --stream 8000 --name cal1
```
Start it with the **fan OFF** (it zeroes for 3 s), press **Start Logging** in the logger, then
type the fan setting + Enter at each step (`max`, `3/4`, `off` ...), and `q` + Enter at the end.
Give the calibrator **both** the `runs/cal1_*` files **and** the logger's three `_vdas/_student/_aligned` CSVs.
The `sent_1`/`sent_2` columns and the logger's `_student.csv` are the same numbers on the Pi's and
the laptop's clocks, so the clock offset can be measured exactly even if NTP was off.

### Guided calibration run (recommended)
On the Pi (Wind Tunnel Logger **1.1.0** on the laptop):
```
python3 collect_data.py --top-id <T> --bottom-id <B> --serial /dev/ttyUSB0 --headless --stream 8000 \
        --exposure-us 4000 --gain 8 --protocol cal --stream-raw --name cal1
```
- `--protocol cal` (also `cal2`, `dyn`, `low`) prints `>>> STEP n: set fan to X m/s for 30 s` and
  labels every row; set the knob from the logger's tunnel reading. Typed text adds a comment.
- `--stream-raw` sends `angle_deg,ball_height_px` instead of a speed, so the raw data is also in
  the logger's `_student.csv` on the laptop (nothing to copy off the Pi). Calibration only.
- When it says `PROTOCOL DONE`: **Stop & Save** in the logger, then `q` on the Pi.
- Check it straight away on the laptop:
  `python3 calibration/check_run.py ~/Documents/"Wind Tunnel Logger"/logs/<run>` ->
  a step table, `PROBLEMS: none` if the run is usable, `<run>_check.png` and `<run>_plateaus.csv`.

## Calibration day (pendulum only, apriltag_detect.py)
1. **Sync the Pi clock** so its `epoch` matches the laptop:
   `sudo timedatectl set-ntp true` then check `timedatectl`.
2. **Start the logger** on the laptop. With the fan OFF wait for it to zero the tunnel
   (`tunnel offset` / `GIGA zero` in the status line), then enter today's **pressure** and
   **air temperature**.
3. **Zero the pendulum**: on the Pi run `apriltag_detect.py` and press `z` with the pendulum at
   rest (or reuse a saved `--zero-angle`). Then start logging:
   ```
   python3 apriltag_detect.py --top-id <T> --bottom-id <B> --csv cal1.csv --avg-s 3
   ```
4. **Run the fan profile** (timings don't have to be exact, the logger records continuously):
   `fan off 10 s | max 25 s | 3/4 15 s | 1/2 15 s | 1/4 15 s | max 15 s | fan off 25 s`.
   Keep each step steady so the pendulum settles.
5. **Stop & Save** in the logger (this writes `run_vdas.csv`, `run_student.csv`, `run_aligned.csv`).
6. **Copy `cal1.csv` off the Pi** (scp / USB stick) and fit:
   ```
   python3 calibration/fit_wind.py --pendulum cal1.csv --truth <run>_vdas.csv
   ```
   It prints `K` and the exact `--k` command. The plot `cal1_fit.png` and `cal1_calibration.json`
   are saved next to the CSV.
7. **Use the K** on demo day: `apriltag_detect.py --k <K>`.

> The logger's own `<run>_aligned.csv` (ground truth vs your streamed speed) is a useful
> cross-check, but the authoritative fit is `fit_wind.py` from the angle.

## Demo day (stream to the logger over serial)
The logger expects one line per sample at **200 Hz, 115200 baud**. The Pi's camera gives fewer
frames per second, so `apriltag_detect.py --serial` runs a background thread that re-sends the
newest speed at 200 Hz.

The demo requires **`speed,uncertainty`** on each line (logger 1.1.0+), so always add
`--serial-uncertainty` to `apriltag_detect.py`. (`collect_data.py` always sends both.)

1. Plug the cable's USB plug into the laptop; in the logger it shows as *CP2102 / CP210x*
   (`/dev/cu.usbserial-*` on macOS, a COM port on Windows).
2. On the Pi (headless is fine), with the pendulum zeroed:
   ```
   python3 apriltag_detect.py --top-id <T> --bottom-id <B> --k <K> --serial /dev/ttyAMA0 --serial-uncertainty --headless
   ```
3. In the logger pick that port for your device and press **Connect**. The Pi's speed appears as
   the student trace; log it the same way as calibration.

## Troubleshooting
- `fit_wind.py` says *overlap by less than 0.3 s* — the Pi's clock wasn't synced (step 1), or the
  pendulum CSV was written with `--video` (no `epoch`).
- Logger shows **NO DATA** for the student — check the Pi prints the `streaming ...` line, you used
  `/dev/ttyAMA0`, and the white wire is on pin 8, black on pin 6.
- Logger counts `bad lines` or shows the uncertainty as the speed — the logger is older than 1.1.0
  (upgrade it), or the wrong port is selected.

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
- **Pi serial (for demo day):** a USB-UART adapter — adapter GND → Pi GND, adapter RX → Pi TX
  (GPIO 14), adapter TX → Pi RX (GPIO 15). Do **not** connect the adapter's 5V/VCC pin.
  Check the port is there with `ls -l /dev/serial*` (usually `/dev/serial0`).
- **Laptop:** the Wind Tunnel Logger installed (`python3 -m wind_tunnel_logger`), and
  `numpy` + `matplotlib` (already in `/opt/miniconda3/bin/python3`).

## Calibration day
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

- **Logger ≤ 1.0.1** (what's released now): send just the speed — `apriltag_detect.py --serial ...`.
- **Logger ≥ 1.1.0** (when it's out): also send the uncertainty — add `--serial-uncertainty`;
  each line is then `speed,uncertainty` in m/s.

1. Plug the USB cable into the laptop and note its port
   (`/dev/cu.usbserial-*` / `/dev/cu.usbmodem*` on macOS, `/dev/ttyUSB*` on Linux).
2. On the Pi (headless is fine), with the pendulum zeroed:
   ```
   python3 apriltag_detect.py --top-id <T> --bottom-id <B> --k <K> --serial /dev/ttyUSB0 --headless
   ```
   (The port name is `/dev/ttyUSB0` for a USB-to-USB cable, `/dev/ttyAMA0` for a USB-to-TTL
   cable wired to GPIO pins 6/8/10 — check with `ls /dev/tty*`.)
3. In the logger pick that port for your device and press **Connect**. The Pi's speed appears as
   the student trace; log it the same way as calibration.

## Troubleshooting
- `fit_wind.py` says *overlap by less than 0.3 s* — the Pi's clock wasn't synced (step 1), or the
  pendulum CSV was written with `--video` (no `epoch`).
- Logger shows **NO DATA** for the student — check the Pi prints the `streaming ...` line, the port
  name matches (`/dev/ttyUSB0` vs `/dev/ttyAMA0`), and the adapter's RX is on the Pi's TX (swap
  TX/RX if needed).
- Logger counts `bad lines` or shows the uncertainty as the speed — the logger is older than 1.1.0
  (upgrade it), or the wrong port is selected.

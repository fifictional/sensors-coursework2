# COMP0219 Part 2 project memory

## Brief and design

- The [coursework brief](projectBrief_COMP0219_part2-2627.md) calls for a contactless airspeed sensor covering 2–10 m/s, including steps and ramps. The rig must fit a 30 × 30 × 30 cm envelope and mount on the test plate. Processing runs on the Pi, which streams at 200 Hz over serial at 115200 baud.
- The live demo is 17 December. The six-page IEEE-style report is due 21 December at 16:00. It covers design, modelling, calibration, the error budget, dynamic results (MSE, bias, and standard deviation), limitations, and how camera measurements are upsampled.
- One camera tracks a two-AprilTag pendulum and a coloured ball lifted in a tube. The pendulum supplies the live airspeed. The ball currently supplies position and height measurements for later fitting.

## What the code does

- [collect_data.py](collect_data.py) runs both sensors. It zeroes the pendulum with the fan off, measures the angle between the pivot and bob tags, and locates the ball using HSV colour filtering. A fixed tube-base tag (`--base-id`) provides a height reference. Adding a fixed tube-top tag (`--tube-top-id`) records `ball_pct`, the ball's position along the base-to-top tag axis as a percentage.
- The collector smooths the angle over a rolling window (`--avg-s`, default 1 s) and converts it to speed. The Pi repeats the latest estimate between camera frames to reach the target serial rate. The second field is the predicted standard deviation of the speed error against the tunnel reference, `wind_model.speed_uncertainty`: σ² = 0.17² + VDAS 1 Pa rounding(v)² + (0.75·window sd)². It was fitted on cal1 with [calibration/fit_uncertainty.py](calibration/fit_uncertainty.py). With it, 66 % of errors fall within ±1σ and 96 % within ±2σ, and held-out halves give similar coverage. The old field, the raw window sd, covered only 39 % / 62 %. Below 5 m/s it under-predicts, but cal1 has only transient samples there; refit after a low-speed run. Longer smoothing slows the response to steps and ramps.
- [wind_model.py](wind_model.py) supplies the default torque-balance model. Pass a fitted `--k` to use `v = K * sqrt(tan(abs(angle)))`. [apriltag_detect.py](apriltag_detect.py) also runs the pendulum on its own. Add `--serial-uncertainty` when using that script for the demo.

## Practice run

1. On Windows, install the local wheel once with `py -3.10 -m pip install ".\wind_tunnel_logger-1.1.0-py3-none-any.whl"`. Launch it with `py -3.10 -m wind_tunnel_logger`.
2. Check the annotated view for both pendulum tags and the ball, confirm the Pi clock is synchronized with `timedatectl`, and connect the Pi's serial cable in the logger. For the documented GPIO UART setup, the Pi side uses `/dev/ttyAMA0`. The laptop side appears as a COM port on Windows.
3. With the fan off, select the ground-truth source in the logger and let it zero. Use **Wind tunnel** for the white tunnel or **GIGA pitot tube** for the wooden tunnel. Enter pressure, temperature, and team name. The logger's **Simulated (bench test)** mode can check serial and saving before using the tunnel.
4. Start the Pi collector with the fan still off. Replace the example tag IDs and ball colour with the rig's settings. Add the tube tag options above if those tags are installed.

   ```bash
   python3 collect_data.py --top-id 0 --bottom-id 1 --ball-colour green \
     --serial /dev/ttyAMA0 --headless --stream 8000 --protocol cal2 --name practice1
   ```

5. Press **Start Logging** when the Pi prompts after zeroing. Check the received rate is close to 200 Hz and there are no bad lines. Follow `cal2` using the reference speed shown in the logger. It runs 20 s fan off, then 30 s each at 6, 2, 10, 4, 8, and 3 m/s, then 20 s fan off.
6. At `PROTOCOL DONE`, press **Stop & Save** in the logger and type `q` on the Pi. Keep the Pi's `runs/practice1_*.csv` and matching `_meta.json` with the laptop's `_vdas.csv`, `_student.csv`, and `_aligned.csv` from that run. The laptop logs are under `Documents/Wind Tunnel Logger/logs/`.

## Offline calibration

- The Pi CSV always records one row per frame with a timestamp, raw and zeroed pendulum angles, tag positions, and ball position and height. It also records `ball_pct` when the two tube references are available. The collector saves measurements and metadata. It does not save camera frames.
- Use the normal `speed,uncertainty` stream for practice and keep the Pi CSV for fitting. The optional `--stream-raw` mode puts angle and ball height (or `ball_pct` with the top tag) in the same two serial fields. The logger treats the second field as uncertainty and drops lines where that value is negative.
- Run the checker and pendulum fitter on the laptop with the Pi CSV and the matching reference CSV. The checker finds steady steps and checks coverage and detection. The fitter estimates `K` and the timing lag and writes a plot and calibration JSON.

  ```powershell
  py -3.10 calibration/check_run.py "path\to\run_vdas.csv" --pi "path\to\practice1.csv"
  py -3.10 calibration/fit_wind.py --pendulum "path\to\practice1.csv" --truth "path\to\run_vdas.csv"
  ```

- The pendulum fitter's synthetic self-test passed. A real tunnel run is needed for the rig's calibration. The ball-to-airspeed fitter still needs to be written if the ball will be used for speed estimation.

# CONTACT-LESS AIRSPEED SENSOR

## INTRODUCTION

Welcome to Stage 2 of the sensing & signal-conditioning project. You will design and build an contact-less airspeed sensor that measures 2–10 m s⁻¹ and streams results at 200 Hz over 115200 baud to a virtual COM port. Your device must fit inside a 30 × 30 × 30 cm test envelope and mount to the provided mounting plate. Ground truth will be provided by a Dwyer 616KD-LR-B42-BD1 differential-pressure sensor + pitot. This brief follows the same structure you used previously (Intro → Objectives → Environment → Tasks → Deliverables → Assessment).

## OVERVIEW AND OBJECTIVES

- Team Size: three students per team
- Core Task: Estimate instantaneous airspeed (no direction required), including dynamic changes (steps/ramps) between 2–10 m s⁻¹.
- Primary Hardware:
  - Raspberry Pi 5 (8GB)
  - Raspberry Pi High Quality Camera (C/CS-mount)
    - 6mm Wide Angle Lens
- We also supply a wide range of lens and cameras too:
  - Raspberry Pi Global Shutter Camera (C/CS-mount)
    - 16mm TelePhoto Lens
  - Raspberry Pi High Quality Camera - M12 Mount
    - Various M12 Lens, From Fisheye to Telephoto
- Optionally you could use the same hardware with part 1 for sensors fits them, such as Ultrasonics range sensor or ToF sensor.
  - Nucleo-F411RE
  - Ultrasonic Ranging Module HC - SR04
  - X-NUCLEO-53L1A1
  - X-NUCLEO-53L4A1
  - Any Innovation Lab passive/consumable parts (bearings, springs, shields, encoders, resistors, etc.)

Contact-less requirement: The camera or sensor should be sensing indirectly with instrument with air for estimating windspeed. The instrument should be passive, not requiring any external power source. If you are using the primary hardware, you software should be running autonomously on the raspberry pi, with remote interface only triggering the start and stop of the sensing software.

CW – Part 2  1  
COMP0219  
University College London

---

## ENVIRONMENT SETUP

- Flow source: High-pressure duct fan providing 2–10 m s⁻¹ at the fixture.
- Test envelope: 30 × 30 × 30 cm clear volume; device must attach to the 30 cm square mounting plate.
- Ground truth: Dwyer 616KD-LR-B42-BD1 + pitot sampled at 200 Hz
- Safety: Guards around rotating parts; secure magnets with epoxy/heat-shrink; no sharp edges.

Airflow  
Mini- Wind tunnel  
Ground truth differential pressure  
Sensor under test  
Mounting platform  
outlet  
inlet

Fig. Wind tunnel with sensor test area.

## PROJECT TASKS

- Pick a sensing design – You can prototype multiple ideas if you like.
- Using your selected design estimate the velocity using physics, signal processing, sensor fusion or machine learning. The only constraint is that it needs to run entirely on the single board computer (e.g. RPi). You should calibrate your sensor as needed.
- Output your velocity estimate at 200 Hz, by sending a floating-point value via a virtual serial port (baud 115200) over USB. This will be read by the Python script to compare your sensor values to the ground truth.

## DELIVERABLES

- Live demo (17 Dec): Device mounted on plate; real-time 200 Hz stream; calibration file on demand.
- Code submission: Code for running processing on Raspberry Pi with Pi HQ camera or Buildable CubeIDE/PlatformIO project → no PC-side processing.
- 6-page IEEE-style report (due 21 Dec at 16:00): design rationale, modelling, calibration method, error budget, dynamic results (MSE, bias, σ), limitations, and originality (creative mechanics/filtering rewarded).
- Your report should state clearly on the assumptions you made and external factors such as lighting or calibration/alignment of camera that needs to be carried out. If your sensor measurement update is less than 200 Hz, you should up sample it to match the ground truth frequency and state your interpolation method and reasoning.
- If you tried a different method, consider describe it concisely and lesson learned from it.

CW – Part 2  2  
COMP0219  
University College London

---

## ASSESSMENT

- Practical Performance (70%)
  - Accuracy rank (MSE)
  - Meets 200 Hz/115200 streaming without drops
  - Uncertainty estimation of the measurement standard deviation)
- Report (30%)
  - Clarity & depth; correct modelling/calibration; quality of experiments/plots
  - Originality/creativity of mechanical transducer and/or embedded processing

Or 50%/50%, whichever produces higher mark.

Good luck!

CW – Part 2  3  
COMP0219  
University College London

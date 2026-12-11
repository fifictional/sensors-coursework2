#!/usr/bin/env python3
"""
Wind speed from the steady pendulum angle (torque balance about the pivot).

Pendulum (from the Fusion model), distances measured DOWN from the pivot = top tag centre:
    hub arm bottom ............ 16.2 mm   (rod visible from here)
    top of bob ................ 50.0 mm   (16.2 + 33.8 visible rod)
    bottom tag centre ......... 65.0 mm   (= bob plate centre, 30 x 30 plate spans 50..80)
    rod: 3 mm dowel, 54.8 mm long: 9 mm in hub (7.2..16.2), 12 mm in bob (50..62)

Wind is horizontal and in the swing plane, so it meets the bob plate EDGE-ON
(frontal area = plate thickness x height) and the rod side-on.

Steady state at angle th (wind horizontal, both parts rotate with the pendulum):
  drag torque    = 1/2 rho v^2 cos(th) * [ Cd_p * t * s*(cos th + sin th) * L_bob
                                          + Cd_r * d * cos(th) * (r2^2 - r1^2)/2 ]
  gravity torque = g sin(th) * sum(m_i * r_i)
  => v = sqrt( 2 g tan(th) * sum(m r) / (rho * [ ... ]) )

Values marked PLACEHOLDER are guesses - replace them once measured. In the end, calibrate
against a reference anemometer and use the fitted K instead (v = K * sqrt(tan th)).

Run this file to print the model's speed-vs-angle table.
"""
import math

G = 9.81
RHO_AIR = 1.20            # kg/m^3 (about 20 C, sea level)

# --- geometry (from Fusion) -------------------------------------------------- [m]
L_BOB = 0.065             # pivot -> bob/plate centre (bottom tag centre)
PLATE_SIDE = 0.030        # 30 x 30 plate
ROD_D = 0.003             # 3 mm dowel
ROD_VISIBLE = (0.0162, 0.050)   # exposed rod, from/to distance below pivot
ROD_FULL = (0.0072, 0.062)      # whole rod (for its mass / centre of mass)

# --- PLACEHOLDERS: replace when measured -------------------------------------
PLATE_THICKNESS = 0.003   # PLACEHOLDER: 3 mm printed plate
BOB_MASS = 0.0030         # PLACEHOLDER: kg, plate + tag (~30x30x3 mm PLA)
ROD_MASS = 0.00023        # PLACEHOLDER: kg, 3 mm x 54.8 mm wooden dowel
HUB_MASS_MOMENT = 0.0     # PLACEHOLDER: kg*m, hub mass x (its CoM distance below pivot);
                          #   0 if the hub is balanced on the pivot
CD_PLATE_EDGE = 1.0       # PLACEHOLDER: thin plate edge-on (blunt edge + skin friction)
CD_ROD = 1.2              # cylinder in cross-flow, Re ~ 1e3

# K from calibration (v = K * sqrt(tan th)). None = use the physical model above.
# 7.40: cal1 run, white tunnel 2026-12-10, angle measured from the rest angle; the sqrt(tan) law
# held (exponent 0.5 best on both halves of the run), held-out MSE ~0.05 (calibration/analyse_run.py).
# Needs a run with steady 2-5 m/s steps to confirm the low end.
K_CALIBRATED = 7.40

# Streamed uncertainty = predicted sd of (our speed - tunnel reference), fitted on cal1
# (calibration/fit_uncertainty.py, Gaussian max likelihood, checked on held-out halves):
#   sigma^2 = UNC_FLOOR^2 + vdas_quant(v)^2 + (UNC_WINDOW_GAIN * window_sd)^2
# floor = steady calibration/bias error; vdas_quant = the reference's 1 Pa resolution as m/s;
# window_sd = spread of the speeds in the averaging window (flutter, steps and ramps).
UNC_FLOOR = 0.17          # m/s
UNC_WINDOW_GAIN = 0.75
RHO_REF = 1.20            # kg/m^3, for the reference's Pa -> m/s step


# Tunnel-offset correction (the CW1 demo lesson). The logger zeroes the VDAS at the start of each
# session ("tunnel offset") and reports v = sqrt(2|pa_raw - offset|/rho) with pa_raw in WHOLE Pa,
# so the reference's reading of the same air shifts from session to session. K was fitted against
# cal1's reference, so at another session the speed is moved by the change in offset, read off the
# logger before the run (Pi command 'vdas <offset>' or --vdas-offset):
#   v' = sqrt(max(v^2 - 2 (OFF_CAL - off_now)/rho, 0)),  then  v' >= VDAS fan-off reading
# Same form as CW1's post-hoc fix (MSE 0.169 -> 0.119).
# WRONG AS IT STANDS (cal2, 2026-12-11): the logger subtracts its own offset each session, so whole-Pa
# offset changes cancel by themselves. cal2 had offset 0.00; typing 0 shifted 4.05 Pa and gave MSE
# 0.41 vs 0.12 without. Retired from the run guide; don't use 'vdas' until it's re-derived.
OFF_CAL = 4.05            # Pa, logger tunnel offset during cal1 (pa_raw - pa_corrected in _vdas.csv)
RHO_VDAS = 1.21           # kg/m^3, the logger's density in cal1 (2|pa_corrected|/v^2 = 1.208)


def vdas_rest_speed(off_now, rho=RHO_VDAS):
    """What the logger shows with the fan off: rest reading is the nearest whole Pa to the offset."""
    return math.sqrt(2 * abs(round(off_now) - off_now) / rho)


def vdas_adjust(v, off_now, off_cal=OFF_CAL, rho=RHO_VDAS):
    """Move a speed calibrated at cal1's tunnel offset to what the reference reads at off_now."""
    shifted = math.sqrt(max(v * v - 2 * (off_cal - off_now) / rho, 0.0))
    return max(shifted, vdas_rest_speed(off_now, rho))


def vdas_quant_sd(v):
    """sd [m/s] of the tunnel reference's whole-Pa rounding at speed v (uniform, step/sqrt(12))."""
    return 1.0 / (RHO_REF * max(v, 1.5) * math.sqrt(12))


def speed_uncertainty(v, window_sd):
    """Predicted standard deviation [m/s] of the streamed speed's error vs the reference."""
    return math.sqrt(UNC_FLOOR ** 2 + vdas_quant_sd(v) ** 2 + (UNC_WINDOW_GAIN * window_sd) ** 2)


def mass_moment():
    """sum(m_i * r_i) about the pivot [kg*m] - gravity's lever."""
    rod_cm = sum(ROD_FULL) / 2
    return BOB_MASS * L_BOB + ROD_MASS * rod_cm + HUB_MASS_MOMENT


def drag_lever(theta):
    """Bracket term: sum(Cd * frontal area * lever) at angle theta [m^3], incl. the cos factors."""
    c, s = math.cos(theta), abs(math.sin(theta))
    plate = CD_PLATE_EDGE * PLATE_THICKNESS * PLATE_SIDE * (c + s) * L_BOB
    r1, r2 = ROD_VISIBLE
    rod = CD_ROD * ROD_D * c * (r2 ** 2 - r1 ** 2) / 2
    return c * (plate + rod)


def wind_speed(theta_deg, k=None):
    """Wind speed [m/s] for a steady pendulum angle [deg]. Sign of the angle is ignored.

    Returns None for |angle| >= 90 deg: the pendulum is horizontal or beyond, where
    the model (v ~ K*sqrt(tan th)) goes imaginary / infinite and is meaningless.
    """
    th = math.radians(abs(theta_deg))
    if th >= math.pi / 2:
        return None
    if th == 0:
        return 0.0
    k = K_CALIBRATED if k is None else k
    if k is not None:
        return k * math.sqrt(math.tan(th))
    return physics_speed(theta_deg)


def physics_speed(theta_deg):
    """Wind speed [m/s] from the torque-balance model alone (ignores K_CALIBRATED)."""
    th = math.radians(abs(theta_deg))
    if th == 0:
        return 0.0
    return math.sqrt(2 * G * math.sin(th) * mass_moment() / (RHO_AIR * drag_lever(th)))


def active_k(k=None):
    """The K the speed is computed with: --k if given, else K_CALIBRATED; None = physics model."""
    return K_CALIBRATED if k is None else k


def small_angle_k():
    """Model's equivalent K (v ~ K sqrt(tan th)) near th = 0, handy for the report."""
    return physics_speed(1.0) / math.sqrt(math.tan(math.radians(1.0)))


if __name__ == "__main__":
    print(f"mass moment  = {mass_moment() * 1e6:.1f} g*mm")
    print(f"drag lever   = {drag_lever(0) * 1e9:.1f} mm^3 (at 0 deg)")
    print(f"model K      = {small_angle_k():.2f}  (v ~ K sqrt(tan th) at small angles)")
    print(f"calibrated K = {K_CALIBRATED}\n")
    print(" angle   model   calibrated")
    for a in (1, 2, 5, 10, 15, 20, 30, 45, 60, 70):
        print(f" {a:4d}°  {physics_speed(a):5.1f}   {wind_speed(a):5.1f} m/s")

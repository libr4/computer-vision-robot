import math

# --- FUZZY HELPERS ---

def fuzzy_membership(x, a, b, c):
    """Calculates degree of membership in a triangular fuzzy set."""
    if x <= a or x >= c:
        return 0.0
    elif a < x <= b:
        return (x - a) / (b - a)
    elif b < x < c:
        return (c - x) / (c - b)
    return 0.0

def calculate_fuzzy_control_former(l_min, f_min, r_min):
    """
    Inference Engine: Takes raw distances and returns vx and omega.
    """
    # 1. FUZZIFICATION (Defining 'Near' and 'Safe' sets)
    # Frontal Distance sets
    # f_near = fuzzy_membership(f_min, 0.0, 0.1, 0.7)
    f_near = fuzzy_membership(f_min, 0.0, 0.1, 0.7)
    f_safe = fuzzy_membership(f_min, 0.5, 1.0, 5.0)
    f_very_near = fuzzy_membership(f_min, 0.0, 0.05, 0.30)
    
    # Side Distance sets (for steering)
    # l_near = fuzzy_membership(l_min, 0.0, 0.2, 0.6)
    # r_near = fuzzy_membership(r_min, 0.0, 0.2, 0.6)
    # l_near = fuzzy_membership(l_min, 0.0, 0.05, 0.6)
    # r_near = fuzzy_membership(r_min, 0.0, 0.05, 0.6)
    l_near = fuzzy_membership(l_min, 0.0, 0.15, 0.45)
    r_near = fuzzy_membership(r_min, 0.0, 0.15, 0.45)


    # 2. RULE EVALUATION & DEFUZZIFICATION (Weighted Average)
    
    # --- Linear Velocity (vx) ---
    # Rule: IF Front is Near THEN Speed is 0.05
    # Rule: IF Front is Safe THEN Speed is 0.4
    vx_num = (f_near * 0.05) + (f_safe * 0.4) + (f_very_near * 0.0)
    vx_den = f_near + f_safe + f_very_near
    vx = vx_num / vx_den if vx_den > 0 else 0.2

    # temp
    # side_bias = r_near - l_near

    # --- Angular Velocity (omega) ---
    # Rule: IF Left is Near THEN Turn Right (-1.0)
    # Rule: IF Right is Near THEN Turn Left (1.0)
    # Rule: IF Front is Near THEN Turn Right (Emergency)
    steer_num = (l_near * -1.5) + (r_near * 1.5) + (f_near * -1.2) + (f_very_near * -2.0)
    # steer_num = (l_near * -0.6) + (r_near * 0.6) + (f_near * -0.5) + (f_very_near * -2.0)
    # steer_num = (l_near * -2.0) + (r_near * 2.0) + (f_near * 2.2) + (f_very_near * 3.0)
    # steer_den = l_near + r_near + f_near + f_very_near
    # corner_trap = min(f_near, l_near, r_near)
    steer_den = l_near + r_near + f_near + f_very_near 

    omega = steer_num / steer_den if steer_den > 0 else 0.0

    return vx, omega

# --- extra fuzzy helpers for Mamdani ---

def calculate_fuzzy_control(l_min, f_min, r_min, desired_vx=0.0, desired_omega=0.0):
    """
    Sugeno-style fuzzy safety filter.
    Inputs:
      - l_min, f_min, r_min: lidar distances (left, front, right)
      - desired_vx, desired_omega: the intent from the camera/CNN (in m/s and rad/s)
    Returns:
      - vx_final, omega_final: safe motion commands after fuzzy filtering
    """
    # print(f"METHOD desired_vx: {desired_vx}, desired_omega: {desired_omega}")

    # --- FUZZIFICATION ---
    # f_near = fuzzy_membership(f_min, 0.0, 0.1, 0.7)
    # f_safe = fuzzy_membership(f_min, 0.5, 1.0, 5.0)
    # f_very_near = fuzzy_membership(f_min, 0.0, 0.05, 0.15)
    f_near = fuzzy_membership(f_min, 0.0, 0.1, 0.7)
    f_safe = fuzzy_membership(f_min, 0.5, 1.0, 5.0)
    f_very_near = fuzzy_membership(f_min, 0.0, 0.05, 0.30)

    # l_near = fuzzy_membership(l_min, 0.0, 0.2, 0.6)
    # r_near = fuzzy_membership(r_min, 0.0, 0.2, 0.6)
    l_near = fuzzy_membership(l_min, 0.0, 0.05, 0.6)
    r_near = fuzzy_membership(r_min, 0.0, 0.05, 0.6)

    # --- FUZZY INFERENCE (as before) ---
    vx_num = (f_near * 0.05) + (f_safe * 0.4) + (f_very_near * 0.0)
    vx_den = f_near + f_safe + f_very_near
    vx_safe = vx_num / vx_den if vx_den > 0 else 0.2

    steer_num = (l_near * -1.5) + (r_near * 1.5) + (f_near * -1.2) + (f_very_near * -2.0)
    steer_den = l_near + r_near + f_near + f_very_near
    omega_safety = steer_num / steer_den if steer_den > 0 else 0.0

    # --- FUSION: combine desired motion with safety outputs ---

    # 1) Speed: never exceed safety speed
    vx_final = min(desired_vx, vx_safe)

    # 2) Steering: blend between desired and safety based on obstacle severity
    # weight w in [0,1] = how much we should trust safety steering instead of desire
    # use the maximum membership as a heuristic for "danger level"
    danger_level = max(f_near, f_very_near, l_near, r_near)  # 0..1
    w = danger_level  # simple, intuitive mapping: more danger -> more safety influence

    omega_final = (1.0 - w) * desired_omega + w * omega_safety

    # 3) Reduce forward speed when performing strong avoidance turns to avoid wedging
    # This slows the robot proportionally to turn intensity.
    # Tweak OMEGA_CAP and TURN_SLOW_FACTOR to taste.
    OMEGA_CAP = 2.0
    TURN_SLOW_FACTOR = 0.8  # maximum fractional speed reduction at the largest turn

    turn_ratio = min(abs(omega_final) / OMEGA_CAP, 1.0)
    vx_final = vx_final * (1.0 - TURN_SLOW_FACTOR * turn_ratio)

    # Final safety clamps (optional, keep physical limits)
    VX_MAX = 0.6
    OMEGA_MAX = 2.5
    vx_final = max(0.0, min(vx_final, VX_MAX))
    omega_final = max(-OMEGA_MAX, min(omega_final, OMEGA_MAX))

    return vx_final, omega_final


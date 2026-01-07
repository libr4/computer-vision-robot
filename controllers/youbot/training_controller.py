from controller import Robot
from base import Base
from arm import Arm, ArmHeight
from gripper import Gripper
from fuzzy import calculate_fuzzy_control, calculate_fuzzy_control_former
from behavior.perception import Perception
import cv2
import numpy as np
import os
import time
# from utils import is_cube_visually_visible

class TrainingBotController:
    def __init__(self):
        self.robot = Robot()
        self.time_step = int(self.robot.getBasicTimeStep())
        
        self.base = Base(self.robot)
        self.arm = Arm(self.robot)
        self.gripper = Gripper(self.robot)

        self.camera = self.robot.getDevice("camera")
        self.camera.enable(self.time_step)
        self.camera.recognitionEnable(self.time_step)

        self.lidar = self.robot.getDevice("lidar")
        self.lidar.enable(self.time_step)

        self.perception = Perception(self.camera, self.lidar)

        # Set Arm to safe starting position
        self.arm.set_height(Arm.RESET)
        self.gripper.release() # Ensure gripper is open

        self.state = "SEARCH"      # SEARCH | APPROACH | ARRIVED
        self.arrival_counter = 0
        self.ARRIVAL_CONFIRM_STEPS = 10
        self.handled_targets = set()

        # Grab Logic Variables
        self.grab_start_time = None
        self.grab_step = 0             # Track which phase of grabbing we are in
        
        self.PRE_GRAB_X_TOL = 0.05
        self.PRE_GRAB_ROT_SPEED = 0.5
        self.PRE_GRAB_FWD_SPEED = 0.2  # Reduced for safety
        
        # Tuning: Distance to stop and trigger the arm sequence
        # 0.19m is usually the sweet spot for the YouBot arm length
        self.PRE_GRAB_FORWARD_DIST = 0.19

        # self.grab_start_time = None
        self.GRAB_DURATION = 1.0
        # self.PRE_GRAB_X_TOL = 0.05      # how centered is "centered"
        self.PRE_GRAB_Z_DIST = 0.35    # how close is "close enough"
        # self.PRE_GRAB_ROT_SPEED = 0.5
        # self.PRE_GRAB_FWD_SPEED = 2.0
        self.GRAB_SETTLE_TIME = 0.3  # optional extra hold
        # # How close (in meters) the cube must be before grabbing
        # self.PRE_GRAB_FORWARD_DIST = 0.18

        # # Rotation gain for fine alignment (rad/s per meter offset)
        # self.PRE_GRAB_ROT_SPEED = 2.5

        # # Side tolerance (meters) to consider cube centered
        self.PRE_GRAB_SIDE_TOL = 0.015
    

    def run_training(self):
        print("=== DATA COLLECTION MODE ===")

        width = self.camera.getWidth()
        height = self.camera.getHeight()

        save_root = "dataset"
        counters = {
            "none": 1829,
            "red": 1002,
            "green": 1105,
            "blue": 1303,
            "rejected": 0
        }

        for cls in counters.keys():
            os.makedirs(os.path.join(save_root, cls), exist_ok=True)

        SAMPLE_EVERY_N_STEPS = 10
        step_count = 0

        # --- SPIN BEHAVIOR STATE ---
        spin_active = False
        spin_remaining = 0.0

        SPIN_PROBABILITY = 0.0001
        SPIN_ANGULAR_SPEED = 1.2  # rad/s
        SPIN_ANGLE = 2 * np.pi

        while self.robot.step(self.time_step) != -1:
            step_count += 1

            dt = self.time_step / 1000.0

            # =========================
            # MOTION CONTROL
            # =========================

            if spin_active:
                # Rotate in place
                omega = SPIN_ANGULAR_SPEED
                self.base.move(0.0, 0.0, omega)

                spin_remaining -= abs(omega) * dt
                if spin_remaining <= 0:
                    spin_active = False

            else:
                # --- NORMAL FUZZY NAVIGATION ---
                range_data = self.lidar.getRangeImage()
                clean = [min(x, 5.0) for x in range_data]

                r_min = min(clean[0:170])
                f_min = min(clean[171:341])
                l_min = min(clean[342:511])

                # print(f"LIDAR RIGHT:{r_min} LIDAR FRONT: {f_min} LIDAR LEFT: {l_min}")

                vx, omega = calculate_fuzzy_control_former(l_min, f_min, r_min)
                self.base.move(vx, 0.0, omega)

                # --- RANDOMLY TRIGGER SPIN ---
                if np.random.rand() < SPIN_PROBABILITY:
                    spin_active = True
                    spin_remaining = SPIN_ANGLE

            # =========================
            # DATA SAMPLING
            # =========================

            if step_count % SAMPLE_EVERY_N_STEPS != 0:
                continue

            image = self.camera.getImage()
            raw = np.frombuffer(image, np.uint8).reshape((height, width, 4))
            raw = raw[:, :, :3]  # RGB

            img = cv2.resize(raw, (32, 32))

            objs = self.camera.getRecognitionObjects()

            if not objs:
                label = "none"
            else:
                closest = min(objs, key=lambda o: o.getPosition()[0])
                color = closest.getColors()

                visible, _ = is_cube_visually_visible(raw, closest)

                if not visible:
                    label = "rejected"
                elif color[0] == 1:
                    label = "red"
                elif color[1] == 1:
                    label = "green"
                elif color[2] == 1:
                    label = "blue"
                else:
                    label = "none"

            fname = f"{label}_{counters[label]:05d}.png"
            path = os.path.join(save_root, label, fname)

            if not cv2.imwrite(path, img):
                print("FAILED TO WRITE:", path)

            counters[label] += 1

            if sum(counters.values()) % 50 == 0:
                print("Samples:", counters)

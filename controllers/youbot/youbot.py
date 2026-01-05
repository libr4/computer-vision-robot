from controller import Robot
from math import atan2, hypot, pi, ceil, tan, cos, sin
from base import Base
from arm import Arm, ArmHeight
from behavior.cnn_vision import CnnCubePresenceAndColor
from helpers.vision_helpers import VisionHelper
from gripper import Gripper
from fuzzy import calculate_fuzzy_control, calculate_fuzzy_control_former
from behavior.perception import Perception
import cv2
import numpy as np
import os
import time
from training_controller import TrainingBotController

def compute_desired_motion_former(obj_position):
    # Webots Camera: x=right, y=up, z=back (positive towards camera)
    # The object is usually at negative z relative to camera
    
    # 1. Fix Coordinates
    forward_dist = abs(obj_position[2]) # Depth
    side_offset = obj_position[0]       # Left/Right deviation

    k_turn = 3.0
    k_forward = 0.6
    MAX_VX = 0.4
    MAX_OMEGA = 2.5
    STOP_DISTANCE = 0.30

    # 2. Fix Steering (Turn opposite to the offset to center it)
    # If object is at x=0.5 (Right), we need to turn Right (negative omega)
    # The original code: desired_omega = -k_turn * side
    # If side is positive (Right), omega is negative (Turn Right). This is actually CORRECT.
    desired_omega = -k_turn * side_offset
    desired_omega = max(-MAX_OMEGA, min(desired_omega, MAX_OMEGA))

    # 3. Fix Forward Motion
    # We want to stop at STOP_DISTANCE. 
    error_dist = forward_dist - STOP_DISTANCE
    
    if error_dist > 0:
        desired_vx = k_forward * error_dist
        desired_vx = min(desired_vx, MAX_VX)
    else:
        desired_vx = 0.0

    return desired_vx, desired_omega

class YouBotController:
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

        self.cube_detector = CnnCubePresenceAndColor('best_model.pth')

        self.filtered_side = 0.0
        self.SIDE_ALPHA = 0.85  # 0.0 = raw, 1.0 = frozen
        self.target = None
        self.target_id = None

        self.carried_color = None

        self.BOX_POSITIONS = {
            "red":   [2.31,  0.01],
            "blue":  [0.48, 1.62],
            "green": [0.48,  -1.58],
        }

        # Pose estimate (world frame)
        self.x = -3.0      # meters
        self.y = 0.0      # meters
        self.theta = 0.0  # radians (0 = facing +X)

        # Time
        self.dt = self.time_step / 1000.0

        # --- Transport / Drop tuning ---
        self.DROP_OFFSET = 0.35        # distance in front of box
        self.TRANSPORT_DIST_TOL = 0.70 # how close is "close enough"
        self.ALIGN_ANGLE_TOL = 0.1     # radians (~6 degrees)
        self.SLOW_RADIUS = 0.5         # start slowing down
        self.FRONT_BLOCK_TOL = 0.12    # LiDAR emergency stop

        self.BOXES = {
            "blue": {
                "pos": (0.48, 1.62),
                "width": 1.0,
                "depth": 0.6,
                "theta": pi / 2    # facing +Y
            },
            "green": {
                "pos": (0.48, -1.58),
                "width": 1.0,
                "depth": 0.6,
                "theta": -pi / 2   # facing -Y
            },
            "red": {
                "pos": (2.31, 0.01),
                "width": 0.6,
                "depth": 1.0,
                "theta": -pi        # facing -X
            }
        }

        self.TRANSPORT_HARD_STOP_DIST = 0.65  # meters, easy to tweak


    def compute_desired_motion(self, obj_position):
        forward = obj_position[0]   # distance to cube
        side = obj_position[1]      # left/right offset

        k_turn = 3.0
        k_forward = 0.6
        MAX_VX = 0.4
        MAX_OMEGA = 2.5
        STOP_DISTANCE = 0.125

        # Turn toward cube
        desired_omega = -k_turn * side
        desired_omega = max(-MAX_OMEGA, min(desired_omega, MAX_OMEGA))

        # Move forward
        desired_vx = k_forward * forward
        desired_vx = min(desired_vx, MAX_VX)

        # Stop close to cube
        if forward < STOP_DISTANCE or forward <= 0.0:
            desired_vx = 0.0
            desired_omega = 0.0

        return desired_vx, desired_omega

    def enter_search(self):
        self.search_omega = 0.6
        self.search_accumulated = 0.0
        self.search_max_rotation = 2 * pi


    def search_step(self):
        img = VisionHelper.simplify_img(
            self.camera.getImage(),
            self.camera.getWidth(),
            self.camera.getHeight(),
            32
        )

        self.cube_detector.perceive(img)

        if self.cube_detector.closest_cube_color() is not None:
            print(f"CUBE DETECTED! {self.cube_detector.closest_cube_color()}")
            self.state = "APPROACH"
            self.base.move(0.0, 0.0, 0.0)  # optional safety stop
            self.update_pose(0.0, 0.0)
            return

        self.base.move(0.0, 0.0, self.search_omega)
        self.update_pose(0.0, self.search_omega)

        # accumulate rotation
        dt = self.time_step / 1000.0
        self.search_accumulated += self.search_omega * dt

        if self.search_accumulated >= self.search_max_rotation:
            self.state = "WANDER"
            self.search_accumulated = 0

    def update_target_lock(self):
        objects = self.camera.getRecognitionObjects()
        objects = [o for o in objects if o.getId() not in self.handled_targets]

        # Keep current target if still visible
        if self.target_id is not None:
            target = next(
                (o for o in objects if o.getId() == self.target_id),
                None
            )
            if target is not None:
                self.target = target
                return True

        # Acquire closest new target
        if not objects:
            self.target = None
            self.target_id = None
            return False

        self.target = min(objects, key=lambda o: o.getPosition()[0])  # x = forward
        self.target_id = self.target.getId()
        return True

    def approach_step(self):
        if not self.update_target_lock():
            print("Lost target, returning to SEARCH")
            self.state = "SEARCH"
            return

        pos = self.target.getPosition()  # x = forward, y = lateral

        desired_vx, desired_omega = self.compute_desired_motion(pos)
        final_vx, final_omega = self.apply_fuzzy_navigation(desired_vx, desired_omega)

        if desired_vx == 0.0 and desired_omega == 0.0:
            self.arrival_counter += 1
        else:
            self.arrival_counter = 0

        # self.base.move(desired_vx, 0.0, desired_omega)
        self.update_pose(final_vx, final_omega)

        if self.arrival_counter >= self.ARRIVAL_CONFIRM_STEPS:
            print(f"ARRIVED at target {self.target_id}")
            self.base.move(0.0, 0.0, 0.0)
            self.update_pose(0.0, 0.0)

            self.arrival_counter = 0
            self.state = "PRE_GRAB"  # or GRAB, depending on your pipeline

    def get_current_target_color(self):
        colors = self.target.getColors()
        print(f"****CURRENT TARGET COLOR! {colors}****")
        if colors[0] == 1:
            return "red"
        elif colors[1] == 1:
            return "green"
        elif colors[2] == 1:
            return "blue"

    def grab_cube(self, robot, arm, gripper):
        timestep = int(robot.getBasicTimeStep())

        def wait(ms):
            steps = int(ms / timestep)
            for _ in range(steps):
                robot.step(timestep)
    
            # --- LOCK COLOR FIRST ---
        locked_color = None
        if self.target is not None:
            colors = self.target.getColors()
            if colors[0] > colors[1] and colors[0] > colors[2]:
                locked_color = "red"
            elif colors[1] > colors[0] and colors[1] > colors[2]:
                locked_color = "green"
            elif colors[2] > colors[0] and colors[2] > colors[1]:
                locked_color = "blue"

            # Safety check
        if locked_color is None:
            print("WARNING: Could not lock cube color, falling back to CNN")
            locked_color = self.cube_detector.closest_cube_color()

        print(f"🔒 LOCKED CUBE COLOR: {locked_color}")

        # 1. Make sure gripper is open
        gripper.release()
        wait(1000)

        # 2. Reset arm (safe pose)
        # arm.set_orientation(arm.FRONT)
        # arm.set_height(arm.RESET)
        # wait(5000)

        # 3. Lower arm to floor in front
        arm.set_height(arm.FRONT_FLOOR)
        wait(5000)

        # 4. Close gripper (grab cube)
        gripper.grip()
        wait(1000)

        # 5. Lift cube slightly
        arm.set_height(arm.FRONT_PLATE)
        wait(1000)

        arm.set_height(arm.RESET)
        wait(5000)
        # arm.set_height(arm.FRONT_CARDBOARD_BOX)
        # wait(2000)


        # colors = target.getColors()
        # print(f"Color RGB=({colors[0]:.0f},{colors[1]:.0f},{colors[2]:.0f})")
        # self.carried_color = self.cube_detector.closest_cube_color()
        # self.carried_color = self.get_current_target_color()
        self.carried_color = locked_color
        self.handled_targets.add(self.target_id)
        self.target = None
        self.target_id = None
        self.state = "TRANSPORT"
    
    def get_relative_goal_world(self, goal):
        dx = goal[0] - self.x
        dy = goal[1] - self.y
        return dx, dy

    def world_to_robot(self, dx, dy):
        """
        Convert world-frame vector to robot-frame.
        """
        rx =  cos(self.theta) * dx + sin(self.theta) * dy
        ry = -sin(self.theta) * dx + cos(self.theta) * dy
        return rx, ry

    def update_pose(self, vx, omega):
        """
        Dead reckoning pose update.
        vx: forward velocity (robot frame)
        omega: angular velocity (rad/s)
        """
        # Update orientation
        self.theta += omega * self.dt

        # Normalize angle (optional but healthy)
        if self.theta > pi:
            self.theta -= 2 * pi
        elif self.theta < -pi:
            self.theta += 2 * pi

        # Update position (world frame)
        self.x += vx * cos(self.theta) * self.dt
        self.y += vx * sin(self.theta) * self.dt

    def get_lidar_sectors(self):
        ranges = self.lidar.getRangeImage()
        clean = [min(r, 5.0) for r in ranges]

        l_min = min(clean[342:511])
        f_min = min(clean[171:341])
        r_min = min(clean[0:170])

        return l_min, f_min, r_min

    # def compute_transport_motion(self, goal_world):
    #     """
    #     Computes desired (vx, omega) toward a world-frame goal.
    #     Pure intent: no obstacle logic.
    #     """
    #     gx, gy = goal_world
    #     dx = gx - self.x
    #     dy = -(gy - self.y)

    #     # Distance to goal
    #     dist = hypot(dx, dy)

    #     print(f"{self.carried_color} BOX DISTANCE: {dist}")

    #     if dist < self.PRE_GRAB_FORWARD_DIST:
    #         return 0.0, 0.0

    #     # Desired heading in world frame
    #     desired_theta = atan2(dy, dx)

    #     # Heading error in robot frame
    #     heading_error = desired_theta - self.theta
    #     heading_error = atan2(
    #         sin(heading_error),
    #         cos(heading_error)
    #     )

    #     # Gains (tunable)
    #     K_OMEGA = 2.0
    #     K_V = 0.5

    #     desired_omega = K_OMEGA * heading_error
    #     desired_vx = min(K_V * dist, 0.4)

    #     return desired_vx, desired_omega

    def apply_fuzzy_navigation(self, desired_vx, desired_omega):
        l_min, f_min, r_min = self.get_lidar_sectors()

        vx, omega = calculate_fuzzy_control(
            l_min,
            f_min,
            r_min,
            desired_vx,
            desired_omega
        )

        self.base.move(vx, 0.0, omega)
        return vx, omega

    def transport_step(self):
        if self.carried_color not in self.BOX_POSITIONS:
            print("Unknown box color, aborting transport")
            self.state = "SEARCH"
            return

        box_pos = self.BOX_POSITIONS[self.carried_color]
        goal = self.compute_drop_goal(box_pos)

        print(f"GOING TO DROP AREA for {self.carried_color} at {goal}")

        # Emergency contact stop
        l_min, f_min, r_min = self.get_lidar_sectors()
        if f_min < self.FRONT_BLOCK_TOL:
            print("Front blocked near box, forcing stop")
            self.base.move(0.0, 0.0, 0.0)
            self.update_pose(0.0, 0.0)
            self.arrival_counter += 1
            if self.arrival_counter >= self.ARRIVAL_CONFIRM_STEPS:
                self.arrival_counter = 0
                self.state = "TRANSPORT_ALIGN"
            return

        desired_vx, desired_omega = self.compute_transport_motion(goal)

        if desired_vx == 0.0 and desired_omega == 0.0:
            self.arrival_counter += 1
        else:
            self.arrival_counter = 0

        # Close enough: disable avoidance, switch to alignment
        dx = goal[0] - self.x
        dy = (goal[1] - self.y)
        dist = hypot(dx, dy)

        dx = goal[0] - self.x

        # --- HARD STOP ZONE ---
        if dist < self.TRANSPORT_HARD_STOP_DIST:
            print("🛑 HARD STOP near box (transport)")
            self.base.move(0.0, 0.0, 0.0)
            self.update_pose(0.0, 0.0)

            self.arrival_counter += 1
            if self.arrival_counter >= self.ARRIVAL_CONFIRM_STEPS:
                self.arrival_counter = 0
                self.state = "TRANSPORT_ALIGN"
            return


        if dist < self.TRANSPORT_DIST_TOL:
            self.arrival_counter += 1
        else:
            self.arrival_counter = 0
        
        print(f"CURRENT DIST: {dist}")

        if dist < self.SLOW_RADIUS:
            print("SLOWING DOWN")
            # No fuzzy navigation near goal
            self.base.move(desired_vx, 0.0, desired_omega)
            self.update_pose(desired_vx, desired_omega)
        else:
            final_vx, final_omega = self.apply_fuzzy_navigation(desired_vx, desired_omega)
            self.update_pose(final_vx, final_omega)

        # final_vx, final_omega = self.apply_fuzzy_navigation(desired_vx, desired_omega)
        # self.update_pose(final_vx, final_omega)

        if self.arrival_counter >= self.ARRIVAL_CONFIRM_STEPS:
            print("ARRIVED at pre-drop area")
            self.base.move(0.0, 0.0, 0.0)
            self.update_pose(0.0, 0.0)
            self.arrival_counter = 0
            self.state = "TRANSPORT_ALIGN"


    def compute_drop_goal(self, box_pos):
        """
        Compute a safe pre-drop pose in front of the box.
        Assumes boxes face toward -X (arena center).
        """
        bx, by = box_pos

        gx = bx - self.DROP_OFFSET
        gy = by

        return gx, gy

    def compute_transport_motion(self, goal_world):
        gx, gy = goal_world

        dx = gx - self.x
        dy = (gy - self.y)  # keep your current fix

        dist = hypot(dx, dy)

        # print(f"{self.carried_color} DROP GOAL DISTANCE: {dist}")

        # Desired heading
        desired_theta = atan2(dy, dx)
        heading_error = desired_theta - self.theta
        heading_error = atan2(sin(heading_error), cos(heading_error))

        # --- Stop condition (pose-based, not just distance) ---
        if dist < self.TRANSPORT_DIST_TOL and abs(heading_error) < self.ALIGN_ANGLE_TOL:
            return 0.0, 0.0

        # --- Velocity shaping ---
        K_OMEGA = 2.0
        K_V = 0.6

        desired_omega = K_OMEGA * heading_error

        # Slow down near goal
        if dist < self.SLOW_RADIUS:
            print("TRANSPORT MOTION SLOWING")
            desired_vx = K_V * dist * (dist / self.SLOW_RADIUS)
        else:
            desired_vx = min(K_V * dist, 0.4)

        return desired_vx, desired_omega

    def run(self):

        prev_state = None

        while self.robot.step(self.time_step) != -1:
            print(f"CURRENT STATE: {self.state}")
            # print(f"CURRENT ROBOT POSITION: ({self.x}, {self.y})")
            if self.state != prev_state:
                if self.state == "SEARCH":
                    self.enter_search()
                prev_state = self.state
            if self.state == "SEARCH":
                self.search_step()
                #maybe I need a wander state in case the robot knows it hasn't stored every cube but failed to find one
            elif self.state == "APPROACH":
                self.approach_step()
            elif self.state == "PRE_GRAB":
                self.grab_cube(self.robot,self.arm, self.gripper)
            elif self.state == "TRANSPORT":
                self.transport_step()
            # elif self.state == "TRANSPORT_ALIGN":
            #     self.transport_align_step()
                # break

if __name__ == "__main__":
    controller = YouBotController()
    controller.run()
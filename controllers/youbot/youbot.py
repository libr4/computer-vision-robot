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

class YouBotController:

    def __init__(self):
        self.robot = Robot()
        self.time_step = int(self.robot.getBasicTimeStep())
        
        self.base = Base(self.robot)
        self.arm = Arm(self.robot)
        self.gripper = Gripper(self.robot)

        self.target_lost_steps = 0
        self.TARGET_LOST_MAX = 20   # number of steps to keep using last-seen info (tweak for your video)
        self.last_seen_pos = None
        self.last_seen_colors = None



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

        self.grab_start_time = None
        self.grab_step = 0             # Track which phase of grabbing we are in
        
        self.cube_detector = CnnCubePresenceAndColor('best_model.pth')

        self.target = None
        self.target_id = None

        self.carried_color = None

        self.BOX_POSITIONS = {
            "red":   [2.31,  0.01],
            "blue":  [0.48, 1.62],
            "green": [0.48,  -1.58],
        }

        # em metros
        self.x = -3.0      
        self.y = 0.0      
        self.theta = 0.0  

        self.dt = self.time_step / 1000.0

        self.DROP_OFFSET = 0.35        # distance in front of box
        # vermelho 60 azul 10
        self.TRANSPORT_DIST_TOL = {
            "red":0.60,
            "blue":0.10,
            "green":0.60
        }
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

        self.TRANSPORT_HARD_STOP_DIST = 0.05  
        self.ALIGN_ANGLE_TOL = 0.07           
        self.ALIGN_K = 2.0                   
        self.SIDE_K = 0.6                     
        self.SIDE_TOL = 0.02                  
        self.ALIGN_OMEGA_MAX = 1.5            
        self.ALIGN_VY_MAX = 0.15              

    def compute_desired_motion(self, obj_position):
        forward = obj_position[0]   
        side = obj_position[1]      

        k_turn = 3.0
        k_forward = 0.6
        MAX_VX = 0.4
        MAX_OMEGA = 2.5
        STOP_DISTANCE = 0.125

        desired_omega = -k_turn * side
        desired_omega = max(-MAX_OMEGA, min(desired_omega, MAX_OMEGA))

        desired_vx = k_forward * forward
        desired_vx = min(desired_vx, MAX_VX)

        if forward < STOP_DISTANCE or forward <= 0.0:
            desired_vx = 0.0
            desired_omega = 0.0

        return desired_vx, desired_omega

    def enter_search(self):
        self.search_omega = 0.6
        self.search_accumulated = 0.0
        self.search_max_rotation = 2 * pi


    def search_step_old(self):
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

        dt = self.time_step / 1000.0
        self.search_accumulated += self.search_omega * dt

        if self.search_accumulated >= self.search_max_rotation:
            self.state = "WANDER"
            self.search_accumulated = 0

    def search_step(self):
        img = VisionHelper.simplify_img(
            self.camera.getImage(),
            self.camera.getWidth(),
            self.camera.getHeight(),
            32
        )

        self.cube_detector.perceive(img)
        cnn_color = self.cube_detector.closest_cube_color()

        objects = self.camera.getRecognitionObjects()

        print(f"[SEARCH] CNN says: {cnn_color} | Recognition sees: {len(objects)} objects")

        if objects:
            self.target = min(objects, key=lambda o: o.getPosition()[0])
            self.target_id = self.target.getId()

            self.state = "APPROACH"
            self.base.move(0.0, 0.0, 0.0)
            self.update_pose(0.0, 0.0)
            return

        self.base.move(0.0, 0.0, self.search_omega)
        self.update_pose(0.0, self.search_omega)

        dt = self.time_step / 1000.0
        self.search_accumulated += self.search_omega * dt

        if self.search_accumulated >= self.search_max_rotation:
            self.search_accumulated = 0

    def update_target_lock(self):
        objects = self.camera.getRecognitionObjects()
        objects = [o for o in objects if o.getId() not in self.handled_targets]

        if self.target_id is not None:
            target = next(
                (o for o in objects if o.getId() == self.target_id),
                None
            )
            if target is not None:
                self.target = target
                return True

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
    
        locked_color = None
        if self.target is not None:
            colors = self.target.getColors()
            if colors[0] > colors[1] and colors[0] > colors[2]:
                locked_color = "red"
            elif colors[1] > colors[0] and colors[1] > colors[2]:
                locked_color = "green"
            elif colors[2] > colors[0] and colors[2] > colors[1]:
                locked_color = "blue"

        if locked_color is None:
            print("WARNING: Could not lock cube color, falling back to CNN")
            locked_color = self.cube_detector.closest_cube_color()

        gripper.release()
        wait(1000)

        arm.set_height(arm.FRONT_FLOOR)
        wait(5000)

        gripper.grip()
        wait(1000)

        arm.set_height(arm.FRONT_PLATE)
        wait(1000)

        arm.set_height(arm.RESET)
        wait(5000)
        self.carried_color = locked_color
        if self.target_id is not None:
            self.handled_targets.add(self.target_id)
        self.target = None
        self.target_id = None
        self.target_lost_steps = 0
        self.last_seen_pos = None
        self.last_seen_colors = None
        self.state = "TRANSPORT"

    
    def get_relative_goal_world(self, goal):
        dx = goal[0] - self.x
        dy = goal[1] - self.y
        return dx, dy

    def world_to_robot(self, dx, dy):
        rx =  cos(self.theta) * dx + sin(self.theta) * dy
        ry = -sin(self.theta) * dx + cos(self.theta) * dy
        return rx, ry

    def update_pose(self, vx, omega):
        self.theta += omega * self.dt

        if self.theta > pi:
            self.theta -= 2 * pi
        elif self.theta < -pi:
            self.theta += 2 * pi

        self.x += vx * cos(self.theta) * self.dt
        self.y += vx * sin(self.theta) * self.dt

    def get_lidar_sectors(self):
        ranges = self.lidar.getRangeImage()
        clean = [min(r, 5.0) for r in ranges]

        l_min = min(clean[342:511])
        f_min = min(clean[171:341])
        r_min = min(clean[0:170])

        return l_min, f_min, r_min

    def apply_fuzzy_navigation(self, desired_vx, desired_omega):
        l_min, f_min, r_min = self.get_lidar_sectors()

        if f_min < 0.4:
            desired_omega = 0.0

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

        l_min, f_min, r_min = self.get_lidar_sectors()
        if f_min < self.FRONT_BLOCK_TOL:
            print("Front blocked near box, forcing stop")
            self.base.move(0.0, 0.0, 0.0)
            self.update_pose(0.0, 0.0)
            self.arrival_counter += 1
            if self.arrival_counter >= self.ARRIVAL_CONFIRM_STEPS:
                self.arrival_counter = 0
                self.state = "DROP"
                # self.state = "TRANSPORT_ALIGN"
            return

        desired_vx, desired_omega = self.compute_transport_motion(goal)

        dx = goal[0] - self.x
        dy = (goal[1] - self.y)
        dist = hypot(dx, dy)

        dx = goal[0] - self.x

        if dist < self.TRANSPORT_HARD_STOP_DIST:
            self.base.move(0.0, 0.0, 0.0)
            self.update_pose(0.0, 0.0)

            self.arrival_counter += 1
            if self.arrival_counter >= self.ARRIVAL_CONFIRM_STEPS:
                self.arrival_counter = 0
                # self.state = "TRANSPORT_ALIGN"
                self.state = "DROP"
            return

        if dist < self.TRANSPORT_DIST_TOL[self.carried_color]:
            self.arrival_counter += 1
        else:
            self.arrival_counter = 0
        
        print(f"CURRENT DIST: {dist}")

        if dist < self.SLOW_RADIUS:
            print("SLOWING DOWN")
            self.base.move(desired_vx, 0.0, desired_omega)
            self.update_pose(desired_vx, desired_omega)
        else:
            final_vx, final_omega = self.apply_fuzzy_navigation(desired_vx, desired_omega)
            self.update_pose(final_vx, final_omega)

        if self.arrival_counter >= self.ARRIVAL_CONFIRM_STEPS:
            print("ARRIVED at pre-drop area")
            self.base.move(0.0, 0.0, 0.0)
            self.update_pose(0.0, 0.0)
            self.arrival_counter = 0
            self.state = "DROP"

    def compute_drop_goal(self, box_pos):
        bx, by = box_pos

        box_info = None
        for c, v in self.BOXES.items():
            if abs(v['pos'][0] - bx) < 1e-6 and abs(v['pos'][1] - by) < 1e-6:
                box_info = v
                break

        if box_info and 'theta' in box_info:
            theta_box = box_info['theta']
            gx = bx - self.DROP_OFFSET * cos(theta_box)
            gy = by - self.DROP_OFFSET * sin(theta_box)
            return gx, gy

        gx = bx - self.DROP_OFFSET
        gy = by
        return gx, gy


    def compute_transport_motion(self, goal_world):
        gx, gy = goal_world

        dx = gx - self.x
        dy = (gy - self.y)  # keep your current fix

        dist = hypot(dx, dy)

        desired_theta = atan2(dy, dx)
        heading_error = desired_theta - self.theta
        heading_error = atan2(sin(heading_error), cos(heading_error))

        K_OMEGA = 2.0
        K_V = 0.6

        desired_omega = K_OMEGA * heading_error

        if dist < self.SLOW_RADIUS:
            desired_vx = K_V * dist * (dist / self.SLOW_RADIUS)
        else:
            desired_vx = min(K_V * dist, 0.4)

        return desired_vx, desired_omega

    def transport_align_step(self):
        if self.carried_color not in self.BOX_POSITIONS:
            print("Unknown box color at align, aborting")
            self.state = "SEARCH"
            return

        bx, by = self.BOX_POSITIONS[self.carried_color]
        dx = bx - self.x
        dy = by - self.y

        desired_theta = atan2(dy, dx)
        heading_error = desired_theta - self.theta
        heading_error = atan2(sin(heading_error), cos(heading_error))

        omega_cmd = self.ALIGN_K * heading_error
        omega_cmd = max(-self.ALIGN_OMEGA_MAX, min(self.ALIGN_OMEGA_MAX, omega_cmd))

        rx, ry = self.world_to_robot(dx, dy)  # rx = forward distance, ry = lateral offset

        vy_cmd = 0.0
        if abs(heading_error) < (self.ALIGN_ANGLE_TOL * 3):
            if abs(ry) > self.SIDE_TOL:
                vy_cmd = -self.SIDE_K * ry   # negative because world_to_robot's ry sign
                vy_cmd = max(-self.ALIGN_VY_MAX, min(self.ALIGN_VY_MAX, vy_cmd))

        if abs(heading_error) < self.ALIGN_ANGLE_TOL and abs(ry) < self.SIDE_TOL:
            print("TRANSPORT_ALIGN: aligned to box")
            self.base.move(0.0, 0.0, 0.0)
            self.update_pose(0.0, 0.0)
            self.state = "DROP"  # or next logical state, e.g. "DROP_PREP" / "TRANSPORT_ALIGN_DONE"
            return

        self.base.move(0.0, vy_cmd, omega_cmd)
        self.update_pose(0.0, omega_cmd)

    def drop_cube(self, robot, arm, gripper):
        timestep = int(robot.getBasicTimeStep())

        def wait(ms):
            steps = int(ms / timestep)
            for _ in range(steps):
                robot.step(timestep)

        print("DROPPING CUBE")

        self.base.move(0.0, 0.0, 0.0)
        self.update_pose(0.0, 0.0)
        wait(1000)

        arm.set_orientation(arm.FRONT)
        wait(2000)

        arm.set_height(arm.FRONT_CARDBOARD_BOX)
        wait(5000)

        gripper.release()
        wait(1000)

        wait(1000)

        arm.set_height(arm.FRONT_PLATE)
        wait(2000)

        arm.set_height(arm.RESET)
        wait(2000)

        self.carried_color = None
        self.state = "SEARCH"



    def run(self):

        prev_state = None

        while self.robot.step(self.time_step) != -1:
            # print(f"CURRENT STATE: {self.state}")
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
            elif self.state == "DROP":
                self.drop_cube(self.robot, self.arm, self.gripper)
                # break

if __name__ == "__main__":
    controller = YouBotController()
    controller.run()
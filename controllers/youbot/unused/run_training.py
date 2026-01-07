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

    def run_training(self):
        print("=== DATA COLLECTION MODE ===")

        width = self.camera.getWidth()
        height = self.camera.getHeight()

        save_root = "dataset"
        counters = {
            "none": 0,
            "red": 0,
            "green": 0,
            "blue": 0,
            "rejected": 0
        }

        for cls in ["none", "red", "green", "blue", "rejected"]:
            os.makedirs(os.path.join(save_root, cls), exist_ok=True)

        SAMPLE_EVERY_N_STEPS = 10
        step_count = 0

        while self.robot.step(self.time_step) != -1:
            step_count += 1

            # --- MOVE USING FUZZY AVOIDANCE ---
            range_data = self.lidar.getRangeImage()
            clean = [min(x, 5.0) for x in range_data]

            r_min = min(clean[0:170])
            f_min = min(clean[171:341])
            l_min = min(clean[342:511])

            vx, omega = calculate_fuzzy_control_former(l_min, f_min, r_min)

            # Add gentle rotation bias to guarantee exploration
            # omega += 0.2

            self.base.move(vx, 0.0, omega)

            # --- SAMPLE CAMERA ---
            if step_count % SAMPLE_EVERY_N_STEPS != 0:
                continue

            image = self.camera.getImage()
            raw = np.frombuffer(image, np.uint8).reshape((height, width, 4))
            raw = raw[:, :, :3]  # RGB

            # Resize for MLP
            img = cv2.resize(raw, (32, 32))

            # --- LABEL USING RECOGNITION (CHEAT, TRAINING ONLY) ---
            objs = self.camera.getRecognitionObjects()

            if not objs:
                label = "none"
            else:
                closest = min(objs, key=lambda o: o.getPosition()[0])
                color = closest.getColors()  # or getColor(), depending on API

                visible, roi = is_cube_visually_visible(raw, closest)
                # Adjust mapping if needed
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

            # --- SAVE IMAGE ---
            fname = f"{label}_{counters[label]:05d}.png"
            path = os.path.join(save_root, label, fname)
            ok = cv2.imwrite(path, img)
            if not ok:
                print("FAILED TO WRITE:", path)
            counters[label] += 1

            # Optional logging
            if sum(counters.values()) % 50 == 0:
                print("Samples:", counters)

    def run_final(self):
        print("Fuzzy Navigation Active...")
        target = None
        target_id = None

        while self.robot.step(self.time_step) != -1:
            # objects = self.camera.getRecognitionObjects()
            # objects = [o for o in objects if o.getId() not in self.handled_targets]
            objects = self.perception.visible_targets(self.handled_targets)
            objects = self.camera.getRecognitionObjects()
            # objects = [o for o in objects if o.getId() not in ignored_ids]

            desired_vx = 0.0
            desired_omega = 0.0

            # =====================
            # GRAB STATE
            # =====================
            if self.state == "GRAB":
                self.base.move(0.0, 0.0, 0.0)

                if not self.gripper.is_closed():
                    print("Closing gripper")
                    self.gripper.grip()
                    self.grab_start_time = self.robot.getTime()
                    continue

                if self.robot.getTime() - self.grab_start_time >= self.GRAB_DURATION:
                    print(f"GRABBED cube {target_id}")
                    self.handled_targets.add(target_id)
                    self.state = "SEARCH"
                print("Object secured")
                self.state = "SEARCH"
                continue

            # =====================
            # TARGET LOCKING
            # =====================
            if target_id is not None:
                target = next((o for o in objects if o.getId() == target_id), None)
                if target is None:
                    target_id = None
                    self.state = "SEARCH"
            else:
                target = None

            # =====================
            # SEARCH STATE
            # =====================
            if self.state == "SEARCH":
                if objects:
                    target = min(objects, key=lambda o: abs(o.getPosition()[0]))
                    target_id = target.getId()
                    self.state = "APPROACH"
                else:
                    # Active intelligent search
                    self.base.move(0.0, 0.0, 0.6)
                    continue

            # =====================
            # APPROACH STATE
            # =====================
            if self.state == "APPROACH" and target is not None:
                pos = target.getPosition()

                desired_vx, desired_omega = self.compute_desired_motion(pos)

                if desired_vx == 0.0 and desired_omega == 0.0:
                    self.arrival_counter += 1
                else:
                    self.arrival_counter = 0

                if self.arrival_counter >= self.ARRIVAL_CONFIRM_STEPS:
                    print(f"ARRIVED at target {target_id}")
                    self.handled_targets.add(target_id)

                    target = None
                    target_id = None
                    self.arrival_counter = 0

                    self.state = "GRAB"
                    self.grab_start_time = self.robot.getTime()
                    self.base.move(0.0, 0.0, 0.0)
                    continue
            # =====================
            # PRE-GRAB STATE (precise alignment, NO fuzzy)
            # =====================
            if self.state == "PRE_GRAB":
                if target is None:
                    self.state = "SEARCH"
                    continue

                pos = target.getPosition()
                forward = pos[0]   # distance to cube
                side = pos[1]      # left/right offset

                # 1. Rotate to center cube
                if abs(side) > self.PRE_GRAB_X_TOL:
                    omega = -self.PRE_GRAB_ROT_SPEED * side
                    omega = max(-0.6, min(omega, 0.6))
                    self.base.move(0.0, 0.0, omega)
                    continue

                # 2. Move forward slowly to grabbing distance
                if forward > self.PRE_GRAB_FORWARD_DIST:
                    self.base.move(self.PRE_GRAB_FWD_SPEED, 0.0, 0.0)
                    continue

                # 3. Ready to grab
                print(f"PRE_GRAB aligned with target {target_id}")
                self.base.move(0.0, 0.0, 0.0)

                self.handled_targets.add(target_id)
                target_id = None
                self.state = "GRAB"
                self.grab_start_time = self.robot.getTime()
                continue

            # =====================
            # LIDAR + FUZZY CONTROL
            # =====================
            range_data = self.lidar.getRangeImage()
            clean_data = [x if x < 5.0 else 5.0 for x in range_data]

            r_min = min(clean_data[0:170])
            f_min = min(clean_data[171:341])
            l_min = min(clean_data[342:511])

            vx, omega = calculate_fuzzy_control_former(
                l_min, f_min, r_min, 
                # desired_vx, desired_omega
            )

            if vx > 14.80:
                vx = 14.80

            self.base.move(vx, 0.0, omega)

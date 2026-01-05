import numpy as np
import cv2

class VisionHelper:
    @staticmethod
    def simplify_img(image, width, height, dims):
        raw = np.frombuffer(image, np.uint8).reshape((height, width, 4))
        raw = raw[:, :, :3]  # RGB

        return cv2.resize(raw, (dims, dims));
    
    @staticmethod
    def get_full_image(camera):
        """
        Returns the full-resolution camera image as a BGR numpy array.
        Compatible with OpenCV.
        """
        width = camera.getWidth()
        height = camera.getHeight()

        # Raw image buffer from Webots (BGRA)
        img = camera.getImage()

        # Convert buffer to numpy array
        img = np.frombuffer(img, np.uint8).reshape((height, width, 4))

        # Drop alpha channel (BGRA -> BGR)
        img = img[:, :, :3]

        return img

    def get_cube_relative_position(frame, target_color):
        """
        Calculates the 3D relative position of a 0.03m cube.
        Returns: [forward_distance_m, lateral_offset_normalized] or None
        """
        # --- 1. SETTINGS & CALIBRATION ---
        FOCAL_LENGTH_PX = 154.5097  # Derived from your FOV/Width
        CUBE_REAL_WIDTH_M = 0.03    # 3cm cubes
        
        # --- 2. COLOR SEGMENTATION (HSV) ---
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        
        # Define ranges based on simulator colors
        color_ranges = {
            'red': [
                (np.array([0, 120, 70]), np.array([10, 255, 255])),
                (np.array([170, 120, 70]), np.array([180, 255, 255]))
            ],
            'green': [(np.array([35, 100, 40]), np.array([85, 255, 255]))],
            'blue':  [(np.array([100, 150, 40]), np.array([140, 255, 255]))]
        }
        
        if target_color not in color_ranges:
            return None

        # Create mask for the target color
        mask = None
        for (lower, upper) in color_ranges[target_color]:
            curr_mask = cv2.inRange(hsv, lower, upper)
            mask = curr_mask if mask is None else cv2.bitwise_or(mask, curr_mask)
        
        # Noise reduction
        kernel = np.ones((3,3), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

        # --- 3. CONTOUR ANALYSIS ---
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        if not contours:
            return None
            
        # Get largest blob (closest target)
        largest_contour = max(contours, key=cv2.contourArea)
        x, y, w, h = cv2.boundingRect(largest_contour)
        
        # --- 4. GEOMETRIC CALCULATIONS ---
        # Width of the bounding box is our best proxy for distance
        pixel_width = float(w)
        
        # Distance Formula: D = (RealWidth * FocalLength) / PixelWidth
        forward = (CUBE_REAL_WIDTH_M * FOCAL_LENGTH_PX) / pixel_width
        
        # Center Offset: (CubeCenter - ImageCenter) / (HalfWidth)
        # Returns -1.0 (left edge) to 1.0 (right edge)
        img_width = frame.shape[1]
        pixel_center = x + (w / 2.0)
        side = (pixel_center - (img_width / 2.0)) / (img_width / 2.0)
        
        return [forward, side]


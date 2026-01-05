from behavior.vision import Vision
import torch
import json
import torchvision.transforms as T

from behavior.models.cnn_v2 import CNNv2


class CnnCubePresenceAndColor(Vision):
    def __init__(self, model_path, class_map_path=None):
        self.torch = torch

        # 1. Recreate architecture
        self.model = CNNv2(num_classes=4)

        # 2. Load weights
        state_dict = torch.load(model_path, map_location="cpu")
        self.model.load_state_dict(state_dict)

        # 3. Inference mode
        self.model.eval()

        self.inference_transform = T.Compose([
            T.ToTensor(),  # uint8 HWC → float CHW in [0,1]
            T.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])

        # 4. Load label mapping if available
        if class_map_path:
            with open(class_map_path) as f:
                self.class_to_idx = json.load(f)
            self.idx_to_class = {v: k for k, v in self.class_to_idx.items()}
        else:
            # fallback (only if you know the order!)
            self.idx_to_class = {
                0: "blue",
                1: "green",
                2: "none",
                3: "red",
            }

        self._closest_cube_color = None

    def perceive(self, image):
        # image: numpy (H, W, C), uint8, RGB, 32x32
        input_tensor = self.inference_transform(image).unsqueeze(0)

        with torch.no_grad():
            logits = self.model(input_tensor)

        pred_idx = logits.argmax(dim=1).item()
        label = self.idx_to_class[pred_idx]

        self._closest_cube_color = None if label == "none" else label

    def closest_cube_color(self):
        return self._closest_cube_color

import torch
import cv2
import numpy as np

class DepthPredictor:
    def __init__(self, model_path=None, device='cpu'):
        self.device = torch.device(device)
        if model_path:
            self.model = torch.hub.load("intel-isl/MiDaS", "MiDaS_small", trust_repo=True)
            self.model.load_state_dict(torch.load(model_path, map_location=self.device))
        else:
            self.model = torch.hub.load("intel-isl/MiDaS", "MiDaS_small", trust_repo=True)
        self.model.to(self.device)
        self.model.eval()
        self.transforms = torch.hub.load("intel-isl/MiDaS", "transforms")
        self.transform = self.transforms.small_transform

    def predict(self, image, img_size=256):
        img = cv2.resize(image, (img_size, img_size))
        input_batch = self.transform(img).to(self.device)
        if input_batch.dim() == 3:
            input_batch = input_batch.unsqueeze(0)
        if input_batch.dim() == 5:
            input_batch = input_batch.squeeze(1)
        with torch.no_grad():
            prediction = self.model(input_batch)
            prediction = torch.nn.functional.interpolate(
                prediction.unsqueeze(1),
                size=image.shape[:2],
                mode="bicubic",
                align_corners=False,
            ).squeeze()
        output = prediction.cpu().numpy()
        min_val, max_val = np.min(output), np.max(output)
        if max_val - min_val > 0:
            output = (output - min_val) / (max_val - min_val)
        else:
            output = np.zeros_like(output)
        return output

import numpy as np
import cv2
from segment_anything import sam_model_registry, SamPredictor

class ObjectIsolator:
    def __init__(self, model_path, device='cpu'):
        self.sam = sam_model_registry["vit_h"](checkpoint=model_path)
        self.sam.to(device)
        self.predictor = SamPredictor(self.sam)

    def isolate_object(self, image, box=None, point=None):
        self.predictor.set_image(image)
        if box is not None:
            masks, scores, logits = self.predictor.predict(box=np.array([box]), multimask_output=False)
        elif point is not None:
            masks, scores, logits = self.predictor.predict(point_coords=np.array([point]), point_labels=np.array([1]), multimask_output=False)
        else:
            h, w = image.shape[:2]
            box = [w*0.1, h*0.1, w*0.9, h*0.9]
            masks, scores, logits = self.predictor.predict(box=np.array([box]), multimask_output=False)
        mask = masks[0].astype(np.uint8) * 255
        masked_img = cv2.bitwise_and(image, image, mask=mask)
        return mask, masked_img

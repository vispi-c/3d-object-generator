import numpy as np
import open3d as o3d

class BackProjector:
    def __init__(self, focal_length=1.0):
        self.focal_length = focal_length

    def project(self, depth_map, mask):
        h, w = depth_map.shape
        i, j = np.indices((h, w))
        z = depth_map * 0.9 + 0.1
        x = (j - w / 2) * z / self.focal_length
        y = (i - h / 2) * z / self.focal_length
        mask_flat = mask.flatten() > 0
        points = np.stack([x.flatten(), y.flatten(), z.flatten()], axis=1)
        points = points[mask_flat]
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(points)
        return pcd

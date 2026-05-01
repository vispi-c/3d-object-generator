import numpy as np
import open3d as o3d

class PointCloudAccumulator:
    def __init__(self, voxel_size=0.01):
        self.global_cloud = None
        self.voxel_size = voxel_size
        self.cumulative_transform = np.eye(4)

    def add_frame(self, pcd, max_correspondence_distance=0.1,
                  fitness_threshold=0.15, max_iterations=50):
        """Add a frame's point cloud with ICP alignment."""
        if self.global_cloud is None:
            self.global_cloud = self._voxel_downsample(pcd)
            return np.eye(4)

        threshold = max_correspondence_distance
        reg_p2p = o3d.pipelines.registration.registration_icp(
            pcd, self.global_cloud, threshold, np.eye(4),
            o3d.pipelines.registration.TransformationEstimationPointToPoint(),
            o3d.pipelines.registration.ICPConvergenceCriteria(
                max_iteration=max_iterations
            )
        )

        if reg_p2p.fitness < fitness_threshold:
            print(f"Warning: Low ICP fitness ({reg_p2p.fitness:.3f})")

        self.cumulative_transform = reg_p2p.transformation @ self.cumulative_transform
        pcd_aligned = pcd.transform(self.cumulative_transform)

        self.global_cloud += pcd_aligned
        self.global_cloud = self._voxel_downsample(self.global_cloud)

        return self.cumulative_transform

    def _voxel_downsample(self, pcd, voxel_size=None):
        """Downsample point cloud using voxel grid."""
        if voxel_size is None:
            voxel_size = self.voxel_size
        pcd_down = pcd.voxel_down_sample(voxel_size)
        return pcd_down

    def get_global_cloud(self):
        """Return the accumulated global point cloud."""
        return self.global_cloud

    def clear(self):
        """Reset the accumulator."""
        self.global_cloud = None
        self.cumulative_transform = np.eye(4)

    def remove_outliers(self, nb_neighbors=30, std_ratio=2.0):
        """Remove statistical outliers from global cloud."""
        if self.global_cloud is None:
            return
        cl, ind = self.global_cloud.remove_statistical_outlier(
            nb_neighbors=nb_neighbors, std_ratio=std_ratio
        )
        self.global_cloud = self.global_cloud.select_by_index(ind)

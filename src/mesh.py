import open3d as o3d
import numpy as np

class MeshGenerator:
    def __init__(self, poisson_depth=8):
        self.poisson_depth = poisson_depth

    def generate(self, pcd):
        pcd = pcd.voxel_down_sample(voxel_size=0.01)
        pcd.estimate_normals(search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=0.1, max_nn=30))
        pcd.orient_normals_towards_camera_location(camera_location=np.array([0., 0., -1.]))
        mesh, densities = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(pcd, depth=self.poisson_depth)
        vertices_to_remove = densities < np.quantile(densities, 0.1)
        mesh.remove_vertices_by_index(np.where(vertices_to_remove)[0])
        mesh.remove_degenerate_triangles()
        mesh.remove_unreferenced_vertices()
        return mesh

    def export(self, mesh, output_path):
        """
        Exports the mesh as a binary STL.
        """
        mesh.compute_vertex_normals()
        o3d.io.write_triangle_mesh(output_path, mesh, write_ascii=False)
        return output_path

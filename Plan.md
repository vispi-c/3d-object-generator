# 3D Object Generator - Implementation Plan

## Project Goal
Develop a pipeline that converts single RGB images or video sequences into watertight, 3D-printable `.stl` meshes using lightweight AI models.

## Core Architecture & Stack
* **Segmentation:** Meta SAM for object isolation.
* **Depth Estimation:** MiDaS-Small for relative depth mapping.
* **3D Processing:** Open3D for point cloud back-projection and Poisson Surface Reconstruction.
* **Target Environment:** CPU or AMD GPU (via ROCm) support.

---

## 1. Single Image Pipeline (Completed)
1. **Object Isolation**: Use SAM to create a binary mask.
2. **Depth Prediction**: Use MiDaS to generate a depth map.
3. **Back-Projection**: Project depth to 3D coordinates.
4. **Mesh Generation**: Poisson surface reconstruction to generate a watertight STL.

---

## 2. Video-to-3D Reconstruction (In Progress)

### Goal
Accumulate point clouds from multiple video frames and merge them into a single, high-fidelity 3D model instead of a sequence of jittery meshes.

### Proposed Approach: Global Point Cloud Accumulation
Instead of per-frame meshing, we will use a "Collect $\rightarrow$ Align $\rightarrow$ Merge $\rightarrow$ Mesh" workflow.

#### A. Camera Pose Estimation & Alignment
Since we use monocular video, we will use **Iterative Closest Point (ICP)** registration from Open3D to align consecutive frames.
- **Initial Frame**: The first frame's point cloud defines the global origin.
- **Sequential Alignment**: For each subsequent frame, use `open3d.pipelines.registration.registration_icp` to align the current frame with the accumulated global cloud.
- **Transformation**: Each frame's point cloud is transformed by the cumulative matrix before being added to the global set.

#### B. Implementation Steps
1. **Enhance `BackProjector` (`src/projection.py`)**: Modify `project()` to accept an optional `transformation_matrix` and apply `pcd.transform(transformation_matrix)` before returning.
2. **Point Cloud Manager (New Utility)**: Implement a logic to handle global accumulation and ICP alignment.
3. **Update `video_to_3d.py`**:
    - Change the loop from "Project $\rightarrow$ Mesh $\rightarrow$ Export" to "Project $\rightarrow$ Align $\rightarrow$ Accumulate".
    - Perform a final global cleanup (outlier removal).
    - Run Poisson reconstruction **once** on the final combined point cloud.

#### C. Verification Plan
1. **Visual Inspection**: Compare the merged STL vs. a sequence of per-frame STLs.
2. **Alignment Test**: Log transformation matrices to ensure camera motion is captured.
3. **Performance Check**: Monitor RAM usage to ensure voxel downsampling manages point cloud size.

---

## 3. Deployment & Environment
* **Dockerfile.cpu**: Python 3.12-slim, CPU-only PyTorch.
* **Dockerfile.gpu**: ROCm PyTorch for AMD GPU acceleration.
* **CLAUDE.md**: Project guide for build and run instructions.

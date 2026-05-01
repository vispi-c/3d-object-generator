# 3D Object Generator

## Project Overview
Converts single RGB images into watertight, 3D-printable `.stl` meshes using a 5-phase pipeline. Optimized for both CPU and AMD GPU (ROCm) deployment via Docker.

## Architecture

### Pipeline Phases
1. **Segmentation**: Meta SAM (`vit_h`) isolates the object from the background.
2. **Depth Estimation**: MiDaS-Small predicts relative depth mapping.
3. **Back-Projection**: Converts 2D+Depth to 3D point cloud using Open3D.
4. **Surface Reconstruction**: Poisson reconstruction generates a watertight, manifold mesh.
5. **Export**: Binary STL output.

### Key Files
- `main.py`: Entry point. CLI args: `--input`, `--output`, `--device {cpu,cuda}`, `--img_size`, `--poisson_depth`.
- `src/segmentation.py`: `ObjectIsolator` class.
- `src/depth.py`: `DepthPredictor` class (uses `trust_repo=True`).
- `src/projection.py`: `BackProjector` class.
- `src/mesh.py`: `MeshGenerator` class (Poisson depth=8 default).
- `src/point_cloud.py`: `PointCloudAccumulator` class (ICP alignment, global accumulation).

## Building & Running

### CPU Build (Default)
```bash
docker build -t 3d-reconstruct-cpu -f environment/Dockerfile.cpu .
docker run --rm -v $(pwd):/app -v /path/to/images:/images 3d-reconstruct-cpu --input /images/input.jpg --output output.stl
```

### GPU Build (AMD ROCm)
```bash
docker build -t 3d-reconstruct-gpu -f environment/Dockerfile.gpu .
docker run --rm --device /dev/kfd --device /dev/dri -v $(pwd):/app -v /path/to/images:/images 3d-reconstruct-gpu --input /images/input.jpg --output output.stl --device cuda
```

### Video Processing (Global Accumulation)

Converts video sequences into a single merged 3D model using ICP alignment:

```bash
# CPU
docker run --rm -v $(pwd):/app -v /path/to/videos:/videos 3d-reconstruct-cpu python video_to_3d.py --input /videos/input.mp4 --output output.stl

# GPU
docker run --rm --device /dev/kfd --device /dev/dri -v $(pwd):/app -v /path/to/videos:/videos 3d-reconstruct-gpu python video_to_3d.py --input /videos/input.mp4 --output output.stl --device cuda

# With debug output (saves intermediate point clouds)
docker run --rm -v $(pwd):/app -v /path/to/videos:/videos 3d-reconstruct-cpu python video_to_3d.py --input /videos/input.mp4 --output output.stl --debug
```

**Options:**
- `--fps N`: Extract N frames per second (default: 1)
- `--voxel_size N`: Voxel downsampling size for point cloud merging (default: 0.01)
- `--icp_max_iter N`: Maximum ICP iterations per frame (default: 50)
- `--debug`: Save intermediate point clouds as PLY files

**How it works:** Instead of creating one STL per frame, the pipeline aligns each frame's point cloud using Iterative Closest Point (ICP) registration and merges them into a single global point cloud before final mesh reconstruction.

**Note:** `--device cuda` is the correct flag for both NVIDIA (CUDA) and AMD (ROCm) GPUs.

## Dependencies
- **AI Models**: PyTorch (ROCm for GPU, CPU for CPU image), SAM, MiDaS.
- **3D Processing**: Open3D, NumPy, OpenCV.
- **Docker**: Two separate images to avoid dependency conflicts (`rocm/pytorch` for GPU, `python:3.12-slim` for CPU).

## Troubleshooting
- **403 Forbidden (MiDaS)**: Fixed via `trust_repo=True` in `src/depth.py`.
- **Interactive Prompt in Docker**: Handled by the above flag; no user input needed.
- **GPU Not Detected**: Ensure you pass `--device cuda` and mount `/dev/kfd` and `/dev/dri` for AMD.

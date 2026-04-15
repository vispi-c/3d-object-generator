# CPU-3D-Reconstruct

**CPU-3D-Reconstruct** is a lightweight Python pipeline designed to transform single RGB images into 3D-printable `.stl` meshes. Unlike most modern 3D AI projects, this is optimized specifically for **CPU-only environments**, making it accessible for laptops, budget hardware, and users without dedicated GPUs.

-----

## 🚀 Overview

The pipeline utilizes a multi-stage approach to "lift" 2D pixels into 3D space:

1.  **Segmentation:** Isolates the target object using Meta's SAM-v3 Tiny.
2.  **Depth Estimation:** Generates a relative depth map via MiDaS-Small.
3.  **Back-Projection:** Maps 2D coordinates + depth into a 3D point cloud.
4.  **Poisson Reconstruction:** Converts the point cloud into a watertight, printable mesh.

-----

## 🛠️ System Requirements

  - **CPU:** 4+ cores recommended (e.g., Intel i5/i7 or AMD Ryzen).
  - **RAM:** 4GB minimum (8GB recommended).
  - **OS:** Windows, macOS, or Linux.
  - **Python:** 3.10 or higher.

-----

## 📦 Installation

```bash
# Clone the repository
git clone [[https://github.com/your-username/cpu-3d-reconstruct](https://github.com/vispi-c/3d-object-generator)](https://github.com/vispi-c/3d-object-generator).git
cd cpu-3d-reconstruct

# Create a virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install CPU-specific dependencies
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install opencv-python pillow open3d tqdm segment-anything
```

-----

## 🖥️ Usage

1.  **Prepare Models:** Download `sam_vit_tiny.pth` and place it in the `/weights` folder.
2.  **Run Pipeline:**
    ```bash
    python main.py --input examples/object.jpg --output model.stl
    ```
3.  **Options:**
      * `--img_size`: Set to `128` for ultra-low memory usage (default `256`).
      * `--poisson_depth`: Adjust mesh detail (range 7-9).

-----

## 📐 How It Works

The pipeline follows a deterministic geometric plan to ensure efficiency on a CPU.

1.  **Masking:** The SAM-v3 Tiny model identifies the object and ignores background noise. This ensures the final 3D model doesn't have "floaters" or artifacts from the scenery.
2.  **Depth Generation:** MiDaS predicts how far each pixel is from the camera lens.
3.  **Mesh Generation:** Using Open3D, we perform Poisson Surface Reconstruction, which "wraps" a skin around the point cloud to ensure it is watertight (manifold), a requirement for 3D printing.

-----

# Build the image
docker build -t cpu-3d-reconstruct .
# Run the container (mounting the current directory for output)
docker run -v $(pwd):/app cpu-3d-reconstruct


-----

## 🏁 Roadmap & Future Work

While this project is primarily focused on **CPU accessibility**, future iterations will expand capabilities for different hardware tiers:

### **Main Focus: CPU Optimization**

  * [ ] **INT8 Quantization:** Further reduce RAM footprint by quantizing SAM and MiDaS weights.
  * [ ] **Multi-threading:** Optimize the back-projection loop using Numba or C++ extensions for faster processing.
  * [ ] **Auto-Crop:** Implement a lightweight focus-check to automatically center the segmentation box.

### **Next Steps: GPU Acceleration (Future Work)**

  * **CUDA/TensorRT Support:** Add a hardware detection layer to automatically switch to the `vit_h` (Large) SAM model and `MiDaS-Large` when a GPU is detected for higher fidelity.
  * **Instant-NGP Integration:** Implement a "Multi-View" mode that uses GPU-accelerated NeRF (Neural Radiance Fields) for users who provide 10+ photos of an object.
  * **Real-time Preview:** A GPU-based GUI to visualize the mesh growth in real-time as the depth map is computed.

-----

## 📄 License

MIT License - See [LICENSE](https://www.google.com/search?q=LICENSE) for details.

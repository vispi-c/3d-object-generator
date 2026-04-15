---

## **Project Goal**
**Objective:** Develop a CPU-only Python pipeline that converts a single RGB image into a watertight, 3D-printable `.stl` mesh using lightweight AI models.

### **1. Core Architecture & Stack**
* **Segmentation:** Meta SAM-v3 Tiny (`vit_t`) for object isolation.
* **Depth Estimation:** MiDaS-Small (Tiny) for relative depth mapping.
* **3D Processing:** Open3D for point cloud back-projection and Poisson Surface Reconstruction.
* **Target Environment:** CPU-only (no CUDA), ~4GB RAM minimum.

---

## **2. Implementation Plan**

### **Phase 1: Environment Setup**
* Install `torch` (CPU version), `torchvision`, `opencv-python`, `pillow`, and `open3d`.
* Download pre-trained weights: `sam_vit_tiny.pth` and `MiDaS_small`.

### **Phase 2: Object Isolation (SAM-tiny)**
1.  Load the RGB image.
2.  Define a bounding box or point prompt to target the object.
3.  Generate a binary mask to remove background noise (crucial for clean 3D geometry).
4.  Multiply the original image by the mask to create a "masked" RGB input.

### **Phase 3: Depth Prediction (MiDaS-tiny)**
1.  Resize the masked image to $256 \times 256$ (to optimize CPU performance).
2.  Run the MiDaS-Small inference to obtain a relative depth map.
3.  Normalize the depth map for consistency.

### **Phase 4: 3D Reconstruction (Back-Projection)**
1.  Create a 3D coordinate grid $(X, Y, Z)$ based on the depth map.
2.  Assume a focal length ($f = 1.0$ or derived from EXIF) and center the principal point.
3.  Formula for back-projection:
    * $X = (j - W/2) \cdot \frac{depth}{f}$
    * $Y = (i - H/2) \cdot \frac{depth}{f}$
    * $Z = depth$



### **Phase 5: Mesh Generation & Cleanup**
1.  **Voxel Down-sampling:** Reduce point density to speed up the Poisson step.
2.  **Poisson Surface Reconstruction:** Use `create_from_point_cloud_poisson` with a depth parameter of 8 or 9 to generate a watertight mesh.
3.  **Refinement:** Remove degenerate triangles and unreferenced vertices.
4.  **Export:** Save as binary `.stl`.

---

## **3. Resource Constraints & Benchmarks**
* **Memory Management:** Keep image resolution at $256 \times 256$ to stay under 3GB peak RAM.
* **Performance:** Expected runtime on a 4-core CPU is ~30–45 seconds per image.
* **Validation:** Use `mesh.is_watertight()` to ensure the output is ready for a 3D slicer (Cura/PrusaSlicer).

---

## **4. Suggested Dataset for Testing**
* **ShapeNetCore (Subset):** For ground-truth comparison.
* **MiDaS-eval-set:** For validating depth accuracy on various objects.

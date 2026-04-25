import argparse
import cv2
import numpy as np
from src.segmentation import ObjectIsolator
from src.depth import DepthPredictor
from src.projection import BackProjector
from src.mesh import MeshGenerator

def main():
    parser = argparse.ArgumentParser(description="CPU-3D-Reconstruct: Convert image to 3D STL")
    parser.add_argument("--input", required=True, help="Path to input RGB image")
    parser.add_argument("--output", default="model.stl", help="Path to output STL file")
    parser.add_argument("--img_size", type=int, default=256, help="Internal image size for processing (default: 256)")
    parser.add_argument("--poisson_depth", type=int, default=8, help="Poisson reconstruction depth (default: 8)")
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"], help="Device to run on (cpu or cuda). Defaults to cpu.")
    parser.add_argument("--sam_weights", default="weights/sam_vit_t_4b9610.pth", help="Path to SAM weights")
    parser.add_argument("--midas_weights", default="weights/midas_small.pth", help="Path to MiDaS weights")

    args = parser.parse_args()

    print(f"--- Starting Reconstruction Pipeline ---")
    print(f"Input: {args.input}")
    print(f"Output: {args.output}")

    # Device Validation
    import torch
    device = args.device
    if device == "cuda" and not torch.cuda.is_available():
        print("Warning: CUDA/ROCm device requested but not available. Falling back to CPU.")
        device = "cpu"
    print(f"Using device: {device}")

    # 1. Load Image
    image = cv2.imread(args.input)
    if image is None:
        print("Error: Could not load image.")
        return
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    # 2. Object Isolation (Phase 2)
    print("Isolating object using SAM...")
    isolator = ObjectIsolator(args.sam_weights, device=device)
    mask, masked_img = isolator.isolate_object(image)

    # 3. Depth Prediction (Phase 3)
    print("Predicting depth using MiDaS...")
    predictor = DepthPredictor(args.midas_weights, device=device)
    depth_map = predictor.predict(masked_img, img_size=args.img_size)

    # 4. Back-Projection (Phase 4)
    print("Projecting to 3D point cloud...")
    projector = BackProjector()
    pcd = projector.project(depth_map, mask)

    # 5. Mesh Generation (Phase 5)
    print("Generating watertight mesh...")
    generator = MeshGenerator(poisson_depth=args.poisson_depth)
    mesh = generator.generate(pcd)

    print(f"Exporting mesh to {args.output}...")
    generator.export(mesh, args.output)

    print(f"--- Process Complete! Output saved to {args.output} ---")

if __name__ == "__main__":
    main()

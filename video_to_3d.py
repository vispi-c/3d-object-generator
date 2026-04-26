import argparse
import cv2
import os
from src.segmentation import ObjectIsolator
from src.depth import DepthPredictor
from src.projection import BackProjector
from src.mesh import MeshGenerator
import torch

def main():
    parser = argparse.ArgumentParser(description="Video to 3D STL Sequence")
    parser.add_argument("--input", required=True, help="Path to input video file")
    parser.add_argument("--output_dir", default="output_stl_sequence", help="Directory to save STL files")
    parser.add_argument("--fps", type=int, default=1, help="Frames per second to extract (default: 1)")
    parser.add_argument("--img_size", type=int, default=256, help="Internal image size (default: 256)")
    parser.add_argument("--poisson_depth", type=int, default=8, help="Poisson reconstruction depth (default: 8)")
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"], help="Device (cpu or cuda)")
    parser.add_argument("--sam_weights", default="weights/sam_vit_h.pth", help="Path to SAM weights")
    parser.add_argument("--midas_weights", default="weights/midas_small.pth", help="Path to MiDaS weights")

    args = parser.parse_args()

    # Device Validation
    device = args.device
    if device == "cuda" and not torch.cuda.is_available():
        print("Warning: CUDA/ROCm not available. Falling back to CPU.")
        device = "cpu"

    os.makedirs(args.output_dir, exist_ok=True)

    # Initialize Pipeline Components
    print("Initializing Pipeline...")
    isolator = ObjectIsolator(args.sam_weights, device=device)
    predictor = DepthPredictor(args.midas_weights, device=device)
    projector = BackProjector()
    generator = MeshGenerator(poisson_depth=args.poisson_depth)

    # Open Video
    cap = cv2.VideoCapture(args.input)
    if not cap.isOpened():
        print(f"Error: Could not open video {args.input}")
        return

    video_fps = cap.get(cv2.CAP_PROP_FPS)
    frame_interval = max(1, int(video_fps / args.fps))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    print(f"Video FPS: {video_fps:.2f} | Total Frames: {total_frames}")
    print(f"Extracting 1 frame every {frame_interval} frames...")

    frame_count = 0
    saved_count = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if frame_count % frame_interval == 0:
            saved_count += 1
            print(f"Processing frame {frame_count}...")

            # Pipeline
            image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mask, masked_img = isolator.isolate_object(image)
            depth_map = predictor.predict(masked_img, img_size=args.img_size)
            pcd = projector.project(depth_map, mask)
            mesh = generator.generate(pcd)

            output_path = os.path.join(args.output_dir, f"frame_{saved_count:04d}.stl")
            generator.export(mesh, output_path)

        frame_count += 1

    cap.release()
    print(f"--- Process Complete! {saved_count} meshes saved to {args.output_dir} ---")

if __name__ == "__main__":
    main()

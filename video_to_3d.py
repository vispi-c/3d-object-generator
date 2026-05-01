import argparse
import cv2
import os
from src.segmentation import ObjectIsolator
from src.depth import DepthPredictor
from src.projection import BackProjector
from src.mesh import MeshGenerator
from src.point_cloud import PointCloudAccumulator
import torch
import open3d as o3d

def main():
    parser = argparse.ArgumentParser(description="Video to 3D STL (Global Accumulation)")
    parser.add_argument("--input", required=True, help="Path to input video file")
    parser.add_argument("--output", default="output.stl", help="Output STL file path")
    parser.add_argument("--fps", type=int, default=1, help="Frames per second to extract")
    parser.add_argument("--img_size", type=int, default=256, help="Internal image size")
    parser.add_argument("--poisson_depth", type=int, default=8, help="Poisson depth")
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"], help="Device")
    parser.add_argument("--sam_weights", default="weights/sam_vit_h.pth")
    parser.add_argument("--midas_weights", default="weights/midas_small.pth")
    parser.add_argument("--voxel_size", type=float, default=0.01, help="Voxel downsampling size")
    parser.add_argument("--icp_max_iter", type=int, default=50, help="ICP max iterations")
    parser.add_argument("--debug", action="store_true", help="Save intermediate point clouds")

    args = parser.parse_args()

    device = args.device
    if device == "cuda" and not torch.cuda.is_available():
        print("Warning: CUDA/ROCm not available. Falling back to CPU.")
        device = "cpu"

    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)

    print("Initializing Pipeline...")
    isolator = ObjectIsolator(args.sam_weights, device=device)
    predictor = DepthPredictor(args.midas_weights, device=device)
    projector = BackProjector()
    generator = MeshGenerator(poisson_depth=args.poisson_depth)
    accumulator = PointCloudAccumulator(voxel_size=args.voxel_size)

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
            print(f"Processing frame {frame_count}...", end=" ")

            image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mask, masked_img = isolator.isolate_object(image)
            depth_map = predictor.predict(masked_img, img_size=args.img_size)
            pcd = projector.project(depth_map, mask)

            transform = accumulator.add_frame(pcd, max_iterations=args.icp_max_iter)
            print(f"ICP fitness added, cumulative transform: [{transform[0,3]:.2f}, {transform[1,3]:.2f}, {transform[2,3]:.2f}]")

            if args.debug:
                debug_path = f"debug_cloud_{saved_count:04d}.ply"
                o3d.io.write_point_cloud(debug_path, pcd)
                print(f"  Saved debug cloud to {debug_path}")

        frame_count += 1

    cap.release()

    print(f"\n--- Processing {saved_count} frames ---")
    print("Removing outliers from global point cloud...")
    accumulator.remove_outliers()

    global_cloud = accumulator.get_global_cloud()
    if global_cloud is None or len(global_cloud.points) == 0:
        print("Error: No points accumulated. Check video input.")
        return

    print(f"Global point cloud: {len(global_cloud.points)} points")
    print("Generating mesh with Poisson reconstruction...")
    mesh = generator.generate(global_cloud)

    print(f"Exporting to {args.output}")
    generator.export(mesh, args.output)
    print(f"--- Complete! STL saved to {args.output} ---")

if __name__ == "__main__":
    main()

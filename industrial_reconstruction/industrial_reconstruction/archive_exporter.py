import argparse
import json
from pathlib import Path

import numpy as np
import open3d as o3d

from src.industrial_reconstruction.utility.file import read_pose


def _sorted_files(path: Path, suffix: str):
    return sorted(p for p in path.glob(f"*{suffix}") if p.is_file())


def _load_intrinsics(archive_dir: Path):
    intrinsic_path = archive_dir / "camera_intrinsic.json"
    return o3d.io.read_pinhole_camera_intrinsic(str(intrinsic_path))


def export_archive_pointclouds(
    archive_dir: Path,
    output_dir: Path,
    depth_scale: float,
    depth_trunc: float,
    voxel_size: float,
):
    color_dir = archive_dir / "color"
    depth_dir = archive_dir / "depth"
    pose_dir = archive_dir / "pose"

    intrinsics = _load_intrinsics(archive_dir)
    color_files = _sorted_files(color_dir, ".jpg") + _sorted_files(color_dir, ".png")
    depth_files = _sorted_files(depth_dir, ".png")
    pose_files = _sorted_files(pose_dir, ".pose")

    frame_count = min(len(color_files), len(depth_files), len(pose_files))
    if frame_count == 0:
        raise RuntimeError(f"No complete color/depth/pose triplets found in {archive_dir}")

    output_dir.mkdir(parents=True, exist_ok=True)
    combined_cloud = o3d.geometry.PointCloud()
    manifest = []

    for idx in range(frame_count):
        color = o3d.io.read_image(str(color_files[idx]))
        depth = o3d.io.read_image(str(depth_files[idx]))
        pose = read_pose(str(pose_files[idx]))

        rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
            color,
            depth,
            depth_scale=depth_scale,
            depth_trunc=depth_trunc,
            convert_rgb_to_intensity=False,
        )
        cloud = o3d.geometry.PointCloud.create_from_rgbd_image(rgbd, intrinsics)
        cloud.transform(pose)
        if voxel_size > 0.0:
            cloud = cloud.voxel_down_sample(voxel_size)

        frame_name = f"frame_{idx:06d}.ply"
        frame_path = output_dir / frame_name
        o3d.io.write_point_cloud(str(frame_path), cloud, write_ascii=False, compressed=False)

        combined_cloud += cloud
        manifest.append(
            {
                "frame_index": idx,
                "color_file": color_files[idx].name,
                "depth_file": depth_files[idx].name,
                "pose_file": pose_files[idx].name,
                "output_file": frame_name,
                "num_points": len(cloud.points),
                "pose": pose.tolist(),
            }
        )

    combined_path = output_dir / "combined_frames.ply"
    manifest_path = output_dir / "manifest.json"
    o3d.io.write_point_cloud(str(combined_path), combined_cloud, write_ascii=False, compressed=False)
    manifest_path.write_text(json.dumps(manifest, indent=2))

    print(f"Exported {frame_count} frame point clouds to {output_dir}")
    print(f"Wrote combined cloud to {combined_path}")
    print(f"Wrote frame manifest to {manifest_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Export archived reconstruction frames as world-space point clouds."
    )
    parser.add_argument("archive_dir", type=Path, help="Archive directory with color/depth/pose folders")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Where to write per-frame point clouds. Defaults to <archive_dir>/frame_clouds",
    )
    parser.add_argument("--depth-scale", type=float, default=1000.0)
    parser.add_argument("--depth-trunc", type=float, default=1.5)
    parser.add_argument(
        "--voxel-size",
        type=float,
        default=0.003,
        help="Optional downsampling voxel size in meters; set to 0 to disable",
    )
    args = parser.parse_args()

    archive_dir = args.archive_dir.resolve()
    output_dir = args.output_dir.resolve() if args.output_dir else archive_dir / "frame_clouds"
    export_archive_pointclouds(
        archive_dir=archive_dir,
        output_dir=output_dir,
        depth_scale=args.depth_scale,
        depth_trunc=args.depth_trunc,
        voxel_size=args.voxel_size,
    )


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Export landmarks and keyframe poses from a stella_vslam map.msg file."""

from __future__ import annotations

import argparse
from pathlib import Path

import msgpack
import numpy as np
from scipy.spatial.transform import Rotation as R

from coord_frames import VIEWER_ALIGN
from pointcloud_colors import infer_start_timestamp, sample_landmark_colors

try:
    import open3d as o3d
except ImportError:
    o3d = None


def load_map(path: Path):
    with path.open("rb") as f:
        return msgpack.unpack(f, raw=False)


def extract_poses(keyfrms: dict):
    keyfrms_tum = []
    keyfrm_points = []
    for keyfrm in keyfrms.values():
        trans_cw = np.asarray(keyfrm["trans_cw"], dtype=np.float64).reshape(3, 1)
        rot_cw = R.from_quat(keyfrm["rot_cw"]).as_matrix()
        pose_cw = np.eye(4)
        pose_cw[:3, :3] = rot_cw
        pose_cw[:3, 3:4] = trans_cw
        pose_wc = np.linalg.inv(pose_cw)
        pose_wc = VIEWER_ALIGN @ pose_wc

        trans = pose_wc[:3, 3]
        quat = R.from_matrix(pose_wc[:3, :3]).as_quat()  # x,y,z,w
        timestamp = keyfrm.get("ts", keyfrm.get("timestamp", 0.0))
        keyfrms_tum.append(
            f"{timestamp:.9f} {trans[0]:.9f} {trans[1]:.9f} {trans[2]:.9f} "
            f"{quat[0]:.9f} {quat[1]:.9f} {quat[2]:.9f} {quat[3]:.9f}\n"
        )
        keyfrm_points.append(trans)
    return keyfrms_tum, np.asarray(keyfrm_points, dtype=np.float64)


def extract_landmark_positions(landmarks: dict) -> np.ndarray:
    points = []
    for lm in landmarks.values():
        pos = np.asarray(lm["pos_w"], dtype=np.float64).reshape(3)
        pos_h = VIEWER_ALIGN @ np.append(pos, 1.0)
        points.append(pos_h[:3])
    return np.asarray(points, dtype=np.float64)


def default_landmark_colors(n: int) -> np.ndarray:
    return np.tile(np.array([0.2, 0.6, 1.0], dtype=np.float64), (n, 1))


def write_ply(path: Path, points: np.ndarray, colors: np.ndarray | None = None):
    with path.open("w", encoding="utf-8") as f:
        f.write("ply\nformat ascii 1.0\n")
        f.write(f"element vertex {len(points)}\n")
        f.write("property float x\nproperty float y\nproperty float z\n")
        if colors is not None:
            f.write("property uchar red\nproperty uchar green\nproperty uchar blue\n")
        f.write("end_header\n")
        for i, p in enumerate(points):
            if colors is None:
                f.write(f"{p[0]:.6f} {p[1]:.6f} {p[2]:.6f}\n")
            else:
                c = np.clip(colors[i] * 255.0, 0, 255).astype(np.uint8)
                f.write(
                    f"{p[0]:.6f} {p[1]:.6f} {p[2]:.6f} "
                    f"{c[0]} {c[1]} {c[2]}\n"
                )


def write_pcd(path: Path, points: np.ndarray, colors: np.ndarray | None = None):
    if o3d is None:
        return
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points)
    if colors is not None:
        pcd.colors = o3d.utility.Vector3dVector(colors)
    o3d.io.write_point_cloud(str(path), pcd)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("map_msg", type=Path)
    parser.add_argument("-o", "--output-dir", type=Path, required=True)
    parser.add_argument(
        "--image-source",
        type=Path,
        default=None,
        help="Video or image directory to sample landmark RGB from keyframe observations",
    )
    parser.add_argument("--frame-skip", type=int, default=1)
    parser.add_argument(
        "--start-timestamp",
        type=float,
        default=None,
        help="SLAM timestamp of first frame (default: first line of frame_trajectory.tum in output dir)",
    )
    args = parser.parse_args()

    data = load_map(args.map_msg)
    keyfrms = data["keyframes"]
    landmarks = data["landmarks"]

    args.output_dir.mkdir(parents=True, exist_ok=True)

    tum_lines, keyfrm_points = extract_poses(keyfrms)
    with (args.output_dir / "keyframes.tum").open("w", encoding="utf-8") as f:
        f.writelines(tum_lines)

    lm_points = extract_landmark_positions(landmarks)
    if args.image_source is not None and args.image_source.exists():
        start_ts = args.start_timestamp
        if start_ts is None:
            start_ts = infer_start_timestamp(args.output_dir)
        cache_dir = args.output_dir / ".frame_cache" / args.image_source.stem
        lm_colors = sample_landmark_colors(
            landmarks,
            keyfrms,
            args.image_source,
            frame_skip=args.frame_skip,
            start_timestamp=start_ts,
            cache_dir=cache_dir,
        )
    else:
        lm_colors = default_landmark_colors(len(lm_points))

    write_ply(args.output_dir / "landmarks.ply", lm_points, lm_colors)
    write_pcd(args.output_dir / "landmarks.pcd", lm_points, lm_colors)

    write_ply(args.output_dir / "keyframes.ply", keyfrm_points, None)
    print(f"Exported {len(lm_points)} landmarks, {len(keyfrm_points)} keyframes -> {args.output_dir}")


if __name__ == "__main__":
    main()

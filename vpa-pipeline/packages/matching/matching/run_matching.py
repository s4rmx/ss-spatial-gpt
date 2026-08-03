"""Headless Zone B: DINOv2 VPR matching (no-DTW) for a run_dir."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# Allow importing pipeline_utils_site from packages/matching root
_PKG = Path(__file__).resolve().parents[1]
if str(_PKG) not in sys.path:
    sys.path.insert(0, str(_PKG))

from pipeline_utils_site import (  # noqa: E402
    attach_bundle_fields,
    build_overlap_mask,
    copy_stella_plys_to_outputs,
    embed_frames_dinov2,
    estimate_pose_step_scale,
    export_pose_trajectory_ply,
    load_images_rgb,
    load_stella_bundle,
    plot_baseline_disagreement,
    render_matched_pairs_video,
    run_hybrid_matching,
    ssim_map_and_score,
    trajectory_stats,
)


def _plot_traj(a, b, la, lb, title, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(a[:, 0], a[:, 1], "b-", label=la, linewidth=1)
    ax.plot(b[:, 0], b[:, 1], "r-", label=lb, linewidth=1)
    ax.set_aspect("equal")
    ax.legend()
    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    ax.set_title(title)
    plt.tight_layout()
    plt.savefig(out_path, dpi=120)
    plt.close(fig)


def run_matching(
    *,
    run_dir: Path,
    stella_export: Path | None = None,
    conf_pair_min: float = 0.35,
    image_max_side: int = 1024,
    vpr_batch_size: int = 2,
    w_pose: float = 0.35,
    w_vpr: float = 0.65,
    skip_video: bool = False,
) -> Path:
    run_dir = run_dir.resolve()
    out = run_dir
    fig_dir = out / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    export = stella_export or (run_dir / "stella" / "scan1_final")
    if not (export / "manifest.json").exists():
        raise FileNotFoundError(f"No Stella export at {export}. Run Zone A first.")

    # Constants (match nodtw notebook)
    vpr_band_frac = 0.25
    ssim_change_threshold = 0.80
    pose_step_mult = 15
    pose_refine_band = 15
    pose_factor_floor = 0.0
    pose_cost_path_frac = 0.15
    max_residual_m = 0.5
    matching_mode = "nodtw"

    print(f"run_dir: {out}")
    print(f"stella_export: {export}")

    bundle = load_stella_bundle(export)
    ply_map = copy_stella_plys_to_outputs(bundle, out)
    print(f"run1 frames: {bundle['n1']}  run2 frames: {bundle['n2']}")
    for k, v in ply_map.items():
        print(f"  PLY {k}: {v}")

    c1_raw = bundle["poses1_viewer"]
    c2 = bundle["poses2_viewer"]
    c1_aligned = bundle["poses1_aligned"]

    stats1 = trajectory_stats(c1_raw, "run1_unaligned")
    stats2 = trajectory_stats(c2, "run2_reference")
    stats_aligned = trajectory_stats(c1_aligned, "run1_aligned_to_run2")
    step1_stats = {"run1": stats1, "run2": stats2, "run1_aligned": stats_aligned}
    (out / "step1_trajectory_stats.json").write_text(
        json.dumps(step1_stats, indent=2) + "\n", encoding="utf-8"
    )

    _plot_traj(
        c1_raw, c2, "run1 (native)", "run2 (ref)", "Before alignment",
        fig_dir / "step1_trajectories_before.png",
    )
    _plot_traj(
        c1_aligned, c2, "run1 aligned", "run2 (ref)", "After Sim(3) alignment",
        fig_dir / "step2_trajectories_aligned.png",
    )

    export_pose_trajectory_ply(c1_aligned, c2, out / "step2_poses_trajectories.ply")
    pose_step_scale = estimate_pose_step_scale(c1_aligned, c2)
    pose_tol_units = pose_step_mult * pose_step_scale
    print(f"pose_tol_units: {pose_tol_units:.4f}")

    align_stats = {
        "reference": "run2 (scan2)",
        "source_warped": "run1 (scan1)",
        "n_run1": bundle["n1"],
        "n_run2": bundle["n2"],
        "sim3_json": str(bundle["sim3_path"]),
        "pose_step_scale": pose_step_scale,
        "pose_tol_units": pose_tol_units,
        "POSE_STEP_MULT": pose_step_mult,
    }
    (out / "step2_alignment_stats.json").write_text(
        json.dumps(align_stats, indent=2) + "\n", encoding="utf-8"
    )

    print(f"Embedding frames (max_side={image_max_side}) ...")
    embeds1 = embed_frames_dinov2(
        bundle["image_paths1"],
        cache_path=out / "vpr_embeds_run1.npy",
        batch_size=vpr_batch_size,
        load_max_side=image_max_side,
    )
    embeds2 = embed_frames_dinov2(
        bundle["image_paths2"],
        cache_path=out / "vpr_embeds_run2.npy",
        batch_size=vpr_batch_size,
        load_max_side=image_max_side,
    )

    print("Loading downscaled images ...")
    images1 = load_images_rgb(bundle["image_paths1"], max_side=image_max_side)
    images2 = load_images_rgb(bundle["image_paths2"], max_side=image_max_side)

    sim_mat = embeds1 @ embeds2.T
    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(sim_mat, aspect="auto", origin="lower", cmap="viridis", vmin=0, vmax=1)
    ax.set_xlabel("run2 index")
    ax.set_ylabel("run1 index")
    ax.set_title("VPR cosine similarity matrix (DINOv2 ViT-L)")
    plt.colorbar(im, ax=ax)
    plt.tight_layout()
    plt.savefig(fig_dir / "step3a_vpr_similarity_matrix.png", dpi=120)
    plt.close(fig)

    print(f"Matching mode: {matching_mode}")
    overlap_mask = build_overlap_mask(
        bundle["n1"],
        bundle["n2"],
        bundle["slam_frames1"],
        bundle["localization_csv"],
        max_residual_m,
    )
    n_overlap_rows = int(overlap_mask.any(axis=1).sum())

    match_run = run_hybrid_matching(
        poses1_aligned=bundle["poses1_aligned"],
        poses2=bundle["poses2_viewer"],
        embeds1=embeds1,
        embeds2=embeds2,
        overlap_mask=overlap_mask,
        pose_tol=pose_tol_units,
        refine_band=pose_refine_band,
        pose_factor_floor=pose_factor_floor,
        w_pose=w_pose,
        w_vpr=w_vpr,
        band_frac=vpr_band_frac,
        pose_cost_path_frac=pose_cost_path_frac,
        conf_min=conf_pair_min,
        use_dtw=False,
    )

    path_anchor = match_run["anchor_path"]
    path_refined = match_run["refined_path"]
    pose_dists = match_run["pose_dists"]
    pairs = match_run["pairs"]

    cosims = [p["vpr_cosim"] for p in pairs]
    pose_ratios = [p["pose_ratio"] for p in pairs]
    confident = [p for p in pairs if p["combined"] >= conf_pair_min]
    coverage_gaps = [
        {"run1_index": p["run1_index"], "reason": "low_confidence", "combined": p["combined"]}
        for p in pairs
        if p["combined"] < conf_pair_min
    ]
    for i, sf in enumerate(bundle["slam_frames1"]):
        if not overlap_mask[i].any():
            coverage_gaps.append({"run1_index": i, "slam_frame": sf, "reason": "outside_overlap"})

    aligned_pairs_out = attach_bundle_fields(pairs, bundle)
    j_nearest = pose_dists.argmin(axis=1)
    refine_offsets = [abs(p["run2_index"] - int(j_nearest[p["run1_index"]])) for p in pairs]
    anchor_offsets = [
        abs(path_anchor[k][1] - int(j_nearest[path_anchor[k][0]]))
        for k in range(len(path_anchor))
    ]

    matching_stats = {
        **match_run["stats"],
        "matching_mode": matching_mode,
        "w_pose": w_pose,
        "w_vpr": w_vpr,
        "band_frac": vpr_band_frac,
        "pose_step_scale": pose_step_scale,
        "pose_tol_units": pose_tol_units,
        "POSE_STEP_MULT": pose_step_mult,
        "POSE_REFINE_BAND": pose_refine_band,
        "median_refine_offset_from_pose_nearest": float(np.median(refine_offsets)) if refine_offsets else None,
        "median_anchor_offset_from_pose_nearest": float(np.median(anchor_offsets)) if anchor_offsets else None,
        "overlap_run1_frames": n_overlap_rows,
    }

    (out / "step3_aligned_pairs.json").write_text(
        json.dumps(aligned_pairs_out, indent=2) + "\n", encoding="utf-8"
    )
    (out / "step3_matching_stats.json").write_text(
        json.dumps(matching_stats, indent=2) + "\n", encoding="utf-8"
    )
    (out / "step3_dtw_stats.json").write_text(
        json.dumps(matching_stats, indent=2) + "\n", encoding="utf-8"
    )
    (out / "step3_coverage_gaps.json").write_text(
        json.dumps(coverage_gaps, indent=2) + "\n", encoding="utf-8"
    )

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].hist(cosims, bins=40, color="steelblue", edgecolor="white")
    axes[0].axvline(conf_pair_min, color="red", linestyle="--", label=f"conf min {conf_pair_min}")
    axes[0].set_xlabel("VPR cosine similarity")
    axes[0].set_title("Matched pair VPR cosim (no-DTW)")
    axes[0].legend()
    axes[1].hist(pose_ratios, bins=40, color="coral", edgecolor="white")
    axes[1].axvline(pose_step_mult, color="red", linestyle="--")
    axes[1].set_xlabel("pose_dist / pose_tol")
    axes[1].set_title("Scale-relative pose distance ratio")
    plt.tight_layout()
    plt.savefig(fig_dir / "step3b_vpr_cosim_histogram.png", dpi=120)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 6))
    pi_a, pj_a = zip(*path_anchor) if path_anchor else ([], [])
    pi_r, pj_r = zip(*path_refined) if path_refined else ([], [])
    ax.scatter(pj_a, pi_a, s=8, c="cyan", alpha=0.5, label="anchor")
    ax.scatter(pj_r, pi_r, s=8, c="white", alpha=0.7, label="refined")
    ax.set_xlabel("run2 index")
    ax.set_ylabel("run1 index")
    ax.set_title("no-DTW matching path")
    ax.legend()
    plt.tight_layout()
    plt.savefig(fig_dir / "step3c_matching_path.png", dpi=150)
    plt.close(fig)

    top_pairs = sorted(confident, key=lambda p: p["combined"], reverse=True)[:6]
    if top_pairs:
        fig, axes = plt.subplots(len(top_pairs), 2, figsize=(10, 3 * len(top_pairs)))
        if len(top_pairs) == 1:
            axes = np.array([axes])
        for row, p in enumerate(top_pairs):
            i, j = p["run1_index"], p["run2_index"]
            axes[row, 0].imshow(images1[i])
            axes[row, 0].set_title(f"run1 i={i}")
            axes[row, 0].axis("off")
            axes[row, 1].imshow(images2[j])
            axes[row, 1].set_title(f"run2 j={j} conf={p['combined']:.3f}")
            axes[row, 1].axis("off")
        plt.tight_layout()
        plt.savefig(fig_dir / "step3d_sample_pairs.png", dpi=150)
        plt.close(fig)

    # SSIM
    ssim_scores = []
    change_candidates = []
    for p in pairs:
        if p["combined"] < conf_pair_min:
            continue
        i, j = p["run1_index"], p["run2_index"]
        ssim, _ = ssim_map_and_score(images1[i], images2[j])
        p["ssim"] = ssim
        ssim_scores.append(ssim)
        rec = {
            "run1_index": i,
            "run2_index": j,
            "run1_source_index": bundle["source_indices1"][i],
            "run2_source_index": bundle["source_indices2"][j],
            "vpr_cosim": p["vpr_cosim"],
            "combined": p["combined"],
            "ssim": ssim,
        }
        if ssim < ssim_change_threshold:
            change_candidates.append(rec)

    change_stats = {
        "ssim_threshold": ssim_change_threshold,
        "conf_min": conf_pair_min,
        "n_evaluated": len(ssim_scores),
        "mean_ssim": float(np.mean(ssim_scores)) if ssim_scores else None,
        "n_change_candidates": len(change_candidates),
    }
    (out / "step4_change_stats.json").write_text(
        json.dumps(change_stats, indent=2) + "\n", encoding="utf-8"
    )
    (out / "step4_change_candidates.json").write_text(
        json.dumps(change_candidates, indent=2) + "\n", encoding="utf-8"
    )
    if ssim_scores:
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.hist(ssim_scores, bins=40, color="darkorange", edgecolor="white")
        ax.axvline(ssim_change_threshold, color="red", linestyle="--")
        ax.set_xlabel("SSIM")
        plt.tight_layout()
        plt.savefig(fig_dir / "step4_ssim_histogram.png", dpi=120)
        plt.close(fig)

    if not skip_video:
        video_out = out / "matched_pairs_top_bottom.mp4"
        render_matched_pairs_video(
            pairs,
            images1,
            images2,
            video_out,
            fps=5.0,
            conf_min=conf_pair_min,
            source_indices1=bundle["source_indices1"],
            source_indices2=bundle["source_indices2"],
        )
        print(f"Video: {video_out}")

    baseline_stats = plot_baseline_disagreement(
        pairs,
        bundle["correspondence_pairs"],
        bundle["source_indices1"],
        bundle["source_indices2"],
        fig_dir / "step5_baseline_disagreement.png",
        conf_min=conf_pair_min,
    )
    (out / "step5_baseline_comparison.json").write_text(
        json.dumps(baseline_stats, indent=2) + "\n", encoding="utf-8"
    )

    summary = {
        "pipeline": "site_vpa_stella_vpr_nodtw",
        "matching_mode": matching_mode,
        "reference_frame": "run2 (scan2)",
        "stella_export": str(export),
        "outputs_dir": str(out),
        "constants": {
            "W_POSE": w_pose,
            "W_VPR": w_vpr,
            "VPR_BAND_FRAC": vpr_band_frac,
            "CONF_PAIR_MIN": conf_pair_min,
            "SSIM_CHANGE_THRESHOLD": ssim_change_threshold,
            "POSE_STEP_MULT": pose_step_mult,
            "POSE_REFINE_BAND": pose_refine_band,
            "pose_step_scale": pose_step_scale,
            "pose_tol_units": pose_tol_units,
            "MAX_RESIDUAL_M": max_residual_m,
        },
        "step1": step1_stats,
        "step2": align_stats,
        "step3": matching_stats,
        "step4": change_stats,
        "step5_baseline": baseline_stats,
        "n_confident_pairs": len(confident),
    }
    summary_path = out / "pipeline_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {summary_path}")
    print(f"Confident pairs: {len(confident)}")
    return summary_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Zone B no-DTW VPR matching")
    parser.add_argument("--run-dir", type=Path, required=True, help="data/runs/{run_id}")
    parser.add_argument("--stella-export", type=Path, default=None)
    parser.add_argument("--conf-min", type=float, default=float(os.environ.get("CONF_PAIR_MIN", "0.35")))
    parser.add_argument("--image-max-side", type=int, default=int(os.environ.get("IMAGE_MAX_SIDE", "1024")))
    parser.add_argument("--vpr-batch-size", type=int, default=int(os.environ.get("VPR_BATCH_SIZE", "2")))
    parser.add_argument("--skip-video", action="store_true")
    args = parser.parse_args(argv)

    run_matching(
        run_dir=args.run_dir,
        stella_export=args.stella_export,
        conf_pair_min=args.conf_min,
        image_max_side=args.image_max_side,
        vpr_batch_size=args.vpr_batch_size,
        skip_video=args.skip_video,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

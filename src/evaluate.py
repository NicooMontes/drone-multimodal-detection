"""
MMAUD Single-Modality RGB Baseline Evaluation & Supervisor Plotting Script.

Temporally aligns the 30Hz RGB baseline trajectory predictions with the 5Hz Leica MS60
3D ground truth [t, x, y, z] using linear or nearest-neighbor interpolation and computes:
  (a) Detection Precision & Recall (with distance gating threshold)
  (b) 3D Mean Euclidean Tracking Error (meters) and RMSE
  (c) Trajectory Smoothness (RMS 3D acceleration m/s^2 and RMS 3D jerk m/s^3)
  (d) Per-frame inference latency (ms) and throughput (FPS)
Plus generates a publication-ready 3D + multi-view matplotlib trajectory plot comparing
Ground Truth vs. RGB Baseline for supervisor meetings.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Tuple
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.dataset_loader import MMAUDSequenceLoader
from src.rgb_baseline import RGBBaselinePipeline


def align_trajectories(
    pred_df: pd.DataFrame,
    gt_df: pd.DataFrame,
    method: str = "linear",
) -> pd.DataFrame:
    """
    Temporally align high-rate RGB predictions (e.g. 30Hz) to the 5Hz Leica MS60 ground
    truth timestamps using either 'linear' interpolation or 'nearest' neighbor matching.
    """
    if pred_df.empty or gt_df.empty:
        raise ValueError("Cannot align empty prediction or ground truth DataFrames.")

    pred_sorted = pred_df.sort_values("timestamp").reset_index(drop=True)
    gt_sorted = gt_df.sort_values("t").reset_index(drop=True)

    t_pred = pred_sorted["timestamp"].to_numpy(dtype=np.float64)
    t_gt = gt_sorted["t"].to_numpy(dtype=np.float64)

    # Filter GT to overlapping temporal window
    valid_mask = (t_gt >= t_pred[0]) & (t_gt <= t_pred[-1])
    gt_aligned = gt_sorted.loc[valid_mask].copy().reset_index(drop=True)
    t_eval = gt_aligned["t"].to_numpy(dtype=np.float64)

    interp_cols = ["x", "y", "z", "vx", "vy", "vz", "heading", "confidence"]

    if method == "nearest":
        indices = np.searchsorted(t_pred, t_eval, side="left")
        indices = np.clip(indices, 0, len(t_pred) - 1)
        prev_idx = np.maximum(indices - 1, 0)
        choose_prev = np.abs(t_eval - t_pred[prev_idx]) < np.abs(t_eval - t_pred[indices])
        best_idx = np.where(choose_prev, prev_idx, indices)

        for col in interp_cols:
            gt_aligned[f"pred_{col}"] = pred_sorted[col].to_numpy()[best_idx]
        gt_aligned["detected"] = pred_sorted["detected"].to_numpy()[best_idx]
    else:
        for col in interp_cols:
            gt_aligned[f"pred_{col}"] = np.interp(
                t_eval, t_pred, pred_sorted[col].to_numpy(dtype=np.float64)
            )
        # Nearest-frame detection flag for recall calculation
        nearest_idx = np.clip(np.round(np.interp(t_eval, t_pred, np.arange(len(t_pred)))).astype(int), 0, len(t_pred) - 1)
        gt_aligned["detected"] = pred_sorted["detected"].to_numpy()[nearest_idx]

    return gt_aligned


def compute_smoothness_metrics(pred_df: pd.DataFrame) -> Tuple[float, float]:
    """
    Compute 3D trajectory smoothness metrics on the full-rate predicted trajectory:
      - RMS 3D Acceleration (m/s^2)
      - RMS 3D Jerk (m/s^3) - lower jerk indicates smoother state estimation
    """
    if len(pred_df) < 4:
        return 0.0, 0.0

    t = pred_df["timestamp"].to_numpy(dtype=np.float64)
    pos = pred_df[["x", "y", "z"]].to_numpy(dtype=np.float64)

    vel = np.gradient(pos, t, axis=0)
    acc = np.gradient(vel, t, axis=0)
    jerk = np.gradient(acc, t, axis=0)

    acc_mag = np.linalg.norm(acc, axis=1)
    jerk_mag = np.linalg.norm(jerk, axis=1)

    return float(np.sqrt(np.mean(acc_mag ** 2))), float(np.sqrt(np.mean(jerk_mag ** 2)))


def evaluate_predictions(
    pred_df: pd.DataFrame,
    gt_df: pd.DataFrame,
    alignment_method: str = "linear",
    distance_gate_m: float = 2.0,
) -> Tuple[Dict[str, float], pd.DataFrame]:
    """
    Compute all required AAU baseline evaluation metrics:
      (a) Detection Precision & Recall
      (b) 3D Mean Euclidean Tracking Error (m) & RMSE (m)
      (c) Trajectory Smoothness (RMS Acceleration & RMS Jerk)
      (d) Per-frame inference latency (ms) & FPS
    """
    aligned = align_trajectories(pred_df, gt_df, method=alignment_method)

    gt_xyz = aligned[["x", "y", "z"]].to_numpy(dtype=np.float64)
    pred_xyz = aligned[["pred_x", "pred_y", "pred_z"]].to_numpy(dtype=np.float64)

    diff = pred_xyz - gt_xyz
    euclid_err = np.linalg.norm(diff, axis=1)
    aligned["error_3d_m"] = euclid_err

    # (a) Detection Precision & Recall across frames
    # A frame with `detected == True` is a True Positive if its 3D error is within `distance_gate_m`
    # Interpolate GT onto full-rate prediction timestamps to score every frame's detection
    t_pred = pred_df["timestamp"].to_numpy(dtype=np.float64)
    t_gt = gt_df["t"].to_numpy(dtype=np.float64)
    gt_on_pred = np.column_stack([
        np.interp(t_pred, t_gt, gt_df["x"].to_numpy(dtype=np.float64)),
        np.interp(t_pred, t_gt, gt_df["y"].to_numpy(dtype=np.float64)),
        np.interp(t_pred, t_gt, gt_df["z"].to_numpy(dtype=np.float64)),
    ])
    frame_errors = np.linalg.norm(
        pred_df[["x", "y", "z"]].to_numpy(dtype=np.float64) - gt_on_pred, axis=1
    )
    detected_mask = pred_df["detected"].to_numpy(dtype=bool)

    tp = int(np.sum(detected_mask & (frame_errors <= distance_gate_m)))
    fp = int(np.sum(detected_mask & (frame_errors > distance_gate_m)))
    fn = int(np.sum(~detected_mask))

    precision = float(tp / max(tp + fp, 1))
    recall = float(tp / max(tp + fn, 1))
    f1_score = float(2.0 * precision * recall / max(precision + recall, 1e-8))

    # (b) 3D Mean Euclidean Tracking Error & RMSE
    mean_error_m = float(np.mean(euclid_err))
    median_error_m = float(np.median(euclid_err))
    rmse_m = float(np.sqrt(np.mean(euclid_err ** 2)))
    mae_x = float(np.mean(np.abs(diff[:, 0])))
    mae_y = float(np.mean(np.abs(diff[:, 1])))
    mae_z = float(np.mean(np.abs(diff[:, 2])))

    # (c) Trajectory Smoothness
    rms_acc, rms_jerk = compute_smoothness_metrics(pred_df)

    # (d) Latency & Throughput
    latencies = pred_df["latency_ms"].to_numpy(dtype=np.float64)
    mean_latency_ms = float(np.mean(latencies))
    p95_latency_ms = float(np.percentile(latencies, 95))
    fps = float(1000.0 / max(mean_latency_ms, 1e-3))

    metrics = {
        "num_rgb_frames": int(len(pred_df)),
        "num_gt_samples": int(len(aligned)),
        "detection_precision": round(precision, 4),
        "detection_recall": round(recall, 4),
        "detection_f1": round(f1_score, 4),
        "mean_3d_euclidean_error_m": round(mean_error_m, 4),
        "median_3d_euclidean_error_m": round(median_error_m, 4),
        "rmse_3d_m": round(rmse_m, 4),
        "mae_x_m": round(mae_x, 4),
        "mae_y_m": round(mae_y, 4),
        "mae_z_m": round(mae_z, 4),
        "smoothness_rms_accel_mps2": round(rms_acc, 4),
        "smoothness_rms_jerk_mps3": round(rms_jerk, 4),
        "mean_inference_latency_ms": round(mean_latency_ms, 3),
        "p95_inference_latency_ms": round(p95_latency_ms, 3),
        "throughput_fps": round(fps, 2),
    }

    return metrics, aligned


def plot_trajectory_comparison(
    pred_df: pd.DataFrame,
    aligned_df: pd.DataFrame,
    metrics: Dict[str, float],
    output_path: Path,
) -> None:
    """
    Generate a supervisor-ready figure containing:
      - Left panel: 3D Trajectory plot comparing 5Hz Leica MS60 Ground Truth vs. 30Hz RGB Kalman Baseline
      - Top-Right panel: Per-axis X/Y/Z tracking alignment over time
      - Bottom-Right panel: 3D Euclidean tracking error over time with Mean & RMSE bands
    """
    fig = plt.figure(figsize=(15, 7.5), dpi=160)
    gs = fig.add_gridspec(2, 2, width_ratios=[1.25, 1.0], hspace=0.32, wspace=0.25)

    # 1. 3D Trajectory Subplot
    ax3d = fig.add_subplot(gs[:, 0], projection="3d")
    ax3d.plot(
        aligned_df["x"],
        aligned_df["y"],
        aligned_df["z"],
        color="#1b9e77",
        linewidth=2.4,
        label="Leica MS60 Ground Truth (5 Hz)",
    )
    ax3d.plot(
        pred_df["x"],
        pred_df["y"],
        pred_df["z"],
        color="#d95f02",
        linestyle="--",
        linewidth=1.8,
        alpha=0.9,
        label="RGB Baseline + 3D Kalman Filter (30 Hz)",
    )

    # Highlight start and end markers
    ax3d.scatter(
        [aligned_df["x"].iloc[0]],
        [aligned_df["y"].iloc[0]],
        [aligned_df["z"].iloc[0]],
        color="#1b9e77",
        s=65,
        marker="o",
        label="Start",
    )
    ax3d.scatter(
        [aligned_df["x"].iloc[-1]],
        [aligned_df["y"].iloc[-1]],
        [aligned_df["z"].iloc[-1]],
        color="#7570b3",
        s=75,
        marker="^",
        label="End",
    )

    ax3d.set_title(
        "AAU Multimodal Drone Tracking — 3D Trajectory Comparison\n"
        f"(Mean Error: {metrics['mean_3d_euclidean_error_m']:.3f} m | "
        f"RMSE: {metrics['rmse_3d_m']:.3f} m | "
        f"Precision: {metrics['detection_precision']*100:.1f}% | "
        f"Recall: {metrics['detection_recall']*100:.1f}%)",
        fontsize=11,
        fontweight="bold",
        pad=14,
    )
    ax3d.set_xlabel("X [m] (East)", fontsize=10)
    ax3d.set_ylabel("Y [m] (North)", fontsize=10)
    ax3d.set_zlabel("Z [m] (Altitude)", fontsize=10)
    ax3d.legend(loc="upper left", fontsize=8.5, framealpha=0.9)
    ax3d.grid(True, alpha=0.35)

    # 2. Per-Axis Coordinates over Time
    ax_xyz = fig.add_subplot(gs[0, 1])
    t = aligned_df["t"]
    ax_xyz.plot(t, aligned_df["x"], color="#1f77b4", lw=1.8, label="GT X")
    ax_xyz.plot(t, aligned_df["pred_x"], color="#1f77b4", ls="--", lw=1.3, label="Pred X")
    ax_xyz.plot(t, aligned_df["y"], color="#2ca02c", lw=1.8, label="GT Y")
    ax_xyz.plot(t, aligned_df["pred_y"], color="#2ca02c", ls="--", lw=1.3, label="Pred Y")
    ax_xyz.plot(t, aligned_df["z"], color="#d62728", lw=1.8, label="GT Z")
    ax_xyz.plot(t, aligned_df["pred_z"], color="#d62728", ls="--", lw=1.3, label="Pred Z")
    ax_xyz.set_title("Temporal Alignment: 3D Position Components (5 Hz Leica Sync)", fontsize=10.5, fontweight="bold")
    ax_xyz.set_xlabel("Time [s]", fontsize=9)
    ax_xyz.set_ylabel("Position [m]", fontsize=9)
    ax_xyz.legend(ncol=3, fontsize=7.5, loc="upper left")
    ax_xyz.grid(True, linestyle=":", alpha=0.6)

    # 3. 3D Euclidean Error over Time
    ax_err = fig.add_subplot(gs[1, 1])
    ax_err.plot(t, aligned_df["error_3d_m"], color="#e7298a", lw=1.7, label="3D Euclidean Error")
    ax_err.axhline(
        metrics["mean_3d_euclidean_error_m"],
        color="#333333",
        linestyle="--",
        lw=1.3,
        label=f"Mean: {metrics['mean_3d_euclidean_error_m']:.3f} m",
    )
    ax_err.axhline(
        metrics["rmse_3d_m"],
        color="#66a61e",
        linestyle=":",
        lw=1.4,
        label=f"RMSE: {metrics['rmse_3d_m']:.3f} m",
    )
    ax_err.fill_between(t, 0, aligned_df["error_3d_m"], color="#e7298a", alpha=0.14)
    ax_err.set_title(
        f"3D Tracking Error & Smoothness (RMS Jerk: {metrics['smoothness_rms_jerk_mps3']:.2f} m/s³, "
        f"FPS: {metrics['throughput_fps']:.1f})",
        fontsize=10.5,
        fontweight="bold",
    )
    ax_err.set_xlabel("Time [s]", fontsize=9)
    ax_err.set_ylabel("Euclidean Error [m]", fontsize=9)
    ax_err.set_ylim(bottom=0.0)
    ax_err.legend(loc="upper right", fontsize=8.5)
    ax_err.grid(True, linestyle=":", alpha=0.6)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate the Single-Modality RGB Baseline on an MMAUD sequence or synthetic demo."
    )
    parser.add_argument(
        "--sequence-dir",
        type=str,
        default="data/mmaud_seq01",
        help="Path to local MMAUD sequence folder containing stereo frames and Leica 5Hz GT CSV.",
    )
    parser.add_argument(
        "--yolo-weights",
        type=str,
        default="yolov8n.pt",
        help="Ultralytics YOLOv8 weights path (e.g. yolov8n.pt or yolov8s.pt).",
    )
    parser.add_argument(
        "--depth-mode",
        type=str,
        choices=["auto", "stereo", "monocular"],
        default="auto",
        help="3D lifting mode: 'stereo' triangulation, 'monocular' bbox scale, or 'auto'.",
    )
    parser.add_argument(
        "--align-method",
        type=str,
        choices=["linear", "nearest"],
        default="linear",
        help="Temporal alignment method between RGB predictions and 5Hz Leica GT.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="results",
        help="Directory to save state vector CSV, metrics JSON, and 3D trajectory plot.",
    )
    parser.add_argument(
        "--synthetic-demo",
        action="store_true",
        help="Generate a realistic synthetic 3D trajectory & stereo fisheye projection test if sequence-dir is empty.",
    )
    args = parser.parse_args()

    seq_path = Path(args.sequence_dir)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    loader = MMAUDSequenceLoader(seq_path)
    using_synthetic = False

    if not loader.is_valid_sequence():
        if args.synthetic_demo:
            print(
                f"[INFO] Local MMAUD sequence at '{seq_path}' not found or empty. "
                "Running --synthetic-demo with 30Hz stereo fisheye projection & 5Hz Leica MS60 GT..."
            )
            loader = MMAUDSequenceLoader.generate_synthetic_sequence()
            using_synthetic = True
        else:
            raise FileNotFoundError(
                f"No valid MMAUD sequence found in '{seq_path}'. "
                "Pass --synthetic-demo to run the synthetic verification harness."
            )

    pipeline = RGBBaselinePipeline(
        calibration=loader.calibration,
        yolo_weights=args.yolo_weights,
        depth_mode=args.depth_mode,
    )

    states = pipeline.process_sequence(loader, use_synthetic_detections=using_synthetic)
    pred_df = pipeline.states_to_dataframe(states)

    # Save required Estimated State Vectors: [ID, Class, x, y, z, vx, vy, vz, heading, confidence]
    state_cols = ["timestamp", "ID", "Class", "x", "y", "z", "vx", "vy", "vz", "heading", "confidence"]
    states_csv_path = out_dir / "estimated_state_vectors.csv"
    pred_df[state_cols].to_csv(states_csv_path, index=False)

    metrics, aligned_df = evaluate_predictions(
        pred_df=pred_df,
        gt_df=loader.gt_df,
        alignment_method=args.align_method,
    )

    metrics_path = out_dir / "evaluation_metrics.json"
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    plot_path = out_dir / "rgb_baseline_vs_leica_gt_3d.png"
    plot_trajectory_comparison(pred_df, aligned_df, metrics, plot_path)

    print("\n" + "=" * 72)
    print(" AAU MULTIMODAL DRONE TRACKING - RGB BASELINE EVALUATION SUMMARY")
    print("=" * 72)
    print(f"  Mode                     : {'Synthetic Stereo Fisheye Demo' if using_synthetic else str(seq_path)}")
    print(f"  Sample State Vector [t=1s]: {states[min(30, len(states)-1)].to_vector()}")
    print("-" * 72)
    print(f"  (a) Detection Precision  : {metrics['detection_precision']*100:6.2f} %")
    print(f"      Detection Recall     : {metrics['detection_recall']*100:6.2f} %")
    print(f"      Detection F1-Score   : {metrics['detection_f1']*100:6.2f} %")
    print(f"  (b) 3D Mean Track Error  : {metrics['mean_3d_euclidean_error_m']:6.3f} m")
    print(f"      3D Tracking RMSE     : {metrics['rmse_3d_m']:6.3f} m")
    print(f"      Per-Axis MAE (X/Y/Z) : {metrics['mae_x_m']:.3f} / {metrics['mae_y_m']:.3f} / {metrics['mae_z_m']:.3f} m")
    print(f"  (c) Trajectory Smoothness: {metrics['smoothness_rms_accel_mps2']:6.3f} m/s^2 (RMS Accel) | "
          f"{metrics['smoothness_rms_jerk_mps3']:6.3f} m/s^3 (RMS Jerk)")
    print(f"  (d) Mean Frame Latency   : {metrics['mean_inference_latency_ms']:6.2f} ms ({metrics['throughput_fps']:.1f} FPS)")
    print("-" * 72)
    print(f"  Saved State Vectors CSV  : {states_csv_path.resolve()}")
    print(f"  Saved Metrics JSON       : {metrics_path.resolve()}")
    print(f"  Saved 3D Trajectory Plot : {plot_path.resolve()}")
    print("=" * 72 + "\n")


if __name__ == "__main__":
    main()

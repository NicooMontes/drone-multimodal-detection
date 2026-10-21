"""
MMAUD Dataset Loader & Camera Calibration Parser.

Supports loading extracted MMAUD sequences containing:
- Upward-facing stereo fisheye/pinhole RGB frames (left & right cameras)
- Frame timestamps (extracted from filenames or timestamps.csv)
- Camera intrinsic (K, D) and stereo extrinsic (R, T, baseline) calibration parameters
- 5Hz Leica MS60 3D Ground Truth CSV [t, x, y, z]
"""

from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Tuple
import json
import yaml
import numpy as np
import pandas as pd

try:
    import cv2
except ImportError:
    cv2 = None


@dataclasses.dataclass
class CameraCalibration:
    """Camera intrinsic and stereo extrinsic calibration parameters."""
    fx: float = 450.0
    fy: float = 450.0
    cx: float = 640.0
    cy: float = 360.0
    width: int = 1280
    height: int = 720
    model: str = "fisheye"  # 'fisheye' (equidistant) or 'pinhole'
    dist_coeffs: np.ndarray = dataclasses.field(
        default_factory=lambda: np.zeros(4, dtype=np.float64)
    )
    baseline: float = 0.20  # Stereo baseline in meters (default 20 cm for MMAUD rig)
    R_stereo: np.ndarray = dataclasses.field(
        default_factory=lambda: np.eye(3, dtype=np.float64)
    )
    T_stereo: np.ndarray = dataclasses.field(
        default_factory=lambda: np.array([-0.20, 0.0, 0.0], dtype=np.float64)
    )
    # Extrinsic transform from camera frame to Leica world frame (4x4 homogeneous)
    # Default maps camera optical axis (+Z upward in upward-facing rig) to world +Z
    T_world_cam: np.ndarray = dataclasses.field(
        default_factory=lambda: np.eye(4, dtype=np.float64)
    )
    assumed_drone_width_m: float = 0.50  # Physical drone span (m) for monocular scale fallback

    @property
    def K(self) -> np.ndarray:
        """3x3 Intrinsic camera matrix."""
        return np.array([
            [self.fx, 0.0, self.cx],
            [0.0, self.fy, self.cy],
            [0.0, 0.0, 1.0],
        ], dtype=np.float64)

    def undistort_point(self, u: float, v: float) -> Tuple[float, float]:
        """Convert raw image pixel (u, v) to normalized camera ray coordinates (x_n, y_n)."""
        if cv2 is not None and np.any(self.dist_coeffs != 0):
            pts = np.array([[[u, v]]], dtype=np.float64)
            if self.model == "fisheye" and len(self.dist_coeffs) == 4:
                undist = cv2.fisheye.undistortPoints(pts, self.K, self.dist_coeffs)
            else:
                undist = cv2.undistortPoints(pts, self.K, self.dist_coeffs)
            return float(undist[0, 0, 0]), float(undist[0, 0, 1])

        # Analytical pinhole / equidistant fallback when OpenCV is unavailable or dist=0
        x_d = (u - self.cx) / self.fx
        y_d = (v - self.cy) / self.fy
        if self.model == "fisheye" and np.any(self.dist_coeffs != 0):
            theta_d = float(np.hypot(x_d, y_d))
            if theta_d > 1e-8:
                k1, k2, k3, k4 = [float(c) for c in self.dist_coeffs[:4]]
                theta = theta_d
                # 5-step Newton-Raphson iteration for exact equidistant fisheye inversion
                for _ in range(5):
                    t2 = theta * theta
                    f_val = theta * (1.0 + k1 * t2 + k2 * t2**2 + k3 * t2**3 + k4 * t2**4) - theta_d
                    df_val = 1.0 + 3.0 * k1 * t2 + 5.0 * k2 * t2**2 + 7.0 * k3 * t2**3 + 9.0 * k4 * t2**4
                    theta = theta - f_val / max(df_val, 1e-6)
                scale = np.tan(theta) / theta_d
                return float(x_d * scale), float(y_d * scale)
        return float(x_d), float(y_d)

    def project_3d_to_2d(self, xyz_world: np.ndarray, right_cam: bool = False) -> Tuple[float, float, float]:
        """
        Project a 3D point in world coordinates [x, y, z] into 2D pixel coordinates (u, v, depth).
        Used for synthetic demo validation and reprojection checks.
        """
        T_cam_world = np.linalg.inv(self.T_world_cam)
        pt_h = np.array([xyz_world[0], xyz_world[1], xyz_world[2], 1.0], dtype=np.float64)
        pt_cam = (T_cam_world @ pt_h)[:3]
        if right_cam:
            pt_cam = self.R_stereo @ pt_cam + self.T_stereo

        z = max(float(pt_cam[2]), 1e-3)
        x_n = pt_cam[0] / z
        y_n = pt_cam[1] / z

        if self.model == "fisheye" and np.any(self.dist_coeffs != 0):
            r = np.hypot(x_n, y_n)
            theta = np.arctan(r)
            k1, k2, k3, k4 = self.dist_coeffs[:4]
            theta_d = theta * (1.0 + k1 * theta**2 + k2 * theta**4 + k3 * theta**6 + k4 * theta**8)
            scale = (theta_d / r) if r > 1e-8 else 1.0
            u = self.fx * x_n * scale + self.cx
            v = self.fy * y_n * scale + self.cy
        else:
            u = self.fx * x_n + self.cx
            v = self.fy * y_n + self.cy

        return float(u), float(v), float(z)


@dataclasses.dataclass
class FrameRecord:
    """Single synchronized RGB stereo frame entry."""
    frame_idx: int
    timestamp: float
    left_img_path: Optional[Path] = None
    right_img_path: Optional[Path] = None
    left_img: Optional[np.ndarray] = None
    right_img: Optional[np.ndarray] = None
    # Optional synthetic or pre-extracted 2D bounding boxes [u_center, v_center, w, h, conf]
    synthetic_left_bbox: Optional[Tuple[float, float, float, float, float]] = None
    synthetic_right_bbox: Optional[Tuple[float, float, float, float, float]] = None


class MMAUDSequenceLoader:
    """
    Parser for an MMAUD sequence directory.

    Expected sequence directory layout (flexible discovery):
      sequence_root/
        calib/ or calibration.yaml (intrinsic/extrinsic stereo fisheye calibration)
        stereo_left/ or cam0/ or rgb_left/ (*.png, *.jpg)
        stereo_right/ or cam1/ or rgb_right/ (*.png, *.jpg)
        timestamps.csv (optional, if filenames are not timestamps)
        leica_gt.csv or gt/ground_truth.csv (5Hz Leica MS60 [t, x, y, z])
    """

    LEFT_DIR_CANDIDATES = ("stereo_left", "cam0", "rgb_left", "left", "images_left", "rgb")
    RIGHT_DIR_CANDIDATES = ("stereo_right", "cam1", "rgb_right", "right", "images_right")
    GT_FILE_CANDIDATES = (
        "leica_gt.csv",
        "ground_truth.csv",
        "gt.csv",
        "leica_ms60.csv",
        "gt/leica_gt.csv",
        "gt/ground_truth.csv",
    )
    CALIB_FILE_CANDIDATES = (
        "calibration.yaml",
        "calib.yaml",
        "calibration.json",
        "calib/calibration.yaml",
        "calib/camchain.yaml",
    )

    def __init__(self, sequence_dir: Optional[str | Path] = None) -> None:
        self.sequence_dir = Path(sequence_dir) if sequence_dir else None
        self.calibration = CameraCalibration()
        self.gt_df: pd.DataFrame = pd.DataFrame(columns=["t", "x", "y", "z"])
        self.frames: List[FrameRecord] = []

        if self.sequence_dir and self.sequence_dir.exists():
            self._load_calibration()
            self._load_ground_truth()
            self._discover_frames()

    def is_valid_sequence(self) -> bool:
        """Return True if sequence directory contains either frames or ground truth."""
        return len(self.frames) > 0 and not self.gt_df.empty

    def _load_calibration(self) -> None:
        """Parse camera intrinsic/extrinsic calibration from YAML or JSON if present."""
        if not self.sequence_dir:
            return

        calib_path: Optional[Path] = None
        for rel in self.CALIB_FILE_CANDIDATES:
            candidate = self.sequence_dir / rel
            if candidate.is_file():
                calib_path = candidate
                break

        if calib_path is None:
            return

        with open(calib_path, "r", encoding="utf-8") as f:
            if calib_path.suffix.lower() == ".json":
                data = json.load(f)
            else:
                data = yaml.safe_load(f) or {}

        # Support Kalibr camchain format or flat calibration dict
        cam0 = data.get("cam0", data)
        intrinsics = cam0.get("intrinsics", None)
        if intrinsics and len(intrinsics) >= 4:
            fx, fy, cx, cy = [float(v) for v in intrinsics[:4]]
        else:
            fx = float(cam0.get("fx", self.calibration.fx))
            fy = float(cam0.get("fy", self.calibration.fy))
            cx = float(cam0.get("cx", self.calibration.cx))
            cy = float(cam0.get("cy", self.calibration.cy))

        resolution = cam0.get("resolution", [self.calibration.width, self.calibration.height])
        dist = np.array(
            cam0.get("distortion_coeffs", cam0.get("dist_coeffs", [0.0, 0.0, 0.0, 0.0])),
            dtype=np.float64,
        )
        baseline = float(data.get("baseline", self.calibration.baseline))

        # Check cam1 extrinsics in Kalibr format
        cam1 = data.get("cam1", {})
        T_cn_cnm1 = cam1.get("T_cn_cnm1", None)
        if T_cn_cnm1 is not None:
            T_mat = np.array(T_cn_cnm1, dtype=np.float64)
            R_stereo = T_mat[:3, :3]
            T_stereo = T_mat[:3, 3]
            baseline = float(np.linalg.norm(T_stereo))
        else:
            R_stereo = np.eye(3, dtype=np.float64)
            T_stereo = np.array([-baseline, 0.0, 0.0], dtype=np.float64)

        T_world_cam = np.array(
            data.get("T_world_cam", np.eye(4).tolist()), dtype=np.float64
        )

        self.calibration = CameraCalibration(
            fx=fx,
            fy=fy,
            cx=cx,
            cy=cy,
            width=int(resolution[0]),
            height=int(resolution[1]),
            model=str(cam0.get("camera_model", "fisheye")),
            dist_coeffs=dist,
            baseline=baseline,
            R_stereo=R_stereo,
            T_stereo=T_stereo,
            T_world_cam=T_world_cam,
            assumed_drone_width_m=float(data.get("assumed_drone_width_m", 0.50)),
        )

    def _load_ground_truth(self) -> None:
        """Load the 5Hz Leica MS60 3D ground truth CSV [t, x, y, z]."""
        if not self.sequence_dir:
            return

        gt_path: Optional[Path] = None
        for rel in self.GT_FILE_CANDIDATES:
            candidate = self.sequence_dir / rel
            if candidate.is_file():
                gt_path = candidate
                break

        if gt_path is None:
            # Also search for any *gt*.csv or *leica*.csv in root
            matches = list(self.sequence_dir.glob("*gt*.csv")) + list(
                self.sequence_dir.glob("*leica*.csv")
            )
            if matches:
                gt_path = matches[0]

        if gt_path is None:
            return

        df = pd.read_csv(gt_path)
        col_map: Dict[str, str] = {}
        for col in df.columns:
            c_low = col.strip().lower()
            if c_low in ("t", "time", "timestamp", "sec", "header.stamp"):
                col_map[col] = "t"
            elif c_low in ("x", "px", "pos_x", "x_m", "leica_x"):
                col_map[col] = "x"
            elif c_low in ("y", "py", "pos_y", "y_m", "leica_y"):
                col_map[col] = "y"
            elif c_low in ("z", "pz", "pos_z", "z_m", "leica_z"):
                col_map[col] = "z"

        df = df.rename(columns=col_map)
        if not {"t", "x", "y", "z"}.issubset(df.columns):
            # Fallback to positional columns [0, 1, 2, 3]
            df = df.iloc[:, :4].copy()
            df.columns = ["t", "x", "y", "z"]

        df = df[["t", "x", "y", "z"]].astype(float).sort_values("t").reset_index(drop=True)
        # Convert nanosecond timestamps to seconds if needed
        if len(df) > 1 and df["t"].iloc[0] > 1e14:
            df["t"] = df["t"] * 1e-9
        elif len(df) > 1 and df["t"].iloc[0] > 1e11:
            df["t"] = df["t"] * 1e-3

        self.gt_df = df

    def _discover_frames(self) -> None:
        """Discover left and right stereo image frames and associated timestamps."""
        if not self.sequence_dir:
            return

        left_dir: Optional[Path] = None
        for d in self.LEFT_DIR_CANDIDATES:
            cand = self.sequence_dir / d
            if cand.is_dir():
                left_dir = cand
                break

        right_dir: Optional[Path] = None
        for d in self.RIGHT_DIR_CANDIDATES:
            cand = self.sequence_dir / d
            if cand.is_dir():
                right_dir = cand
                break

        if left_dir is None:
            return

        img_exts = {".png", ".jpg", ".jpeg", ".bmp"}
        left_files = sorted([p for p in left_dir.iterdir() if p.suffix.lower() in img_exts])
        right_files = (
            sorted([p for p in right_dir.iterdir() if p.suffix.lower() in img_exts])
            if right_dir
            else []
        )

        # Optional timestamps.csv
        ts_path = self.sequence_dir / "timestamps.csv"
        explicit_ts: Optional[List[float]] = None
        if ts_path.is_file():
            ts_df = pd.read_csv(ts_path)
            explicit_ts = ts_df.iloc[:, 0].astype(float).tolist()

        base_t0 = float(self.gt_df["t"].iloc[0]) if not self.gt_df.empty else 0.0

        self.frames = []
        for idx, l_path in enumerate(left_files):
            r_path = right_files[idx] if idx < len(right_files) else None
            if explicit_ts and idx < len(explicit_ts):
                ts = explicit_ts[idx]
            else:
                try:
                    raw_val = float(l_path.stem)
                    if raw_val > 1e14:
                        ts = raw_val * 1e-9
                    elif raw_val > 1e11:
                        ts = raw_val * 1e-3
                    else:
                        ts = raw_val
                except ValueError:
                    # Default 30 Hz camera stream aligned to start of GT
                    ts = base_t0 + idx / 30.0

            self.frames.append(
                FrameRecord(
                    frame_idx=idx,
                    timestamp=ts,
                    left_img_path=l_path,
                    right_img_path=r_path,
                )
            )

    def iter_frames(self, load_images: bool = True) -> Iterator[FrameRecord]:
        """Yield FrameRecords sequentially, optionally reading images via OpenCV."""
        for rec in self.frames:
            if load_images and rec.left_img is None and rec.left_img_path is not None and cv2 is not None:
                rec.left_img = cv2.imread(str(rec.left_img_path))
                if rec.right_img_path is not None and rec.right_img_path.exists():
                    rec.right_img = cv2.imread(str(rec.right_img_path))
            yield rec

    @classmethod
    def generate_synthetic_sequence(
        cls,
        duration_sec: float = 20.0,
        rgb_fps: float = 30.0,
        gt_hz: float = 5.0,
        dropout_rate: float = 0.06,
        pixel_noise_std: float = 1.2,
        seed: int = 42,
    ) -> "MMAUDSequenceLoader":
        """
        Generate a realistic synthetic 3D drone flight trajectory, 5Hz Leica MS60 ground truth,
        and 30Hz stereo fisheye camera projections with pixel noise and occasional detection dropouts.
        """
        rng = np.random.default_rng(seed)
        loader = cls(sequence_dir=None)
        loader.calibration = CameraCalibration(
            fx=460.0,
            fy=460.0,
            cx=640.0,
            cy=360.0,
            width=1280,
            height=720,
            model="fisheye",
            dist_coeffs=np.array([-0.04, 0.008, -0.001, 0.0], dtype=np.float64),
            baseline=0.24,
            T_stereo=np.array([-0.24, 0.0, 0.0], dtype=np.float64),
            assumed_drone_width_m=0.55,
        )

        def true_trajectory(t: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
            """Smooth 3D figure-eight ascending/descending drone trajectory above upward rig."""
            omega = 2.0 * np.pi / duration_sec
            x = 4.5 * np.sin(omega * t)
            y = 3.0 * np.sin(2.0 * omega * t)
            z = 12.0 + 3.5 * np.sin(0.5 * omega * t) + 0.15 * t
            return x, y, z

        # 1. Generate 5Hz Leica MS60 Ground Truth
        n_gt = int(duration_sec * gt_hz) + 1
        t_gt = np.linspace(0.0, duration_sec, n_gt)
        x_gt, y_gt, z_gt = true_trajectory(t_gt)
        # Leica MS60 has millimeter-level accuracy (~1-2 mm std)
        loader.gt_df = pd.DataFrame({
            "t": t_gt,
            "x": x_gt + rng.normal(0.0, 0.0015, size=n_gt),
            "y": y_gt + rng.normal(0.0, 0.0015, size=n_gt),
            "z": z_gt + rng.normal(0.0, 0.0015, size=n_gt),
        })

        # 2. Generate 30Hz Stereo Fisheye Frame Projections
        n_frames = int(duration_sec * rgb_fps) + 1
        t_rgb = np.linspace(0.0, duration_sec, n_frames)
        x_rgb, y_rgb, z_rgb = true_trajectory(t_rgb)

        calib = loader.calibration
        for idx in range(n_frames):
            t_val = float(t_rgb[idx])
            pt_world = np.array([x_rgb[idx], y_rgb[idx], z_rgb[idx]], dtype=np.float64)

            u_l, v_l, depth_l = calib.project_3d_to_2d(pt_world, right_cam=False)
            u_r, v_r, depth_r = calib.project_3d_to_2d(pt_world, right_cam=True)

            # Apparent bounding box size scales inversely with depth
            w_px = calib.fx * calib.assumed_drone_width_m / max(depth_l, 1.0)
            h_px = 0.65 * w_px

            # Simulate occasional missed detection (occlusion / motion blur)
            is_dropped = rng.random() < dropout_rate
            if is_dropped:
                left_bbox = None
                right_bbox = None
            else:
                conf = float(np.clip(0.88 - 0.012 * depth_l + rng.normal(0.0, 0.04), 0.35, 0.98))
                left_bbox = (
                    float(u_l + rng.normal(0.0, pixel_noise_std)),
                    float(v_l + rng.normal(0.0, pixel_noise_std)),
                    float(max(6.0, w_px + rng.normal(0.0, 0.8))),
                    float(max(4.0, h_px + rng.normal(0.0, 0.8))),
                    conf,
                )
                right_bbox = (
                    float(u_r + rng.normal(0.0, pixel_noise_std)),
                    float(v_r + rng.normal(0.0, pixel_noise_std)),
                    float(max(6.0, w_px + rng.normal(0.0, 0.8))),
                    float(max(4.0, h_px + rng.normal(0.0, 0.8))),
                    conf,
                )

            loader.frames.append(
                FrameRecord(
                    frame_idx=idx,
                    timestamp=t_val,
                    synthetic_left_bbox=left_bbox,
                    synthetic_right_bbox=right_bbox,
                )
            )

        return loader

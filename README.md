# AAU Master's Project — Single-Modality RGB Baseline (MMAUD)

Clean, modular Python baseline for **Multimodal Drone Detection and Tracking** on the [NTU-ARIS MMAUD dataset](https://github.com/ntu-aris/MMAUD).

## Repository Structure

```text
mmaud_rgb_baseline/
├── requirements.txt
├── README.md
├── src/
│   ├── __init__.py
│   ├── dataset_loader.py   # MMAUD stereo fisheye RGB + calibration + 5Hz Leica MS60 GT loader
│   ├── rgb_baseline.py     # YOLOv8 detector + Stereo/Pinhole 3D lifter + 3D CV Kalman Filter
│   └── evaluate.py         # 5Hz temporal alignment, metrics, and 3D matplotlib trajectory plot
└── results/
    ├── estimated_state_vectors.csv
    ├── evaluation_metrics.json
    └── rgb_baseline_vs_leica_gt_3d.png
```

## Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Run Immediate Verification with `--synthetic-demo`
If your local MMAUD sequence folder is not populated yet, run the synthetic stereo fisheye projection & 5Hz Leica ground truth benchmark:
```bash
python -m src.evaluate --synthetic-demo
```

### 3. Run on a Local MMAUD Sequence
```bash
python -m src.evaluate --sequence-dir path/to/mmaud_seq --yolo-weights yolov8n.pt --depth-mode auto
```

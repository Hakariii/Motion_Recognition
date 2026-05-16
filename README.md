# Action Recognition: RGB, RGBD, and Skeleton Fusion

This project compares lightweight custom action recognition models across several input modalities:

1. RGB frames
2. Depth frames
3. RGBD early fusion
4. RGBD two-branch fusion
5. Skeleton-based variants
6. RGB/RGBD plus external pose fusion

The main goal is to measure the tradeoff between recognition quality and model cost when adding depth and skeleton signals. The project reports accuracy, macro F1, confusion matrices, parameter counts, FLOPs, inference latency, and GPU memory usage.

## Dataset

The primary dataset is the Northwestern-UCLA Multiview Action 3D Dataset. It contains synchronized RGB, depth, and skeleton data captured from three Kinect views.

The raw dataset, generated manifests, checkpoints, model weights, and experiment outputs are not committed to the repository. They are produced locally by the scripts below.

More details are available in `docs/dataset.md`.

## Project Layout

```text
configs/                 Training and evaluation configs
docs/                    Dataset and data refresh notes
scripts/                 CLI entry points for data, training, evaluation, and reports
src/action_recognition/  Package source code
tests/                   Unit tests with synthetic data
```

## Setup

Create a virtual environment and install the project dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip setuptools wheel
.\.venv\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip install -e .
```

For CPU-only environments, install PyTorch from the official CPU wheel index instead of the CUDA index.

## Data Preparation

Download, assemble, and extract the Northwestern-UCLA dataset:

```powershell
.\.venv\Scripts\python.exe .\scripts\download_nwucla.py --download --assemble --extract
```

Build the full manifest and a quick subset manifest:

```powershell
.\.venv\Scripts\python.exe .\scripts\build_manifest.py --dataset-root data\raw\nwucla\multiview_action --output data\manifests\nwucla_manifest.csv --protocol 123 --val-ratio 0.2 --subset-output data\manifests\nwucla_quick_subset_manifest.csv --subset-per-class 4
```

## Experiments

Run the configured model variants on the subset:

```powershell
.\.venv\Scripts\python.exe .\scripts\run_experiments.py --config configs\nwucla_trainheavy_fast.yaml --manifest data\manifests\nwucla_manifest.csv --device cuda --epochs 16 --batch-size 8
```

Run a single training job:

```powershell
.\.venv\Scripts\python.exe .\scripts\train.py `
  --config configs\nwucla_quick.yaml `
  --manifest data\manifests\nwucla_quick_subset_manifest.csv `
  --variant rgbd_early_fusion `
  --device cuda
```

Evaluate a saved checkpoint:

```powershell
.\.venv\Scripts\python.exe .\scripts\evaluate.py --config configs\nwucla_quick.yaml --manifest data\manifests\nwucla_quick_subset_manifest.csv --checkpoint artifacts\checkpoints\rgbd_early_fusion_best.pt --device cuda --split test
```

## Reports

Generate plots and a markdown report from experiment outputs:

```powershell
New-Item -ItemType Directory -Force .tmp\matplotlib | Out-Null
$env:MPLCONFIGDIR=(Resolve-Path .tmp\matplotlib).Path
.\.venv\Scripts\python.exe .\scripts\plot_reports.py --benchmark-csv artifacts\reports\benchmark_variants_cuda.csv --reports-dir artifacts\reports --plots-dir artifacts\plots --split test
.\.venv\Scripts\python.exe .\scripts\generate_final_report.py --benchmark-csv artifacts\reports\benchmark_variants_cuda.csv --reports-dir artifacts\reports --output artifacts\reports\final_report_nwucla_quick.md --split test
```

## Tests

The tests use synthetic data and do not require the real dataset:

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

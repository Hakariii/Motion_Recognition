# Data Update Procedure

## Add or refresh raw data

1. Download or refresh the Northwestern-UCLA split files into `data/raw/downloads/nwucla/`:
   `.\.venv\Scripts\python.exe .\scripts\download_nwucla.py --download --assemble --extract`
2. The script writes `download_metadata.json` with URLs, file sizes, and SHA256 checksums.

## Rebuild manifests

1. Rebuild the full manifest and quick subset:
```powershell
.\.venv\Scripts\python.exe .\scripts\update_data_index.py `
  --dataset-root data\raw\nwucla\multiview_action `
  --manifest data\manifests\nwucla_manifest.csv `
  --protocol 123 `
  --val-ratio 0.2 `
  --subset-manifest data\manifests\nwucla_quick_subset_manifest.csv `
  --subset-per-class 4
```
2. The command rewrites both CSV files and their companion `*.meta.json` files.

## Validate RGB and depth pairing

1. The manifest builder marks a sample as valid only if both `rgb_path` and `depth_path` are present.
2. For the NW-UCLA layout, both paths point to the same sample directory and the dataset loader filters files by `_rgb` and `_depth`.
3. After rebuilding, inspect `num_valid_samples` in the generated meta JSON.

## Refresh subsets

1. Change `--subset-per-class` to regenerate a smaller or larger subset.
2. Keep the same subset size across RGB, depth, and RGBD runs for a fair comparison.

## Re-run experiments after updates

1. Quick real-data comparison:
```powershell
.\.venv\Scripts\python.exe .\scripts\run_experiments.py `
  --config configs\nwucla_quick.yaml `
  --manifest data\manifests\nwucla_quick_subset_manifest.csv `
  --device cuda `
  --epochs 1 `
  --batch-size 2
```
2. Rebuild plots and report:
```powershell
$env:MPLCONFIGDIR=(Resolve-Path .tmp\matplotlib).Path
.\.venv\Scripts\python.exe .\scripts\plot_reports.py `
  --benchmark-csv artifacts\reports\benchmark_variants_cuda.csv `
  --reports-dir artifacts\reports `
  --plots-dir artifacts\plots `
  --split test
.\.venv\Scripts\python.exe .\scripts\generate_final_report.py `
  --benchmark-csv artifacts\reports\benchmark_variants_cuda.csv `
  --reports-dir artifacts\reports `
  --output artifacts\reports\final_report_nwucla_quick.md `
  --split test
```

## Artifact handling

1. Keep raw downloads and `download_metadata.json` locally, but do not commit them.
2. Rebuild manifests whenever raw data changes.
3. Generated manifests, checkpoints, metric files, plots, and extracted pose arrays are local artifacts.
4. Old checkpoints and metric files can become stale after manifest changes.
5. If the dataset or split changes materially, retrain before trusting older reports.

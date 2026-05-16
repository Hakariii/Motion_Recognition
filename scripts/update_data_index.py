from __future__ import annotations

import argparse
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from action_recognition.data import (
    build_manifest_frame,
    build_manifest_metadata,
    build_subset_frame,
    write_manifest,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Rebuild manifest and subset indices after data updates.")
    parser.add_argument("--dataset-root", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--protocol", default="123")
    parser.add_argument("--val-ratio", type=float, default=0.2)
    parser.add_argument("--subset-manifest", default=None)
    parser.add_argument("--subset-per-class", type=int, default=0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    frame = build_manifest_frame(
        dataset_root=args.dataset_root,
        protocol=args.protocol,
        val_ratio=args.val_ratio,
    )
    metadata = build_manifest_metadata(
        dataset_root=args.dataset_root,
        manifest_path=args.manifest,
        protocol=args.protocol,
        frame=frame,
    )
    write_manifest(frame, args.manifest, metadata)
    print(f"manifest={args.manifest}")
    print(f"samples={len(frame)}")
    print(f"valid={int(frame['valid'].sum())}")

    if args.subset_manifest:
        subset = build_subset_frame(frame, samples_per_class=args.subset_per_class)
        subset_metadata = build_manifest_metadata(
            dataset_root=args.dataset_root,
            manifest_path=args.subset_manifest,
            protocol=args.protocol,
            frame=subset,
        )
        write_manifest(subset, args.subset_manifest, subset_metadata)
        print(f"subset_manifest={args.subset_manifest}")
        print(f"subset_samples={len(subset)}")


if __name__ == "__main__":
    main()

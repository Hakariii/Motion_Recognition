from __future__ import annotations

import argparse
import hashlib
import json
import re
import tarfile
from pathlib import Path
from urllib.parse import urljoin, urlparse
from urllib.request import urlopen, urlretrieve

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATASET_PAGE = "https://wangjiangb.github.io/my_data.html"
DEFAULT_PARTS = [f"https://users.eecs.northwestern.edu/~jwa368/data/multiview_action.tgz.part-a{suffix}" for suffix in "abcdefghijklmnop"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download, assemble, and extract Northwestern-UCLA Multiview Action 3D.")
    parser.add_argument("--dataset-page", default=DATASET_PAGE)
    parser.add_argument("--output-dir", default="data/raw/downloads/nwucla")
    parser.add_argument("--archive-output", default="data/raw/downloads/nwucla/multiview_action.tgz")
    parser.add_argument("--extract-dir", default="data/raw/nwucla")
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--assemble", action="store_true")
    parser.add_argument("--extract", action="store_true")
    parser.add_argument("--limit", type=int, default=None)
    return parser.parse_args()


def fetch_html(url: str) -> str:
    with urlopen(url) as response:
        return response.read().decode("utf-8", errors="ignore")


def extract_candidate_links(dataset_page: str, html: str) -> list[str]:
    hrefs = re.findall(r'href=["\\\']([^"\\\']+)["\\\']', html, flags=re.IGNORECASE)
    resolved = [urljoin(dataset_page, href) for href in hrefs]

    candidates: list[str] = []
    for url in resolved:
        lowered = url.lower()
        if "users.eecs.northwestern.edu" not in lowered:
            continue
        if "multiview_action.tgz.part-" in lowered:
            candidates.append(url)

    return sorted(set(candidates))


def compute_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def download_links(urls: list[str], output_dir: Path) -> list[Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    output_paths: list[Path] = []
    for url in urls:
        filename = Path(urlparse(url).path).name or "download.bin"
        destination = output_dir / filename
        if destination.exists() and destination.stat().st_size > 0:
            print(f"[skip] {destination}")
        else:
            print(f"[download] {url} -> {destination}")
            urlretrieve(url, destination)
        output_paths.append(destination)
    return output_paths


def assemble_archive(parts_dir: Path, archive_path: Path) -> list[Path]:
    parts = sorted(parts_dir.glob("multiview_action.tgz.part-*"))
    if not parts:
        raise RuntimeError(f"No split files found under {parts_dir}")
    archive_path.parent.mkdir(parents=True, exist_ok=True)
    with archive_path.open("wb") as output_handle:
        for part in parts:
            with part.open("rb") as input_handle:
                while True:
                    chunk = input_handle.read(1024 * 1024)
                    if not chunk:
                        break
                    output_handle.write(chunk)
    return parts


def ensure_inside_directory(root_dir: Path, target: Path) -> None:
    try:
        target.relative_to(root_dir)
    except ValueError as exc:
        raise RuntimeError(f"Archive member points outside extract dir: {target}") from exc


def extract_archive(archive_path: Path, extract_dir: Path) -> None:
    extract_dir.mkdir(parents=True, exist_ok=True)
    extract_root = extract_dir.resolve()
    with tarfile.open(archive_path, "r:gz") as archive:
        for member in archive.getmembers():
            if member.issym() or member.islnk():
                raise RuntimeError(f"Refusing to extract archive link: {member.name}")
            ensure_inside_directory(extract_root, (extract_root / member.name).resolve())
        archive.extractall(path=extract_root)


def write_metadata(urls: list[str], parts: list[Path], archive_path: Path | None, metadata_path: Path) -> None:
    payload = {
        "dataset_page": DATASET_PAGE,
        "urls": urls,
        "parts": [
            {
                "path": str(part.resolve()),
                "size_bytes": int(part.stat().st_size),
                "sha256": compute_sha256(part),
            }
            for part in parts
            if part.exists()
        ],
        "archive": None,
    }
    if archive_path is not None and archive_path.exists():
        payload["archive"] = {
            "path": str(archive_path.resolve()),
            "size_bytes": int(archive_path.stat().st_size),
            "sha256": compute_sha256(archive_path),
        }
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def main() -> None:
    args = parse_args()
    output_dir = PROJECT_ROOT / args.output_dir
    archive_output = PROJECT_ROOT / args.archive_output
    extract_dir = PROJECT_ROOT / args.extract_dir

    html = fetch_html(args.dataset_page)
    urls = extract_candidate_links(args.dataset_page, html)
    if not urls:
        urls = DEFAULT_PARTS.copy()
    if args.limit is not None:
        urls = urls[: args.limit]
    if not urls:
        raise RuntimeError("No Northwestern-UCLA candidate links were discovered.")

    for url in urls:
        print(url)

    parts = [output_dir / Path(urlparse(url).path).name for url in urls]
    if args.download:
        parts = download_links(urls, output_dir)

    if args.assemble:
        parts = assemble_archive(output_dir, archive_output)
        print(f"[archive] {archive_output}")

    if args.extract:
        if not archive_output.exists():
            raise RuntimeError(f"Archive not found: {archive_output}")
        extract_archive(archive_output, extract_dir)
        print(f"[extract] {extract_dir}")

    if any(part.exists() for part in parts) or archive_output.exists():
        write_metadata(
            urls=urls,
            parts=parts,
            archive_path=archive_output if archive_output.exists() else None,
            metadata_path=output_dir / "download_metadata.json",
        )


if __name__ == "__main__":
    main()

"""
NeuroAid Automatic Data Discovery

Run this ONCE on the server. It will:
1. Scan common server locations for datasets
2. Auto-detect where your data is stored
3. Save the discovered path to data_paths.json
4. All training scripts will use this path automatically

Usage:
    python auto_discover_data.py
"""

import json
import sys
from pathlib import Path

# Common server data locations
SEARCH_PATHS = [
    "/data", "/datasets", "/home/data", "/mnt/data", "/mnt/datasets",
    "/shared/data", "/scratch", "/workspace/data", "/home",
    "./data", "./datasets", ".",
]

# Dataset patterns to search for
DATASET_PATTERNS = {
    "italian_pd_voice": ["italian", "Italian", "italian-parkinson", "italian_voice"],
    "figshare_pd_voice": ["figshare", "Figshare", "parkinson_voice"],
    "depvidmood": ["depvid", "DepVid", "depression_video", "dep_vid"],
    "behavioral_collected": ["behavioral", "Behavioral", "cognitive"],
    "ppmi": ["ppmi", "PPMI", "parkinson_progression"],
    "daic_woz": ["daic", "DAIC", "distress"],
    "affectnet": ["affectnet", "AffectNet"],
    "raf_db": ["rafdb", "RAF-DB", "RAF"],
    "uci_parkinsons": ["uci", "UCI", "parkinsons.data"],
}


def scan_path(root: Path) -> dict[str, Path]:
    """Scan a directory for dataset matches."""
    found = {}

    if not root.exists():
        return found

    try:
        # Check direct children
        for child in root.iterdir():
            if not child.is_dir():
                continue
            for name, patterns in DATASET_PATTERNS.items():
                if any(p.lower() in child.name.lower() for p in patterns):
                    if name not in found:
                        found[name] = child
    except PermissionError:
        pass

    # Check one level deeper
    try:
        for subdir in root.iterdir():
            if not subdir.is_dir():
                continue
            try:
                for child in subdir.iterdir():
                    if not child.is_dir():
                        continue
                    for name, patterns in DATASET_PATTERNS.items():
                        if any(p.lower() in child.name.lower() for p in patterns):
                            if name not in found:
                                found[name] = child
            except PermissionError:
                pass
    except PermissionError:
        pass

    return found


def main():
    print("=" * 70)
    print("NeuroAid Automatic Data Discovery")
    print("=" * 70)

    all_found = {}

    print("\nScanning common server locations...")
    for search_path in SEARCH_PATHS:
        p = Path(search_path)
        if not p.exists():
            continue

        found = scan_path(p)
        if found:
            print(f"  Found datasets in {p}:")
            for name, path in found.items():
                print(f"    - {name}: {path}")
            all_found.update(found)

    if not all_found:
        print("\nNo datasets found in common locations.")
        print("\nManual setup required. Run:")
        print("  python auto_discover_data.py /path/to/your/data")
        sys.exit(1)

    # Determine the common root
    roots = set(p.parent for p in all_found.values())
    if len(roots) == 1:
        common_root = roots.pop()
    else:
        # Use the first found path's parent as common root
        common_root = list(all_found.values())[0].parent

    print(f"\n{'=' * 70}")
    print(f"Discovered {len(all_found)} datasets")
    print(f"{'=' * 70}")

    for name, path in sorted(all_found.items()):
        print(f"  {name}: {path}")

    # Save config
    config = {
        "data_root": str(common_root),
        "auto_discovered": True,
        "datasets": {name: str(path) for name, path in all_found.items()},
    }

    config_path = Path("data_paths.json")
    config_path.write_text(json.dumps(config, indent=2))

    print(f"\n{'=' * 70}")
    print(f"Configuration saved to: {config_path.absolute()}")
    print(f"{'=' * 70}")
    print(f"\nData root: {common_root}")
    print("\nAll training scripts will now use this path automatically.")
    print("\nTo run training:")
    print(f"  python -m src.training.train_all --data-root {common_root}")

    return 0


if __name__ == "__main__":
    sys.exit(main())

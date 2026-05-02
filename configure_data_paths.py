"""
NeuroAid Data Path Configuration Script

Run this on the server to discover and configure dataset paths.
It will scan common locations and generate a config file for training.

Usage:
    python configure_data_paths.py [search_root]

    If no search_root provided, scans common server locations.
"""

import sys
import json
from pathlib import Path

# Common server locations to search
COMMON_SERVER_PATHS = [
    "/data",
    "/datasets",
    "/home/data",
    "/mnt/data",
    "/mnt/datasets",
    "/shared/data",
    "/scratch",
    "/workspace/data",
    "./data",
    "./datasets",
]

# Dataset directory names to look for
DATASET_DIRS = {
    "italian_pd_voice": ["italian_pd_voice", "italian-parkinson", "italian_voice"],
    "figshare_pd_voice": ["figshare_pd_voice", "figshare", "parkinson_voice"],
    "tappy": ["tappy"],
    "nqmitcsxpd": ["nqmitcsxpd", "neuroqwerty", "mit-csxpd"],
    "depvidmood": ["depvidmood", "dep_vid", "depression_video"],
    "lmvd": ["lmvd"],
    "common_voice": ["common_voice", "cv-corpus", "mozilla_common_voice"],
    "behavioral_collected": ["behavioral_collected", "behavioral", "cognitive"],
    "ppmi": ["ppmi", "PPMI"],
    "daic_woz": ["daic_woz", "daic", "DAIC"],
    "affectnet": ["affectnet", "AffectNet"],
    "raf_db": ["raf_db", "rafdb", "RAF-DB"],
}


def find_datasets(search_rools: list[Path]) -> dict[str, Path]:
    """Search for dataset directories."""
    found = {}

    for root in search_rools:
        if not root.exists():
            continue

        print(f"\nSearching: {root}")

        # Direct children
        for child in root.iterdir():
            if not child.is_dir():
                continue

            # Check if this dir matches any dataset pattern
            for dataset_name, patterns in DATASET_DIRS.items():
                if child.name.lower() in patterns or any(p in child.name.lower() for p in patterns):
                    if dataset_name not in found:
                        found[dataset_name] = child
                        print(f"  Found: {dataset_name} -> {child}")

        # One level deeper
        for subdir in root.iterdir():
            if not subdir.is_dir():
                continue
            for child in subdir.iterdir():
                if not child.is_dir():
                    continue
                for dataset_name, patterns in DATASET_DIRS.items():
                    if child.name.lower() in patterns or any(p in child.name.lower() for p in patterns):
                        if dataset_name not in found:
                            found[dataset_name] = child
                            print(f"  Found: {dataset_name} -> {child}")

    return found


def validate_dataset(path: Path, dataset_name: str) -> tuple[bool, str]:
    """Check if a directory contains valid dataset files."""
    if not path.exists():
        return False, "Directory does not exist"

    # Check for common dataset file patterns
    parquet_files = list(path.rglob("*.parquet"))
    csv_files = list(path.glob("*.csv"))
    nested_csv_files = list(path.rglob("*.csv"))
    wav_files = list(path.rglob("*.wav"))
    mp4_files = list(path.rglob("*.mp4"))
    npy_files = list(path.rglob("*.npy"))

    if dataset_name in ("italian_pd_voice", "figshare_pd_voice"):
        if parquet_files:
            return True, f"{len(parquet_files)} parquet files"
        if wav_files:
            return True, f"{len(wav_files)} wav files"
        return False, "No parquet or wav files found"

    elif dataset_name == "depvidmood":
        if mp4_files:
            return True, f"{len(mp4_files)} mp4 files"
        # Check subdirectories
        for sub in path.iterdir():
            if sub.is_dir():
                if list(sub.glob("*.mp4")):
                    return True, f"Videos in {sub.name}/"
        return False, "No mp4 files found"

    elif dataset_name in ("behavioral_collected", "tappy", "nqmitcsxpd"):
        txt_files = list(path.rglob("*.txt"))
        if csv_files or nested_csv_files or npy_files or txt_files:
            return True, f"{len(nested_csv_files)} csv + {len(txt_files)} txt + {len(npy_files)} npy files"
        return False, "No feature files found"

    elif dataset_name in ("lmvd", "common_voice"):
        if any(path.iterdir()):
            return True, "Directory has contents"
        return False, "Empty directory"

    elif dataset_name == "ppmi":
        if nested_csv_files:
            return True, f"{len(nested_csv_files)} csv files"
        xlsx = list(path.rglob("*.xlsx"))
        if xlsx:
            return True, f"{len(xlsx)} xlsx files"
        return False, "No data files found"

    elif dataset_name in ("daic_woz", "affectnet", "raf_db"):
        # Check for expected structure
        if any(path.iterdir()):
            return True, "Directory has contents"
        return False, "Empty directory"

    return True, "Unknown dataset type - assuming valid"


def generate_config(found_datasets: dict[str, Path]) -> str:
    """Generate JSON config for training scripts."""
    config = {
        "data_root": str(found_datasets.get("italian_pd_voice", Path(".")).parent),
        "datasets": {}
    }

    for name, path in found_datasets.items():
        valid, msg = validate_dataset(path, name)
        config["datasets"][name] = {
            "path": str(path),
            "valid": valid,
            "info": msg,
        }

    return json.dumps(config, indent=2)


def main():
    print("=" * 60)
    print("NeuroAid Data Path Configuration")
    print("=" * 60)

    # Determine search roots
    if len(sys.argv) > 1:
        search_rools = [Path(sys.argv[1])]
    else:
        search_rools = [Path(p) for p in COMMON_SERVER_PATHS]

    print(f"Searching {len(search_rools)} common locations...")

    # Find datasets
    found = find_datasets(search_rools)

    if not found:
        print("\nNo datasets found in common locations.")
        print("\nUsage: python configure_data_paths.py /path/to/your/data")
        print("\nOr set environment variable:")
        print("  export NEUROAID_DATA_ROOT=/path/to/datasets")
        sys.exit(1)

    print(f"\n{'=' * 60}")
    print(f"Found {len(found)} datasets:")
    print(f"{'=' * 60}")

    for name, path in sorted(found.items()):
        valid, info = validate_dataset(path, name)
        status = "OK" if valid else "CHECK"
        print(f"  [{status}] {name}: {path}")
        print(f"       -> {info}")

    # Generate config
    config_json = generate_config(found)
    config = json.loads(config_json)

    # Save to file
    config_path = Path("data_path_config.json")
    config_path.write_text(config_json)
    print(f"\n{'=' * 60}")
    print(f"Config saved to: {config_path.absolute()}")
    print(f"{'=' * 60}")

    # Print usage instructions
    print("\nUsage in training scripts:")
    print(f"  python -m src.training.train_fusion --data-root {config['data_root']}")
    print("\nOr set environment variable:")
    print(f"  export NEUROAID_DATA_ROOT={config['data_root']}")

    # Print dataset-specific paths
    print("\nDataset paths for --data-root:")
    for name, info in config["datasets"].items():
        if info["valid"]:
            print(f"  --dataset {name} -> {info['path']}")

    return 0


if __name__ == "__main__":
    sys.exit(main())

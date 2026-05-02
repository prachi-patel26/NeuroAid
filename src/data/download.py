"""
NeuroAid — Automated Dataset Download Script v2

Downloads all openly available datasets for the NeuroAid project.
Handles three download methods:
  1. AWS CLI (for OpenNeuro S3 datasets)
  2. HuggingFace datasets library (for Italian PD Voice)
  3. Kaggle CLI (for DepVidMood)
  4. Direct URL (for UCI Parkinson's, Figshare)

Prerequisites are installed automatically when running with --install-deps.

Usage:
    # First time: install download dependencies
    python -m src.data.download --install-deps

    # Download all open-access datasets
    python -m src.data.download --all

    # Download a specific dataset
    python -m src.data.download --dataset italian_pd_voice

    # List all datasets and status
    python -m src.data.download --list

    # Download only fully open datasets (no registration)
    python -m src.data.download --open-only
"""

import argparse
import json
import shutil
import subprocess
import sys
import tarfile
import zipfile
from pathlib import Path
from urllib.request import urlretrieve

from src.data.catalog import DATASET_CATALOG
from src.utils.logger import get_logger

logger = get_logger(__name__)

# === Project paths ===
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DATA_DIR = PROJECT_ROOT / "data" / "raw"


# === Helper utilities ===

class DownloadProgressBar:
    """Simple progress tracker for urlretrieve."""

    def __init__(self, dataset_name: str):
        self.dataset_name = dataset_name
        self.last_percent = -1

    def __call__(self, block_num: int, block_size: int, total_size: int):
        if total_size <= 0:
            return
        percent = min(int(block_num * block_size * 100 / total_size), 100)
        if percent != self.last_percent and percent % 10 == 0:
            logger.info(f"  [{self.dataset_name}] {percent}% downloaded")
            self.last_percent = percent


def run_cmd(cmd: list, cwd=None, check=True, env=None, timeout=None):
    """Run a shell command with logging."""
    logger.info(f"  Running: {' '.join(str(c) for c in cmd)}")
    return subprocess.run(
        cmd, cwd=cwd, check=check, capture_output=True,
        text=True, env=env, timeout=timeout,
    )


def download_file(url: str, dest: Path, dataset_name: str = "dataset") -> Path:
    """Download a file with progress tracking. Skips if already exists."""
    if dest.exists():
        logger.info(f"  [{dataset_name}] Already exists: {dest.name} — skipping")
        return dest

    dest.parent.mkdir(parents=True, exist_ok=True)
    logger.info(f"  [{dataset_name}] Downloading from {url}")
    urlretrieve(url, str(dest), DownloadProgressBar(dataset_name))
    logger.info(f"  [{dataset_name}] Saved to {dest}")
    return dest


def extract_archive(archive_path: Path, extract_to: Path):
    """Extract zip or tar.gz archive."""
    logger.info(f"  Extracting {archive_path.name} → {extract_to}")
    extract_to.mkdir(parents=True, exist_ok=True)

    if archive_path.suffix == ".zip":
        with zipfile.ZipFile(archive_path, "r") as zf:
            zf.extractall(extract_to)
    elif archive_path.name.endswith((".tar.gz", ".tgz")):
        with tarfile.open(archive_path, "r:gz") as tf:
            tf.extractall(extract_to)
    elif archive_path.name.endswith(".tar"):
        with tarfile.open(archive_path, "r") as tf:
            tf.extractall(extract_to)
    else:
        logger.warning(f"  Unknown archive format: {archive_path.name}")


def check_tool(tool_name: str) -> bool:
    """Check if a CLI tool is available."""
    return shutil.which(tool_name) is not None


def aws_s3_download(s3_path: str, local_dir: Path, dataset_name: str) -> bool:
    """Download from AWS S3 using AWS CLI (no credentials needed for OpenNeuro)."""
    if not check_tool("aws"):
        logger.error(f"[{dataset_name}] AWS CLI not found. Install with: pip install awscli")
        return False

    local_dir.mkdir(parents=True, exist_ok=True)
    try:
        run_cmd([
            "aws", "s3", "sync",
            "--no-sign-request",
            s3_path, str(local_dir),
        ], timeout=3600)  # 1 hour timeout for large datasets
        return True
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as e:
        logger.error(f"[{dataset_name}] AWS S3 download failed: {e}")
        return False


def merge_catalog_metadata(registry: dict[str, dict]) -> dict[str, dict]:
    """Attach the static dataset catalog metadata to the executable registry."""
    merged: dict[str, dict] = {}

    for key, info in registry.items():
        merged_info = dict(info)
        catalog = DATASET_CATALOG.get(key)

        if catalog is not None:
            merged_info.update({
                "title": catalog.title,
                "modalities": catalog.modalities,
                "conditions": catalog.conditions,
                "stage": catalog.stage,
                "license": catalog.license,
                "source_url": catalog.source_url,
                "download_strategy": catalog.download,
                "summary": catalog.summary,
                "recommended": catalog.recommended,
                "notes": catalog.notes,
            })
        else:
            merged_info.setdefault("title", key)
            merged_info.setdefault("modalities", tuple())
            merged_info.setdefault("conditions", tuple())
            merged_info.setdefault("stage", tuple())
            merged_info.setdefault("recommended", False)

        merged[key] = merged_info

    return merged


def filter_dataset_keys(
    access: str | None = None,
    modality: str | None = None,
    condition: str | None = None,
    recommended_only: bool = False,
) -> list[str]:
    """Filter dataset keys using the richer catalog metadata."""
    selected: list[str] = []

    for key, info in DATASET_REGISTRY.items():
        if access and info["access"] != access:
            continue
        if modality and modality not in info.get("modalities", ()):
            continue
        if condition and condition not in info.get("conditions", ()):
            continue
        if recommended_only and not info.get("recommended", False):
            continue
        selected.append(key)

    return selected


# ============================================================
# INSTALL DEPENDENCIES
# ============================================================

def install_dependencies():
    """Install all download dependencies into the current venv."""
    logger.info("=" * 60)
    logger.info("Installing download dependencies...")
    logger.info("=" * 60)

    deps = [
        ("awscli", "aws"),       # For OpenNeuro S3 downloads
        ("datasets", None),      # HuggingFace datasets library
        ("kaggle", "kaggle"),    # Kaggle CLI
        ("soundfile", None),     # Audio decoding for HuggingFace audio datasets
        ("librosa", None),       # Audio processing library
    ]

    for pkg, cli_name in deps:
        if cli_name and check_tool(cli_name):
            logger.info(f"  ✅ {pkg} already installed")
            continue

        logger.info(f"  📦 Installing {pkg}...")
        try:
            run_cmd([sys.executable, "-m", "pip", "install", pkg, "-q"])
            logger.info(f"  ✅ {pkg} installed successfully")
        except subprocess.CalledProcessError as e:
            logger.warning(f"  ⚠️ Failed to install {pkg}: {e}")

    logger.info("\n✅ Dependencies ready. You can now run: python -m src.data.download --all")
    logger.info("\nFor Kaggle: set up ~/.kaggle/kaggle.json with your API key")
    logger.info("  See: https://www.kaggle.com/docs/api\n")


# ============================================================
# DATASET DOWNLOADERS
# ============================================================


# --- 1. UCI Parkinson's (MDVP features, 195 samples) ---

def download_uci_parkinsons():
    """
    UCI Parkinson's Disease — 195 samples, 31 subjects, 22 MDVP features.
    Access: OPEN — direct download from UCI ML Repository.
    """
    name = "uci_parkinsons"
    dest = DATA_DIR / name
    marker = dest / ".download_complete"

    if marker.exists():
        logger.info(f"[{name}] Already downloaded. Skipping.")
        return True

    logger.info(f"[{name}] Downloading UCI Parkinson's Disease dataset...")

    url = "https://archive.ics.uci.edu/static/public/174/parkinsons.zip"
    archive = dest / "parkinsons.zip"
    download_file(url, archive, name)
    extract_archive(archive, dest)
    marker.touch()
    logger.info(f"[{name}] ✅ Download complete (195 samples, 22 MDVP features)")
    return True


# --- 2. Italian PD Voice & Speech (1,662 recordings, 1.44 GB) ---

def download_italian_pd_voice():
    """
    Italian Parkinson's Voice and Speech — 1,662 raw audio recordings.
    Access: OPEN — HuggingFace datasets.
    Much larger than UCI — raw WAV files usable with Wav2Vec 2.0 pipeline.
    """
    name = "italian_pd_voice"
    dest = DATA_DIR / name
    marker = dest / ".download_complete"

    if marker.exists():
        logger.info(f"[{name}] Already downloaded. Skipping.")
        return True

    logger.info(f"[{name}] Downloading Italian PD Voice (1,662 recordings, ~1.44 GB)...")

    try:
        dest.mkdir(parents=True, exist_ok=True)

        # The HuggingFace dataset has a broken custom audio loading script.
        # Download raw Parquet files directly from HuggingFace CDN instead —
        # they contain audio bytes + metadata and work without the broken script.
        import json
        from urllib.request import urlopen, Request

        api_url = (
            "https://huggingface.co/api/datasets/birgermoell/"
            "Italian_Parkinsons_Voice_and_Speech/parquet"
        )
        try:
            req = Request(api_url, headers={"Accept": "application/json"})
            with urlopen(req, timeout=30) as resp:
                parquet_info = json.loads(resp.read().decode())

            # Response format: {"default": {"train": ["url1", "url2", ...]}}
            parquet_files = []
            for split_dict in parquet_info.values():        # iterate configs
                if isinstance(split_dict, dict):
                    for urls in split_dict.values():        # iterate splits
                        if isinstance(urls, list):
                            parquet_files.extend(u for u in urls if isinstance(u, str))

        except Exception:
            # Fallback: hardcoded known shards (3 shards as of March 2025)
            base = (
                "https://huggingface.co/api/datasets/birgermoell/"
                "Italian_Parkinsons_Voice_and_Speech/parquet/default/train/"
            )
            parquet_files = [base + f"{i}.parquet" for i in range(3)]

        if not parquet_files:
            logger.error(f"[{name}] Could not find parquet files to download")
            return False

        for url in parquet_files:
            fname = url.split("/")[-1].split("?")[0]
            fpath = dest / fname
            if not fpath.exists():
                download_file(url, fpath, name)

        marker.touch()
        logger.info(f"[{name}] ✅ Download complete ({len(parquet_files)} parquet shard(s))")
        logger.info(f"  Load with: import pandas as pd; df = pd.read_parquet('{dest}')")
        return True
    except Exception as e:
        logger.error(f"[{name}] Download failed: {e}")
        return False


# --- 3. DepVidMood — 4,732 facial expression videos for depression ---

def download_depvidmood():
    """
    DepVidMood: Facial Expression Video Dataset — 4,732 videos, 1.13 GB.
    Labels: sad, neutral, happy, not/mildly/moderately/severely depressed.
    Access: OPEN (CC0) — Kaggle.
    Replaces D-Vlog (repo deleted).
    """
    name = "depvidmood"
    dest = DATA_DIR / name
    marker = dest / ".download_complete"

    if marker.exists():
        logger.info(f"[{name}] Already downloaded. Skipping.")
        return True

    logger.info(f"[{name}] Downloading DepVidMood (4,732 videos, ~1.13 GB)...")

    if not check_tool("kaggle"):
        logger.error(f"[{name}] Kaggle CLI not found.")
        logger.info(f"  Run: pip install kaggle")
        logger.info(f"  Then set up ~/.kaggle/kaggle.json with your API key")
        logger.info(f"  See: https://www.kaggle.com/docs/api")
        return False

    dest.mkdir(parents=True, exist_ok=True)
    try:
        run_cmd([
            "kaggle", "datasets", "download",
            "-d", "ziya07/depvidmood-facial-expression-video-dataset",
            "-p", str(dest),
            "--unzip",
        ], timeout=1800)
        marker.touch()
        logger.info(f"[{name}] ✅ Download complete (4,732 videos, depression labels)")
        return True
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as e:
        logger.error(f"[{name}] Kaggle download failed: {e}")
        logger.info(f"  Try manually: kaggle datasets download -d ziya07/depvidmood-facial-expression-video-dataset")
        return False


# --- 4. OpenNeuro: PD EEG Mortality (ds007020) ---

def download_openneuro_pd_eeg_mortality():
    """
    EEG Mortality Dataset in Parkinson's Disease — ds007020.
    Resting-state EEG from PD patients + age-matched HC.
    Access: OPEN — AWS S3 (no sign-in required).
    """
    name = "openneuro_pd_eeg_mortality"
    dest = DATA_DIR / name
    marker = dest / ".download_complete"

    if marker.exists():
        logger.info(f"[{name}] Already downloaded. Skipping.")
        return True

    logger.info(f"[{name}] Downloading PD EEG Mortality dataset (ds007020) from OpenNeuro...")

    success = aws_s3_download(
        "s3://openneuro.org/ds007020",
        dest,
        name,
    )

    if success:
        marker.touch()
        logger.info(f"[{name}] ✅ Download complete (PD resting-state EEG)")
    return success


# --- 5. OpenNeuro: PD EEG Rest Eyes Open (ds004584) — 149 subjects ---

def download_openneuro_pd_eeg_rest():
    """
    PD EEG Rest Eyes Open — 149 subjects (100 PD, 49 HC), 64-channel BrainVision.
    Access: OPEN — AWS S3 (no sign-in required).
    This is our LARGEST open PD dataset.
    """
    name = "openneuro_pd_eeg_rest"
    dest = DATA_DIR / name
    marker = dest / ".download_complete"

    if marker.exists():
        logger.info(f"[{name}] Already downloaded. Skipping.")
        return True

    logger.info(f"[{name}] Downloading PD EEG Rest (ds004584): 149 subjects, 64-channel...")

    success = aws_s3_download(
        "s3://openneuro.org/ds004584",
        dest,
        name,
    )

    if success:
        marker.touch()
        logger.info(f"[{name}] ✅ Download complete (100 PD + 49 HC, 64-ch EEG)")
    return success


# --- 6. OpenNeuro: Depression Resting EEG (ds003478) ---

def download_openneuro_depression_eeg():
    """
    EEG: Depression Rest — ds003478.
    Resting-state EEG from patients with depression.
    Access: OPEN — AWS S3.
    """
    name = "openneuro_depression_eeg"
    dest = DATA_DIR / name
    marker = dest / ".download_complete"

    if marker.exists():
        logger.info(f"[{name}] Already downloaded. Skipping.")
        return True

    logger.info(f"[{name}] Downloading Depression Resting EEG (ds003478) from OpenNeuro...")

    success = aws_s3_download(
        "s3://openneuro.org/ds003478",
        dest,
        name,
    )

    if success:
        marker.touch()
        logger.info(f"[{name}] ✅ Download complete (depression resting-state EEG)")
    return success


# --- 7. OpenNeuro: Depression + HC EEG (ds002748) — 72 subjects ---

def download_openneuro_depression_hc_eeg():
    """
    Resting state EEG: 51 mild depression + 21 healthy controls — ds002748.
    Access: OPEN — AWS S3.
    """
    name = "openneuro_depression_hc_eeg"
    dest = DATA_DIR / name
    marker = dest / ".download_complete"

    if marker.exists():
        logger.info(f"[{name}] Already downloaded. Skipping.")
        return True

    logger.info(f"[{name}] Downloading Depression/HC EEG (ds002748): 51 dep + 21 HC...")

    success = aws_s3_download(
        "s3://openneuro.org/ds002748",
        dest,
        name,
    )

    if success:
        marker.touch()
        logger.info(f"[{name}] ✅ Download complete (51 depression + 21 HC)")
    return success


# --- 8. OpenNeuro: Alzheimer's + Frontotemporal Dementia EEG (ds004504) — 88 subjects ---

def download_openneuro_alzheimers_eeg():
    """
    EEG from 88 subjects: 36 Alzheimer's, rest are FTD + healthy controls — ds004504.
    Resting state, eyes closed.
    Access: OPEN — AWS S3.
    """
    name = "openneuro_alzheimers_eeg"
    dest = DATA_DIR / name
    marker = dest / ".download_complete"

    if marker.exists():
        logger.info(f"[{name}] Already downloaded. Skipping.")
        return True

    logger.info(f"[{name}] Downloading Alzheimer's EEG (ds004504): 88 subjects...")

    success = aws_s3_download(
        "s3://openneuro.org/ds004504",
        dest,
        name,
    )

    if success:
        marker.touch()
        logger.info(f"[{name}] ✅ Download complete (36 AD + FTD + HC resting EEG)")
    return success


# --- 9. OpenNeuro: PD Resting State EEG (ds002778) — UCSD ---

def download_openneuro_ucsd_pd_eeg():
    """
    UC San Diego Resting State EEG from PD Patients — ds002778.
    Access: OPEN — AWS S3.
    """
    name = "openneuro_ucsd_pd_eeg"
    dest = DATA_DIR / name
    marker = dest / ".download_complete"

    if marker.exists():
        logger.info(f"[{name}] Already downloaded. Skipping.")
        return True

    logger.info(f"[{name}] Downloading UCSD PD Resting EEG (ds002778) from OpenNeuro...")

    success = aws_s3_download(
        "s3://openneuro.org/ds002778",
        dest,
        name,
    )

    if success:
        marker.touch()
        logger.info(f"[{name}] ✅ Download complete (UCSD PD resting-state EEG)")
    return success


# --- 10. Figshare: PD Voice Samples ---

def download_figshare_pd_voice():
    """
    Voice Samples for PD Patients and Healthy Controls — Figshare.
    Demographics + raw voice samples with PD/HC labels.
    Access: OPEN — direct download.
    """
    name = "figshare_pd_voice"
    dest = DATA_DIR / name
    marker = dest / ".download_complete"

    if marker.exists():
        logger.info(f"[{name}] Already downloaded. Skipping.")
        return True

    logger.info(f"[{name}] Downloading Figshare PD Voice Samples...")
    dest.mkdir(parents=True, exist_ok=True)

    # Figshare requires following redirects — use requests or urllib with redirect handling
    # The API endpoint returns individual file URLs
    api_url = "https://api.figshare.com/v2/articles/23849127/files"

    try:
        import json
        from urllib.request import urlopen, Request

        # Get list of files from Figshare API
        req = Request(api_url, headers={"Accept": "application/json"})
        with urlopen(req) as resp:
            files = json.loads(resp.read().decode())

        if not files:
            logger.error(f"[{name}] No files found in Figshare article")
            return False

        for file_info in files:
            fname = file_info["name"]
            furl = file_info["download_url"]
            fpath = dest / fname

            if not fpath.exists():
                download_file(furl, fpath, name)

                # Extract if it's an archive
                if fname.endswith(".zip"):
                    extract_archive(fpath, dest)

        marker.touch()
        logger.info(f"[{name}] ✅ Download complete (PD/HC voice samples, {len(files)} files)")
        return True
    except Exception as e:
        logger.error(f"[{name}] Download failed: {e}")
        return False


def download_lmvd():
    """
    LMVD: public multimodal depression dataset release from Figshare.
    The public files are processed features instead of raw videos.
    """
    name = "lmvd"
    dest = DATA_DIR / name
    marker = dest / ".download_complete"

    if marker.exists():
        logger.info(f"[{name}] Already downloaded. Skipping.")
        return True

    logger.info(f"[{name}] Downloading LMVD Figshare release...")
    dest.mkdir(parents=True, exist_ok=True)

    api_url = "https://api.figshare.com/v2/articles/25698351/files"

    try:
        from urllib.request import Request, urlopen

        req = Request(api_url, headers={"Accept": "application/json"})
        with urlopen(req) as resp:
            files = json.loads(resp.read().decode())

        if not files:
            logger.error(f"[{name}] No files found in Figshare article")
            return False

        for file_info in files:
            fname = file_info["name"]
            furl = file_info["download_url"]
            fpath = dest / fname

            if not fpath.exists():
                download_file(furl, fpath, name)
                if fname.endswith((".zip", ".tar", ".tar.gz", ".tgz")):
                    extract_archive(fpath, dest)

        marker.touch()
        logger.info(f"[{name}] ✅ Download complete ({len(files)} file(s))")
        return True
    except Exception as e:
        logger.error(f"[{name}] Download failed: {e}")
        logger.info("  If the Figshare article layout changed, download LMVD manually from the source page.")
        return False


def download_tappy():
    """Download the Tappy keystroke dataset from PhysioNet's public S3 mirror."""
    name = "tappy"
    dest = DATA_DIR / name
    marker = dest / ".download_complete"

    if marker.exists():
        logger.info(f"[{name}] Already downloaded. Skipping.")
        return True

    logger.info(f"[{name}] Downloading Tappy keystroke dataset from PhysioNet...")
    success = aws_s3_download("s3://physionet-open/tappy/1.0.0/", dest, name)

    if success:
        marker.touch()
        logger.info(f"[{name}] ✅ Download complete")
    return success


def download_nqmitcsxpd():
    """Download the neuroQWERTY MIT-CSXPD dataset from PhysioNet."""
    name = "nqmitcsxpd"
    dest = DATA_DIR / name
    marker = dest / ".download_complete"

    if marker.exists():
        logger.info(f"[{name}] Already downloaded. Skipping.")
        return True

    logger.info(f"[{name}] Downloading neuroQWERTY MIT-CSXPD from PhysioNet...")
    success = aws_s3_download("s3://physionet-open/nqmitcsxpd/1.0.0/", dest, name)

    if success:
        marker.touch()
        logger.info(f"[{name}] ✅ Download complete")
    return success


# --- 11. FER-2013 (Facial Expression Recognition) ---

def download_fer2013():
    """
    FER-2013: Facial Expression Recognition 2013 — 35,887 images, 50 MB.
    Labels: 0=Angry, 1=Disgust, 2=Fear, 3=Happy, 4=Sad, 5=Surprise, 6=Neutral
    Access: OPEN — Kaggle (msambare/fer2013).
    """
    name = "fer2013"
    dest = DATA_DIR / name
    marker = dest / ".download_complete"

    if marker.exists():
        logger.info(f"[{name}] Already downloaded. Skipping.")
        return True

    logger.info(f"[{name}] Downloading FER-2013 (35K images, ~50 MB)...")

    if not check_tool("kaggle"):
        logger.error(f"[{name}] Kaggle CLI not found.")
        return False

    dest.mkdir(parents=True, exist_ok=True)
    try:
        run_cmd([
            "kaggle", "datasets", "download",
            "-d", "msambare/fer2013",
            "-p", str(dest),
            "--unzip",
        ], timeout=600)
        marker.touch()
        logger.info(f"[{name}] ✅ Download complete (35,887 images, 7 emotions)")
        return True
    except Exception as e:
        logger.error(f"[{name}] Kaggle download failed: {e}")
        return False


# --- Gated datasets (instructions only) ---

def download_affectnet():
    name = "affectnet"
    dest = DATA_DIR / name
    if dest.exists() and any(dest.iterdir()):
        logger.info(f"[{name}] Data found. Marking as available.")
        (dest / ".download_complete").touch()
        return True
    dest.mkdir(parents=True, exist_ok=True)
    logger.info(f"[{name}] ⚠️  AffectNet requires registration.")
    logger.info(f"  1. Visit: http://mohammadmahoor.com/affectnet/")
    logger.info(f"  2. Email authors for access")
    logger.info(f"  3. Place data in: {dest}")
    return False


def download_rafdb():
    name = "raf_db"
    dest = DATA_DIR / name
    if dest.exists() and any(dest.iterdir()):
        logger.info(f"[{name}] Data found. Marking as available.")
        (dest / ".download_complete").touch()
        return True
    dest.mkdir(parents=True, exist_ok=True)
    logger.info(f"[{name}] ⚠️  RAF-DB requires registration.")
    logger.info(f"  1. Visit: http://www.whdeng.cn/RAF/model1.html")
    logger.info(f"  2. Submit request form")
    logger.info(f"  3. Place data in: {dest}")
    return False


def download_daic_woz():
    name = "daic_woz"
    dest = DATA_DIR / name
    if dest.exists() and any(dest.iterdir()):
        logger.info(f"[{name}] Data found. Marking as available.")
        (dest / ".download_complete").touch()
        return True
    dest.mkdir(parents=True, exist_ok=True)
    logger.info(f"[{name}] ⚠️  DAIC-WOZ requires USC data agreement.")
    logger.info(f"  1. Visit: https://dcapswoz.ict.usc.edu/")
    logger.info(f"  2. Sign EULA and submit request")
    logger.info(f"  3. Place data in: {dest}")
    return False


def download_ppmi():
    name = "ppmi"
    dest = DATA_DIR / name
    if dest.exists() and any(dest.iterdir()):
        logger.info(f"[{name}] Data found. Marking as available.")
        (dest / ".download_complete").touch()
        return True
    dest.mkdir(parents=True, exist_ok=True)
    logger.info(f"[{name}] ⚠️  PPMI requires registration + DUA.")
    logger.info(f"  1. Visit: https://www.ppmi-info.org/access-data-specimens/download-data")
    logger.info(f"  2. Sign data use agreement")
    logger.info(f"  3. Place data in: {dest}")
    return False


def download_mpower():
    name = "mpower"
    dest = DATA_DIR / name
    if dest.exists() and any(dest.iterdir()):
        logger.info(f"[{name}] Data found. Marking as available.")
        (dest / ".download_complete").touch()
        return True
    dest.mkdir(parents=True, exist_ok=True)
    logger.info(f"[{name}] ⚠️  mPower requires Synapse registration.")
    logger.info(f"  This is the GOLD STANDARD: 8,000+ subjects (voice, walk, tap, memory)")
    logger.info(f"  1. Visit: https://www.synapse.org/mpower")
    logger.info(f"  2. Create Synapse account, agree to data terms")
    logger.info(f"  3. Download via Synapse CLI or web")
    logger.info(f"  4. Place data in: {dest}")
    return False


def download_common_voice():
    """Print setup instructions for Mozilla Common Voice."""
    name = "common_voice"
    dest = DATA_DIR / name
    if dest.exists() and any(dest.iterdir()):
        logger.info(f"[{name}] Data found. Marking as available.")
        (dest / ".download_complete").touch()
        return True
    dest.mkdir(parents=True, exist_ok=True)
    logger.info(f"[{name}] Mozilla Common Voice is open but downloaded through Mozilla Data Collective.")
    logger.info("  1. Visit the Mozilla Data Collective dataset page")
    logger.info("  2. Download the language subset you want on the training server")
    logger.info(f"  3. Place the extracted files in: {dest}")
    return False


# ============================================================
# REGISTRY
# ============================================================

DATASET_REGISTRY = {
    # ---- OPEN ACCESS (auto-download) ----
    "uci_parkinsons": {
        "fn": download_uci_parkinsons,
        "access": "open",
        "desc": "UCI Parkinson's (195 samples, 22 MDVP audio features)",
        "size": "~1 MB",
    },
    "italian_pd_voice": {
        "fn": download_italian_pd_voice,
        "access": "open",
        "desc": "Italian PD Voice & Speech (1,662 recordings, raw WAV)",
        "size": "~1.44 GB",
    },
    "depvidmood": {
        "fn": download_depvidmood,
        "access": "open",
        "desc": "DepVidMood depression facial videos (4,732 videos, CC0)",
        "size": "~1.13 GB",
    },
    "fer2013": {
        "fn": download_fer2013,
        "access": "open",
        "desc": "FER-2013 facial expression datasets (35K images)",
        "size": "~50 MB",
    },
    "figshare_pd_voice": {
        "fn": download_figshare_pd_voice,
        "access": "open",
        "desc": "Figshare PD Voice Samples (PD/HC labeled, raw audio)",
        "size": "~500 MB",
    },
    "tappy": {
        "fn": download_tappy,
        "access": "open",
        "desc": "Tappy keystroke logs for Parkinson's behavioral modeling",
        "size": "85.1 MB",
    },
    "nqmitcsxpd": {
        "fn": download_nqmitcsxpd,
        "access": "open",
        "desc": "neuroQWERTY MIT-CSXPD keystroke dataset",
        "size": "7.3 MB",
    },
    "lmvd": {
        "fn": download_lmvd,
        "access": "open",
        "desc": "LMVD multimodal depression dataset (processed public release)",
        "size": "15.2 GB",
    },
    "openneuro_pd_eeg_rest": {
        "fn": download_openneuro_pd_eeg_rest,
        "access": "open",
        "desc": "OpenNeuro PD EEG Rest (149 subj: 100 PD + 49 HC, 64-ch)",
        "size": "~5 GB",
    },
    "openneuro_pd_eeg_mortality": {
        "fn": download_openneuro_pd_eeg_mortality,
        "access": "open",
        "desc": "OpenNeuro PD EEG Mortality (ds007020, resting-state)",
        "size": "~2 GB",
    },
    "openneuro_ucsd_pd_eeg": {
        "fn": download_openneuro_ucsd_pd_eeg,
        "access": "open",
        "desc": "UCSD PD Resting EEG (ds002778)",
        "size": "~2 GB",
    },
    "openneuro_depression_eeg": {
        "fn": download_openneuro_depression_eeg,
        "access": "open",
        "desc": "OpenNeuro Depression Resting EEG (ds003478)",
        "size": "~1 GB",
    },
    "openneuro_depression_hc_eeg": {
        "fn": download_openneuro_depression_hc_eeg,
        "access": "open",
        "desc": "OpenNeuro Depression/HC EEG (51 dep + 21 HC, ds002748)",
        "size": "~1 GB",
    },
    "openneuro_alzheimers_eeg": {
        "fn": download_openneuro_alzheimers_eeg,
        "access": "open",
        "desc": "OpenNeuro Alzheimer's EEG (88 subj: 36 AD + FTD + HC)",
        "size": "~1.5 GB",
    },

    # ---- REGISTRATION REQUIRED (instructions printed) ----
    "affectnet": {
        "fn": download_affectnet,
        "access": "registration",
        "desc": "AffectNet facial expressions (450K images, 8 classes)",
        "size": "~20 GB",
    },
    "raf_db": {
        "fn": download_rafdb,
        "access": "registration",
        "desc": "RAF-DB facial expressions (30K images, 7 classes)",
        "size": "~2 GB",
    },
    "mpower": {
        "fn": download_mpower,
        "access": "registration",
        "desc": "mPower PD (8,000+ subj: voice, walk, tap, memory) ⭐",
        "size": "~50+ GB",
    },

    # ---- DATA AGREEMENT REQUIRED ----
    "daic_woz": {
        "fn": download_daic_woz,
        "access": "agreement",
        "desc": "DAIC-WOZ depression interviews (189 sessions, A+V+T)",
        "size": "~30 GB",
    },
    "ppmi": {
        "fn": download_ppmi,
        "access": "agreement",
        "desc": "PPMI Parkinson's multimodal (400+ subjects, longitudinal)",
        "size": "~100+ GB",
    },
    "common_voice": {
        "fn": download_common_voice,
        "access": "registration",
        "desc": "Mozilla Common Voice for open speech pretraining",
        "size": "variable",
    },
}
DATASET_REGISTRY = merge_catalog_metadata(DATASET_REGISTRY)


# ============================================================
# CLI
# ============================================================

def list_datasets():
    """Print all available datasets and their status."""
    access_icons = {"open": "🟢", "registration": "🟡", "agreement": "🔴"}

    print("\n" + "=" * 80)
    print("  NeuroAid Dataset Registry (v2)")
    print("=" * 80)

    # Group by access level
    for access_level, icon in access_icons.items():
        header = {
            "open": "OPEN ACCESS (auto-download)",
            "registration": "REGISTRATION REQUIRED (instructions)",
            "agreement": "DATA AGREEMENT REQUIRED (instructions)",
        }[access_level]

        print(f"\n  {icon} {header}")
        print("  " + "-" * 76)

        for key, info in DATASET_REGISTRY.items():
            if info["access"] != access_level:
                continue
            dest = DATA_DIR / key
            status = "✅ Downloaded" if (dest / ".download_complete").exists() else "⬜ Not downloaded"
            size = info.get("size", "")
            print(f"    {key:30s} | {status:20s} | {size:10s} | {info['desc']}")

    print("\n" + "=" * 80)
    print(f"  Data directory: {DATA_DIR}")
    print(f"  Open datasets: {sum(1 for v in DATASET_REGISTRY.values() if v['access'] == 'open')}")
    print(f"  Total datasets: {len(DATASET_REGISTRY)}")
    print("=" * 80 + "\n")


def download_all():
    """Download all datasets (open ones automatically, gated ones print instructions)."""
    results = {"success": [], "instructions": [], "failed": []}

    for key, info in DATASET_REGISTRY.items():
        try:
            success = info["fn"]()
            if success:
                results["success"].append(key)
            else:
                results["instructions"].append(key)
        except Exception as e:
            logger.error(f"[{key}] ❌ Failed: {e}")
            results["failed"].append(key)

    # Summary
    print("\n" + "=" * 60)
    print("  Download Summary")
    print("=" * 60)
    if results["success"]:
        print(f"  ✅ Downloaded:    {', '.join(results['success'])}")
    if results["instructions"]:
        print(f"  ℹ️  Need access:   {', '.join(results['instructions'])}")
    if results["failed"]:
        print(f"  ❌ Failed:        {', '.join(results['failed'])}")
    print("=" * 60 + "\n")


def download_open_only():
    """Download only fully open datasets."""
    for key, info in DATASET_REGISTRY.items():
        if info["access"] == "open":
            try:
                info["fn"]()
            except Exception as e:
                logger.error(f"[{key}] ❌ Failed: {e}")


def list_datasets_filtered(
    modality: str | None = None,
    condition: str | None = None,
    recommended_only: bool = False,
):
    """Enhanced dataset listing with modality/condition filters."""
    access_icons = {"open": "[open]", "registration": "[gated]", "agreement": "[agreement]"}

    print("\n" + "=" * 80)
    print("  NeuroAid Dataset Registry (v3)")
    print("=" * 80)

    for access_level, icon in access_icons.items():
        header = {
            "open": "OPEN ACCESS (auto-download)",
            "registration": "REGISTRATION REQUIRED (instructions)",
            "agreement": "DATA AGREEMENT REQUIRED (instructions)",
        }[access_level]
        print(f"\n  {icon} {header}")
        print("  " + "-" * 76)

        for key in filter_dataset_keys(
            access=access_level,
            modality=modality,
            condition=condition,
            recommended_only=recommended_only,
        ):
            info = DATASET_REGISTRY[key]
            dest = DATA_DIR / key
            status = "downloaded" if (dest / ".download_complete").exists() else "not-downloaded"
            modalities = ",".join(info.get("modalities", ())) or "-"
            conditions = ",".join(info.get("conditions", ())) or "-"
            marker = "*" if info.get("recommended", False) else " "
            print(
                f"  {marker} {key:24s} | {status:14s} | {info.get('size', ''):10s} | "
                f"{modalities:18s} | {conditions:12s}"
            )
            print(f"      {info.get('summary', info['desc'])}")

    print("\n" + "=" * 80)
    print(f"  Data directory: {DATA_DIR}")
    print(f"  Open datasets: {sum(1 for v in DATASET_REGISTRY.values() if v['access'] == 'open')}")
    print(f"  Total datasets: {len(DATASET_REGISTRY)}")
    print("=" * 80 + "\n")


def download_all_filtered(
    modality: str | None = None,
    condition: str | None = None,
    recommended_only: bool = False,
):
    """Download all datasets matching the active filters."""
    results = {"success": [], "instructions": [], "failed": []}

    for key in filter_dataset_keys(
        modality=modality,
        condition=condition,
        recommended_only=recommended_only,
    ):
        info = DATASET_REGISTRY[key]
        try:
            success = info["fn"]()
            if success:
                results["success"].append(key)
            else:
                results["instructions"].append(key)
        except Exception as e:
            logger.error(f"[{key}] Failed: {e}")
            results["failed"].append(key)

    print("\n" + "=" * 60)
    print("  Download Summary")
    print("=" * 60)
    if results["success"]:
        print(f"  Downloaded:  {', '.join(results['success'])}")
    if results["instructions"]:
        print(f"  Need access: {', '.join(results['instructions'])}")
    if results["failed"]:
        print(f"  Failed:      {', '.join(results['failed'])}")
    print("=" * 60 + "\n")


def download_open_only_filtered(
    modality: str | None = None,
    condition: str | None = None,
    recommended_only: bool = False,
):
    """Download only open datasets matching the active filters."""
    for key in filter_dataset_keys(
        access="open",
        modality=modality,
        condition=condition,
        recommended_only=recommended_only,
    ):
        info = DATASET_REGISTRY[key]
        try:
            info["fn"]()
        except Exception as e:
            logger.error(f"[{key}] Failed: {e}")


def main():
    parser = argparse.ArgumentParser(
        description="NeuroAid — Automated Dataset Downloader v2",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python -m src.data.download --install-deps    # Install AWS CLI, HuggingFace, Kaggle
  python -m src.data.download --all             # Download everything possible
  python -m src.data.download --open-only       # Download only open-access datasets
  python -m src.data.download --dataset italian_pd_voice  # Download one dataset
  python -m src.data.download --list            # Show all datasets and status
        """,
    )

    parser.add_argument("--install-deps", action="store_true", help="Install download dependencies (AWS CLI, datasets, kaggle)")
    parser.add_argument("--all", action="store_true", help="Download all datasets")
    parser.add_argument("--dataset", type=str, help="Download a specific dataset by key")
    parser.add_argument("--list", action="store_true", help="List all datasets and their status")
    parser.add_argument("--open-only", action="store_true", help="Download only open-access datasets")
    parser.add_argument(
        "--modality",
        choices=["audio", "vision", "behavioral", "audio_features", "eeg", "multimodal", "text"],
        help="Filter datasets by modality",
    )
    parser.add_argument(
        "--condition",
        choices=["parkinsons", "depression", "cognitive", "foundation"],
        help="Filter datasets by target condition",
    )
    parser.add_argument(
        "--recommended",
        action="store_true",
        help="Show/download only the currently recommended datasets",
    )

    args = parser.parse_args()

    if args.install_deps:
        install_dependencies()
    elif args.list:
        list_datasets_filtered(
            modality=args.modality,
            condition=args.condition,
            recommended_only=args.recommended,
        )
    elif args.dataset:
        if args.dataset not in DATASET_REGISTRY:
            logger.error(f"Unknown dataset: {args.dataset}")
            logger.info(f"Available: {', '.join(DATASET_REGISTRY.keys())}")
            sys.exit(1)
        DATASET_REGISTRY[args.dataset]["fn"]()
    elif args.open_only:
        download_open_only_filtered(
            modality=args.modality,
            condition=args.condition,
            recommended_only=args.recommended,
        )
    elif args.all:
        download_all_filtered(
            modality=args.modality,
            condition=args.condition,
            recommended_only=args.recommended,
        )
    else:
        parser.print_help()


if __name__ == "__main__":
    main()

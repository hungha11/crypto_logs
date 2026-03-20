import json
import logging
from pathlib import Path
from typing import Generator


# Setup logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def list_json_files(raw_dir: str | Path) -> list[Path]:
    """
    Scan data/raw/*/*.json and return a sorted list of Path objects.
    Folders are sorted numerically, files lexicographically.
    """
    raw_path = Path(raw_dir)
    json_files = []

    # Get all subdirectories
    dirs = [d for d in raw_path.iterdir() if d.is_dir()]

    # Sort directories numerically by name
    def sort_key(path: Path):
        try:
            return int(path.name)
        except ValueError:
            return path.name

    dirs.sort(key=sort_key)

    for d in dirs:
        # Get all json files in the directory
        files = sorted([f for f in d.glob("*.json")])
        json_files.extend(files)

    return json_files


def load_json_file(path: str | Path) -> dict | None:
    """
    Load a single JSON file.
    """
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception as e:
        logger.error(f"Failed to load {path}: {e}")
        return None


def iter_transactions(raw_dir: str | Path) -> Generator[dict, None, None]:
    """
    Yield raw tx dict one by one from all json files.
    """
    files = list_json_files(raw_dir)
    for file_path in files:
        data = load_json_file(file_path)
        if not data or "data" not in data or "list" not in data["data"]:
            logger.warning(f"Malformed or empty file: {file_path}")
            continue

        for tx in data["data"]["list"]:
            yield tx


def iter_unique_transactions(raw_dir: str | Path) -> Generator[dict, None, None]:
    """
    Yield unique raw tx dict by tx hash.
    First occurrence wins.
    """
    seen_hashes = set()
    for tx in iter_transactions(raw_dir):
        tx_hash = tx.get("hash")
        if tx_hash and tx_hash not in seen_hashes:
            seen_hashes.add(tx_hash)
            yield tx

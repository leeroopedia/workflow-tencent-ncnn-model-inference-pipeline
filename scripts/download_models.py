#!/usr/bin/env python3
"""
Download example ncnn model files for testing.

Downloads SqueezeNet v1.1 .param and .bin files from the official
ncnn-assets repository.

Usage:
    python scripts/download_models.py
    python scripts/download_models.py --output-dir models/
"""

import argparse
import logging
import sys
import urllib.request
from pathlib import Path

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)

MODELS = {
    "squeezenet_v1.1": {
        "param": "https://raw.githubusercontent.com/nihui/ncnn-assets/master/models/squeezenet_v1.1.param",
        "bin": "https://raw.githubusercontent.com/nihui/ncnn-assets/master/models/squeezenet_v1.1.bin",
    },
}


def download_file(url: str, dest: Path) -> None:
    """Download a file from a URL to a local path."""
    if dest.exists():
        logger.info("Already exists: %s", dest)
        return
    logger.info("Downloading %s -> %s", url, dest)
    urllib.request.urlretrieve(url, str(dest))
    logger.info("Downloaded: %s (%.1f KB)", dest, dest.stat().st_size / 1024)


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--output-dir",
        default="models",
        help="Directory to save model files (default: models/).",
    )
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    for model_name, urls in MODELS.items():
        logger.info("Downloading model: %s", model_name)
        download_file(urls["param"], output_dir / f"{model_name}.param")
        download_file(urls["bin"], output_dir / f"{model_name}.bin")

    logger.info("All models downloaded to %s", output_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())

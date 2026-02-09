#!/usr/bin/env python3
"""
Run the ncnn Model Inference Pipeline on an image.

This is the main entry point. It loads a YAML config, builds the
5-step pipeline, and runs classification on the provided image.

Usage:
    python scripts/run_inference.py --image photo.jpg
    python scripts/run_inference.py --image photo.jpg --config config/shufflenetv2.yaml
    python scripts/run_inference.py --help
"""

import argparse
import logging
import sys
from pathlib import Path

import cv2
import numpy as np
import yaml

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.net.net_config import NetConfig
from src.preprocessing.image_processor import ImageProcessor
from src.pipeline import InferencePipeline

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def load_labels(labels_path: str) -> list:
    """Load class labels from a text file (one label per line)."""
    with open(labels_path) as f:
        return [line.strip() for line in f if line.strip()]


def build_pipeline_from_config(config_path: str) -> dict:
    """Parse a YAML config file into pipeline components."""
    with open(config_path) as f:
        cfg = yaml.safe_load(f)

    net_cfg = cfg.get("net", {})
    model_cfg = cfg.get("model", {})
    pre_cfg = cfg.get("preprocessing", {})
    inf_cfg = cfg.get("inference", {})
    post_cfg = cfg.get("postprocessing", {})

    net_config = NetConfig(
        num_threads=net_cfg.get("num_threads"),
        use_vulkan_compute=net_cfg.get("use_vulkan_compute", False),
        lightmode=net_cfg.get("lightmode", True),
        use_fp16_storage=net_cfg.get("use_fp16_storage", True),
        use_packing_layout=net_cfg.get("use_packing_layout", True),
        use_int8_inference=net_cfg.get("use_int8_inference", True),
    )

    image_processor = ImageProcessor(
        target_width=pre_cfg.get("target_width", 224),
        target_height=pre_cfg.get("target_height", 224),
        mean_vals=pre_cfg.get("mean_vals"),
        norm_vals=pre_cfg.get("norm_vals"),
        pixel_type=pre_cfg.get("pixel_type", 2),
    )

    pipeline = InferencePipeline(
        param_path=model_cfg["param_path"],
        bin_path=model_cfg["bin_path"],
        input_name=inf_cfg.get("input_name", "data"),
        output_name=inf_cfg.get("output_name", "prob"),
        net_config=net_config,
        image_processor=image_processor,
    )

    return {
        "pipeline": pipeline,
        "top_k": post_cfg.get("top_k", 5),
        "apply_softmax": post_cfg.get("apply_softmax", False),
        "labels_file": post_cfg.get("labels_file"),
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--image", required=True, help="Path to the input image file."
    )
    parser.add_argument(
        "--config",
        default="config/default.yaml",
        help="Path to the YAML configuration file (default: config/default.yaml).",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=None,
        help="Override: number of top results to display.",
    )
    parser.add_argument(
        "--labels",
        default=None,
        help="Override: path to labels.txt file.",
    )
    parser.add_argument(
        "--verbose", "-v", action="store_true", help="Enable debug logging."
    )
    args = parser.parse_args()

    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    # Load config
    logger.info("Loading config: %s", args.config)
    components = build_pipeline_from_config(args.config)
    pipeline = components["pipeline"]
    top_k = args.top_k or components["top_k"]
    apply_softmax = components["apply_softmax"]
    labels_file = args.labels or components["labels_file"]

    # Load labels if provided
    labels = None
    if labels_file:
        labels = load_labels(labels_file)
        logger.info("Loaded %d class labels", len(labels))

    # Load image
    logger.info("Reading image: %s", args.image)
    image = cv2.imread(args.image)
    if image is None:
        logger.error("Failed to read image: %s", args.image)
        return 1

    # Run pipeline
    pipeline.load()
    results = pipeline.classify(
        image, k=top_k, labels=labels, apply_softmax=apply_softmax
    )

    # Print results
    print(f"\nTop-{top_k} predictions:")
    print("-" * 40)
    for rank, (idx, score, label) in enumerate(results, 1):
        print(f"  {rank}. [{idx:4d}] {label:20s} {score:.6f}")

    logger.info("Done.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

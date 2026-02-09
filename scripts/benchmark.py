#!/usr/bin/env python3
"""
Benchmark inference latency for an ncnn model.

Runs inference repeatedly on a synthetic input and reports timing
statistics (mean, median, min, max, std).

Usage:
    python scripts/benchmark.py --config config/default.yaml --iterations 100
"""

import argparse
import logging
import sys
import time
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.net.net_config import NetConfig
from src.preprocessing.image_processor import ImageProcessor
from src.pipeline import InferencePipeline

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--config",
        default="config/default.yaml",
        help="YAML config file path.",
    )
    parser.add_argument(
        "--iterations", "-n", type=int, default=50, help="Number of iterations."
    )
    parser.add_argument(
        "--warmup", type=int, default=5, help="Warmup iterations (not timed)."
    )
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    pre_cfg = cfg.get("preprocessing", {})
    w = pre_cfg.get("target_width", 224)
    h = pre_cfg.get("target_height", 224)

    # Build pipeline from config (reuse the same logic as run_inference)
    from scripts.run_inference import build_pipeline_from_config

    components = build_pipeline_from_config(args.config)
    pipeline = components["pipeline"]
    pipeline.load()

    # Create synthetic image
    dummy_image = np.random.randint(0, 256, (h, w, 3), dtype=np.uint8)

    # Warmup
    logger.info("Warming up (%d iterations)...", args.warmup)
    for _ in range(args.warmup):
        pipeline.infer(dummy_image)

    # Benchmark
    logger.info("Benchmarking (%d iterations)...", args.iterations)
    timings = []
    for i in range(args.iterations):
        start = time.perf_counter()
        pipeline.infer(dummy_image)
        elapsed_ms = (time.perf_counter() - start) * 1000
        timings.append(elapsed_ms)

    timings = np.array(timings)
    print(f"\nBenchmark Results ({args.iterations} iterations):")
    print("-" * 40)
    print(f"  Mean:   {timings.mean():.2f} ms")
    print(f"  Median: {np.median(timings):.2f} ms")
    print(f"  Min:    {timings.min():.2f} ms")
    print(f"  Max:    {timings.max():.2f} ms")
    print(f"  Std:    {timings.std():.2f} ms")
    print(f"  FPS:    {1000.0 / timings.mean():.1f}")

    return 0


if __name__ == "__main__":
    sys.exit(main())

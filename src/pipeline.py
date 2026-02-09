"""
End-to-end inference pipeline orchestrator.

Ties together all 5 steps of the ncnn Model Inference Pipeline:
  1. Configure Net Object
  2. Load Model Files
  3. Prepare Input Data
  4. Run Inference via Extractor
  5. Read and Post-process Output
"""

import logging
from typing import Dict, List, Optional, Tuple

import ncnn
import numpy as np

from src.net.net_config import NetConfig
from src.net.model_loader import ModelLoader
from src.preprocessing.image_processor import ImageProcessor
from src.inference.extractor_runner import ExtractorRunner
from src.postprocessing.output_parser import (
    parse_classification_scores,
    softmax,
    top_k,
)

logger = logging.getLogger(__name__)


class InferencePipeline:
    """Complete ncnn inference pipeline from model loading to postprocessing.

    Encapsulates the 5-step ncnn workflow so that callers only need to
    provide an image and receive structured results.

    Args:
        param_path: Path to the .param model file.
        bin_path: Path to the .bin weight file.
        input_name: Blob name for the model input (from .param file).
        output_name: Blob name for the model output (from .param file).
        net_config: Optional NetConfig for runtime options. Uses defaults
            if not provided.
        image_processor: Optional ImageProcessor for preprocessing config.
            Uses defaults if not provided.

    Example:
        >>> pipeline = InferencePipeline(
        ...     param_path="models/squeezenet_v1.1.param",
        ...     bin_path="models/squeezenet_v1.1.bin",
        ...     input_name="data",
        ...     output_name="prob",
        ...     image_processor=ImageProcessor(
        ...         target_width=227, target_height=227,
        ...         mean_vals=[104.0, 117.0, 123.0],
        ...     ),
        ... )
        >>> pipeline.load()
        >>> results = pipeline.classify(image, k=5)
    """

    def __init__(
        self,
        param_path: str,
        bin_path: str,
        input_name: str = "data",
        output_name: str = "prob",
        net_config: Optional[NetConfig] = None,
        image_processor: Optional[ImageProcessor] = None,
    ) -> None:
        self.net_config = net_config or NetConfig()
        self.image_processor = image_processor or ImageProcessor()
        self.model_loader = ModelLoader(param_path, bin_path)
        self.input_name = input_name
        self.output_name = output_name
        self._net: Optional[ncnn.Net] = None
        self._runner: Optional[ExtractorRunner] = None

    def load(self) -> None:
        """Execute Steps 1-2: configure Net and load model files."""
        logger.info("Step 1: Configuring Net object...")
        self._net = self.net_config.create_net()

        logger.info("Step 2: Loading model files...")
        self.model_loader.load(self._net)

        self._runner = ExtractorRunner(
            self._net,
            input_names=[self.input_name],
            output_names=[self.output_name],
        )
        logger.info("Pipeline ready for inference")

    def infer(self, image: np.ndarray) -> ncnn.Mat:
        """Execute Steps 3-4: preprocess image and run inference.

        Args:
            image: Input image as numpy array (H, W, C), uint8.

        Returns:
            Raw output ncnn.Mat from the model.

        Raises:
            RuntimeError: If pipeline has not been loaded.
        """
        if self._runner is None:
            raise RuntimeError("Call load() before running inference")

        logger.info("Step 3: Preparing input data...")
        mat = self.image_processor.process(image)

        logger.info("Step 4: Running inference...")
        outputs = self._runner.run({self.input_name: mat})
        return outputs[self.output_name]

    def classify(
        self,
        image: np.ndarray,
        k: int = 5,
        labels: Optional[List[str]] = None,
        apply_softmax: bool = False,
    ) -> List[Tuple[int, float, str]]:
        """Run the full 5-step pipeline for image classification.

        Args:
            image: Input image as numpy array (H, W, C), uint8.
            k: Number of top results to return.
            labels: Optional list of class names for human-readable output.
            apply_softmax: Whether to apply softmax to raw scores.

        Returns:
            List of (class_index, score, label) tuples, sorted by
            descending score.
        """
        out_mat = self.infer(image)

        logger.info("Step 5: Post-processing output...")
        scores = parse_classification_scores(out_mat)

        if apply_softmax:
            scores = softmax(scores)

        return top_k(scores, k=k, labels=labels)

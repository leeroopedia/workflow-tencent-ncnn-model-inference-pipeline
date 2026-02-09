"""
Step 4: Run Inference via Extractor.

Creates an Extractor from the Net, feeds input tensors to named input
blobs, and extracts output tensors from named output blobs. The actual
neural network forward pass is triggered lazily when extract() is called.
"""

import logging
from typing import Dict, List, Optional, Tuple, Union

import ncnn

logger = logging.getLogger(__name__)


class ExtractorRunner:
    """Runs inference through ncnn's Extractor interface.

    Each call to run() creates a fresh Extractor instance (they are
    single-use per the ncnn API contract).

    Args:
        net: A loaded ncnn.Net instance (model already loaded).
        input_names: List of input blob names from the .param file
            (e.g., ["data"] or ["in0"]).
        output_names: List of output blob names to extract
            (e.g., ["prob"] or ["out0"]).

    Example:
        >>> runner = ExtractorRunner(net, input_names=["data"],
        ...                          output_names=["prob"])
        >>> outputs = runner.run({"data": preprocessed_mat})
        >>> prob_mat = outputs["prob"]
    """

    def __init__(
        self,
        net: ncnn.Net,
        input_names: List[str],
        output_names: List[str],
    ) -> None:
        self.net = net
        self.input_names = input_names
        self.output_names = output_names

    def run(self, inputs: Dict[str, ncnn.Mat]) -> Dict[str, ncnn.Mat]:
        """Execute inference and return output blobs.

        Args:
            inputs: Mapping of input blob names to preprocessed ncnn.Mat
                tensors. Keys must match self.input_names.

        Returns:
            Mapping of output blob names to result ncnn.Mat tensors.

        Raises:
            ValueError: If an input name is not recognized.
            RuntimeError: If extraction fails.
        """
        ex = self.net.create_extractor()

        # Feed inputs
        for name in self.input_names:
            if name not in inputs:
                raise ValueError(
                    f"Missing input '{name}'. Expected: {self.input_names}"
                )
            logger.debug("Setting input blob: %s", name)
            ex.input(name, inputs[name])

        # Extract outputs (triggers lazy forward pass)
        results: Dict[str, ncnn.Mat] = {}
        for name in self.output_names:
            logger.debug("Extracting output blob: %s", name)
            ret, mat = ex.extract(name)
            if ret != 0:
                raise RuntimeError(
                    f"Failed to extract blob '{name}' (code={ret}). "
                    "Check that the blob name exists in the .param file."
                )
            results[name] = mat

        logger.info(
            "Inference complete: %d input(s) -> %d output(s)",
            len(inputs),
            len(results),
        )
        return results

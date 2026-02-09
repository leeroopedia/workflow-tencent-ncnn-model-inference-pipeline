"""
Step 2: Load Model Files.

Loads the .param (graph definition) and .bin (weight data) files into
an ncnn.Net instance. The param file must always be loaded before the
bin file, as it defines the graph structure that weights populate.
"""

import logging
from pathlib import Path

import ncnn

logger = logging.getLogger(__name__)


class ModelLoader:
    """Loads ncnn model files (.param + .bin) into a Net instance.

    Args:
        param_path: Path to the .param file (network graph definition).
        bin_path: Path to the .bin file (binary weight data).

    Raises:
        FileNotFoundError: If either model file does not exist.
        RuntimeError: If loading fails (e.g., corrupted file).

    Example:
        >>> loader = ModelLoader("models/squeezenet_v1.1.param",
        ...                      "models/squeezenet_v1.1.bin")
        >>> loader.load(net)
    """

    def __init__(self, param_path: str, bin_path: str) -> None:
        self.param_path = Path(param_path)
        self.bin_path = Path(bin_path)

    def validate_paths(self) -> None:
        """Check that model files exist on disk."""
        if not self.param_path.exists():
            raise FileNotFoundError(f"Param file not found: {self.param_path}")
        if not self.bin_path.exists():
            raise FileNotFoundError(f"Bin file not found: {self.bin_path}")

    def load(self, net: ncnn.Net) -> None:
        """Load param and bin files into the given Net.

        Args:
            net: A configured ncnn.Net instance (from NetConfig.create_net).

        Raises:
            FileNotFoundError: If model files do not exist.
            RuntimeError: If ncnn returns a non-zero load status.
        """
        self.validate_paths()

        logger.info("Loading param: %s", self.param_path)
        ret = net.load_param(str(self.param_path))
        if ret != 0:
            raise RuntimeError(
                f"Failed to load param file: {self.param_path} (code={ret})"
            )

        logger.info("Loading model: %s", self.bin_path)
        ret = net.load_model(str(self.bin_path))
        if ret != 0:
            raise RuntimeError(
                f"Failed to load model file: {self.bin_path} (code={ret})"
            )

        logger.info("Model loaded successfully")

"""
Step 1: Configure the Net Object.

Creates and configures an ncnn.Net instance with runtime options such as
thread count, Vulkan GPU compute, light mode, and numerical precision.
"""

import logging
from dataclasses import dataclass, field
from typing import Optional

import ncnn

logger = logging.getLogger(__name__)


@dataclass
class NetConfig:
    """Configuration for an ncnn Net object.

    Mirrors ncnn::Option fields. All settings should be applied before
    loading model files.

    Args:
        num_threads: Number of CPU threads for inference. Defaults to
            the number of physical cores detected by ncnn.
        use_vulkan_compute: Enable Vulkan GPU acceleration. Requires
            ncnn built with Vulkan support and a compatible GPU.
        lightmode: Recycle intermediate blob memory after extraction.
            Reduces peak memory but prevents re-extracting the same blob.
        use_fp16_storage: Store intermediate tensors in FP16 on supported
            ARM/RISC-V hardware. Reduces memory bandwidth.
        use_packing_layout: Use SIMD-friendly packed memory layout.
            Improves performance on ARM/x86 with NEON/SSE.
        use_int8_inference: Allow INT8 inference path for quantized models.
    """

    num_threads: Optional[int] = None
    use_vulkan_compute: bool = False
    lightmode: bool = True
    use_fp16_storage: bool = True
    use_packing_layout: bool = True
    use_int8_inference: bool = True

    def create_net(self) -> ncnn.Net:
        """Create and configure an ncnn.Net instance.

        Returns:
            A configured ncnn.Net ready for model loading.

        Example:
            >>> config = NetConfig(num_threads=4, use_vulkan_compute=False)
            >>> net = config.create_net()
        """
        net = ncnn.Net()

        if self.num_threads is not None:
            net.opt.num_threads = self.num_threads
            logger.info("Set num_threads=%d", self.num_threads)

        net.opt.use_vulkan_compute = self.use_vulkan_compute
        if self.use_vulkan_compute:
            logger.info("Vulkan GPU compute enabled")

        net.opt.lightmode = self.lightmode
        net.opt.use_fp16_storage = self.use_fp16_storage
        net.opt.use_packing_layout = self.use_packing_layout
        net.opt.use_int8_inference = self.use_int8_inference

        logger.info(
            "Net configured: lightmode=%s, fp16_storage=%s, packing=%s, int8=%s",
            self.lightmode,
            self.use_fp16_storage,
            self.use_packing_layout,
            self.use_int8_inference,
        )

        return net

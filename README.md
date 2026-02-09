# ncnn Model Inference Pipeline

> A Python wrapper for Tencent ncnn's 5-step neural network inference pipeline: configure, load, preprocess, infer, and postprocess.

## Overview

### What is this?

This project provides a clean, modular Python interface for running neural network inference using [Tencent ncnn](https://github.com/Tencent/ncnn), a high-performance inference framework optimized for mobile and edge devices. It wraps ncnn's C++ inference pipeline into composable Python components that handle the complete flow from raw image input to classified output.

### Why use this?

ncnn is one of the fastest inference frameworks for ARM devices and supports x86/Vulkan GPU as well, but its Python API requires understanding a specific 5-step sequence with careful parameter matching. This project encapsulates that sequence into a config-driven pipeline so you can run inference with a single command and swap models by editing a YAML file.

### When to use this?

Use this when you have an ncnn model file pair (`.param` + `.bin`) and need to:

- Run image classification inference from Python
- Benchmark model latency on your hardware
- Prototype an inference pipeline before porting to C++

**Example use cases:**

- Classify images using SqueezeNet, MobileNet, ShuffleNet, or other ncnn models
- Benchmark inference speed on edge devices (Raspberry Pi, Jetson, phones)
- Integrate ncnn inference into a larger Python application

---

## Quick Start

### Prerequisites

- Python 3.8+
- pip

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-tencent-ncnn-model-inference-pipeline.git
cd workflow-tencent-ncnn-model-inference-pipeline
pip install -r requirements.txt
```

### Download Example Models

```bash
python scripts/download_models.py
```

This downloads SqueezeNet v1.1 `.param` and `.bin` files into `models/`.

### Basic Usage

```bash
python scripts/run_inference.py --image path/to/photo.jpg
```

Use a different model configuration:

```bash
python scripts/run_inference.py --image photo.jpg --config config/shufflenetv2.yaml
```

---

## Project Structure

```
workflow-tencent-ncnn-model-inference-pipeline/
├── README.md
├── requirements.txt
├── .gitignore
├── config/
│   ├── default.yaml             # SqueezeNet v1.1 config
│   └── shufflenetv2.yaml        # ShuffleNetV2 config
├── src/
│   ├── __init__.py
│   ├── pipeline.py              # End-to-end pipeline orchestrator
│   ├── net/
│   │   ├── __init__.py
│   │   ├── net_config.py        # Step 1: Configure Net object
│   │   └── model_loader.py      # Step 2: Load .param + .bin files
│   ├── preprocessing/
│   │   ├── __init__.py
│   │   └── image_processor.py   # Step 3: Resize, convert, normalize
│   ├── inference/
│   │   ├── __init__.py
│   │   └── extractor_runner.py  # Step 4: Feed blobs and extract output
│   └── postprocessing/
│       ├── __init__.py
│       └── output_parser.py     # Step 5: Softmax, top-K, score parsing
├── scripts/
│   ├── run_inference.py         # Main entry point
│   ├── download_models.py       # Download example models
│   └── benchmark.py             # Latency benchmarking
├── tests/
│   ├── test_postprocessing.py
│   ├── test_net_config.py
│   └── test_model_loader.py
├── models/                      # Model files (gitignored, download via script)
└── examples/                    # Space for custom examples
```

**Why this structure?** The code is organized by pipeline step, mirroring ncnn's own 5-step inference workflow. Each step (configure, load, preprocess, infer, postprocess) lives in its own module, making it straightforward to customize any single stage without touching the others. Configuration is separated into YAML files so you can support multiple models without code changes.

---

## Configuration

All pipeline settings live in YAML config files under `config/`. Each config covers all 5 pipeline steps.

### Key Parameters

| Section | Parameter | Description | Default |
|---------|-----------|-------------|---------|
| `net` | `num_threads` | CPU threads for inference | `4` |
| `net` | `use_vulkan_compute` | Enable Vulkan GPU | `false` |
| `net` | `lightmode` | Recycle intermediate blob memory | `true` |
| `model` | `param_path` | Path to `.param` file | - |
| `model` | `bin_path` | Path to `.bin` file | - |
| `preprocessing` | `target_width` | Resize width | `227` |
| `preprocessing` | `target_height` | Resize height | `227` |
| `preprocessing` | `mean_vals` | Per-channel mean subtraction | model-specific |
| `preprocessing` | `norm_vals` | Per-channel normalization | model-specific |
| `preprocessing` | `pixel_type` | Pixel format (1=RGB, 2=BGR, 4=GRAY) | `2` |
| `inference` | `input_name` | Input blob name from `.param` | `"data"` |
| `inference` | `output_name` | Output blob name from `.param` | `"prob"` |
| `postprocessing` | `top_k` | Number of top results | `5` |
| `postprocessing` | `apply_softmax` | Apply softmax to raw logits | `false` |
| `postprocessing` | `labels_file` | Path to class labels text file | `null` |

### Adding a New Model

1. Place your `.param` and `.bin` files in `models/`
2. Copy `config/default.yaml` and adjust:
   - `model.param_path` and `model.bin_path` to your files
   - `preprocessing.*` to match your model's training preprocessing
   - `inference.input_name` and `output_name` to match blob names in `.param`
3. Run: `python scripts/run_inference.py --image photo.jpg --config config/your_model.yaml`

---

## Detailed Usage

### Step-by-Step Guide

The pipeline follows ncnn's 5-step inference workflow:

**Step 1 - Configure Net:** Create an `ncnn.Net` with runtime options (threads, GPU, precision).

**Step 2 - Load Model:** Read the `.param` graph definition and `.bin` weights into the Net. Param must be loaded before bin.

**Step 3 - Prepare Input:** Convert raw image pixels to `ncnn.Mat` via `from_pixels_resize` (handles color conversion + bilinear resize), then apply mean subtraction and normalization.

**Step 4 - Run Inference:** Create an `Extractor`, feed the preprocessed Mat to the input blob, and extract the output blob. The forward pass executes lazily on `extract()`.

**Step 5 - Postprocess:** Read raw float scores from the output Mat, optionally apply softmax, and sort for top-K results.

### Python API

```python
from src.pipeline import InferencePipeline
from src.net.net_config import NetConfig
from src.preprocessing.image_processor import ImageProcessor
import cv2

pipeline = InferencePipeline(
    param_path="models/squeezenet_v1.1.param",
    bin_path="models/squeezenet_v1.1.bin",
    input_name="data",
    output_name="prob",
    net_config=NetConfig(num_threads=4),
    image_processor=ImageProcessor(
        target_width=227,
        target_height=227,
        mean_vals=[104.0, 117.0, 123.0],
    ),
)

pipeline.load()
image = cv2.imread("photo.jpg")
results = pipeline.classify(image, k=5)

for idx, score, label in results:
    print(f"{idx}: {score:.4f}")
```

### Benchmarking

```bash
python scripts/benchmark.py --config config/default.yaml --iterations 100
```

### Advanced Options

```bash
# Verbose logging (shows each pipeline step)
python scripts/run_inference.py --image photo.jpg -v

# Override top-K from command line
python scripts/run_inference.py --image photo.jpg --top-k 10

# Use custom labels file
python scripts/run_inference.py --image photo.jpg --labels synset_words.txt
```

---

## Development

### Running Tests

```bash
pytest tests/ -v
```

### Code Style

This project follows PEP 8 conventions with type hints on all public function signatures.

---

## The 5-Step ncnn Inference Pipeline

This diagram shows the flow implemented by this project:

```
┌──────────────────────┐
│ 1. Configure Net     │  NetConfig → ncnn.Net with runtime options
│    (net_config.py)   │  (threads, Vulkan, lightmode, precision)
└──────────┬───────────┘
           │
┌──────────▼───────────┐
│ 2. Load Model Files  │  ModelLoader → load .param then .bin
│    (model_loader.py) │  (graph topology + binary weights)
└──────────┬───────────┘
           │
┌──────────▼───────────┐
│ 3. Prepare Input     │  ImageProcessor → from_pixels_resize +
│    (image_proc.py)   │  substract_mean_normalize
└──────────┬───────────┘
           │
┌──────────▼───────────┐
│ 4. Run Inference     │  ExtractorRunner → create_extractor,
│    (extractor.py)    │  input(), extract() (lazy forward)
└──────────┬───────────┘
           │
┌──────────▼───────────┐
│ 5. Postprocess       │  output_parser → softmax, top-K,
│    (output_parser.py)│  classification scores
└──────────────────────┘
```

---

## References

- [Tencent ncnn](https://github.com/Tencent/ncnn) - Original C++ framework
- [ncnn Wiki](https://github.com/Tencent/ncnn/wiki) - Official documentation
- [ncnn Python API](https://pypi.org/project/ncnn/) - Python bindings on PyPI
- [AlexNet Tutorial](https://github.com/Tencent/ncnn/wiki/use-ncnn-with-alexnet) - Step-by-step inference guide

---

## License

BSD 3-Clause License. See the [Tencent ncnn license](https://github.com/Tencent/ncnn/blob/master/LICENSE.txt) for the underlying framework.

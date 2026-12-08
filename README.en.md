# Trademark Intelligence Lab

[한국어](README.md) · **English**

Vendor-neutral local ML repository (**AMD ROCm / NVIDIA CUDA / CPU**) for trademark and design retrieval, open-set real-photo logo detection, cross-script phonetic matching, **NCL 13-2026** goods classification, and Article 33 distinctiveness screening. Built exclusively on commercial-safe **Apache-2.0 / MIT** models and libraries.

## Setup

Use Python 3.12 with PyTorch and torchvision for your device (CUDA, ROCm, or CPU). Install the project dependencies with `python -m pip install -r requirements-ml.txt`. Store local checkpoints in `.lab/models` and the base model cache in `.lab/hf-cache`. Set `HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1` for offline runs after populating the cache.

## Compare two local images

```powershell
python -m ml.retrieval.compare_pair query.png reference.png --lora-dir .lab/models/trademark-lora-v4
```

The command outputs the checkpoint version, embedding dimension, and cosine similarity.

## Verify and benchmark

```powershell
python -m tests.test_architecture
python -m ml.retrieval.evaluate --models trademark-lora --lora-dir .lab/models/trademark-lora-v4 --output .lab/retrieval-v4.json
python -m ml.pipeline.benchmark_comprehensive --lora-dir .lab/models/trademark-lora-v4 --output .lab/comprehensive-v4.json
```

See the [Korean README](README.md) for the full module list, [model benchmark report](docs/MODEL_BENCHMARK_REPORT.md) for v2–v4 metrics and production caveats, [data guide](data/README.md) for dataset manifest and NCL 13-2026 taxonomy details, and [licenses & compliance guide](docs/LICENSES_AND_COMPLIANCE.md) / [third-party notices](docs/THIRD_PARTY_NOTICES.md) for commercial licensing terms.

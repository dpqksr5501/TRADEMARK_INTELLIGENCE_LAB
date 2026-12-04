# Trademark Intelligence Lab

[한국어](README.md) · **English**

An independent learning project for building trademark ingestion, retrieval, and review workflows, and comparing design choices with reproducible experiments. The Windows-first lab uses Nginx to provide a single browser address for the source and target PHP deployments. The existing PHP session authorizes `GET /api/trademarks` when that endpoint is routed to FastAPI.

The optional workspace supports name, image, region, wordmark and symbol, and component-layout search. It can import approved publication files, compare new images with registered watch targets, and surface review alerts.

## Project notes

- [v2 Model Architecture & Benchmark Report](docs/MODEL_BENCHMARK_REPORT.md) summarizes the refactor from frozen 384d CPU-only search to vendor-neutral LoRA metric learning (`R@1 26.9% → 92.9%`), multilingual SigLIP 2 conceptual search, Vienna 16-class NMS-free DETR, and Faiss HNSW/IVF-SQ8 benchmarks (100K–500K vectors).
- [Licenses & Commercial Compliance](docs/LICENSES_AND_COMPLIANCE.md) documents Apache-2.0/MIT model choices, copyright vs. trademark notices, and NVIDIA CUDA / AMD ROCm / CPU setup.
- [Reproducible Brand DB (`data/`)](data/README.md) provides pinned manifests and lightweight SQLite seeding for one-command reproduction on any workstation.
- [Project context and learning goals](docs/PROJECT_CONTEXT.md) outlines the multi-jurisdiction publication, retrieval, monitoring, and review workflow and its implementation status.
- [Engineering log](docs/ENGINEERING_LOG.md) records the alternatives tested, the trade-offs of the selected approaches, observed failures, and the remaining validation work.
- [Project handoff](docs/HANDOFF.md) points to the current runtime, local model setup, and evidence for resuming the work. The detailed notes are in Korean.

## Quick start

Install PHP CLI with the matching MongoDB extension, MongoDB Community, Nginx, Git, and Python. The basic PHP migration exercise uses Python 3.10 or newer. Use Python 3.12 or newer for the workspace and a Nginx build with `http_auth_request_module`. The Windows integration tests used Python 3.14. [Downloads and exact tested versions](README.md#준비)

```powershell
git clone https://github.com/dpqksr5501/TRADEMARK_INTELLIGENCE_LAB.git
cd TRADEMARK_INTELLIGENCE_LAB
python .\scripts\lab.py run
```

Open [the local site](http://127.0.0.1:18080/) and use the login password from the file printed by the launcher. Register a sample trademark, then try `deploy-target`, `switch`, and `rollback` at the `lab>` prompt. Refresh the browser at the same address after each switch. Use `quit` to stop the local processes.

For portable Windows executables, supply `--php`, `--php-extension`, `--mongod`, and `--nginx` as needed. The launcher binds the services to loopback and stores local state in `.lab/` by default. The PHP development server and local MongoDB configuration are intended for a local lab with synthetic or approved data.

## Switch the read endpoint

```powershell
python -m venv .lab\read-venv
$python = '.\.lab\read-venv\Scripts\python.exe'
& $python -m pip install -r requirements-read-api.txt
& $python .\scripts\lab.py run --with-read-api
```

`switch-read` routes authenticated `GET /api/trademarks` requests to FastAPI. `rollback-read` returns that route to PHP. PHP handles login, registration, and the session check throughout the exercise. The launcher keeps the same gateway URL during both switches.

## Search and review workspace

```powershell
& $python -m pip install -r requirements-lab.txt
& $python .\scripts\lab.py run --with-lab
```

- **Trademark Search** queries the registry by name, image, or saved component layout. Select a region when the distinguishing detail occupies only part of the image.
- **Shape Analysis** proposes names, boxes, and outlines for six geometric shapes in single-ink artwork. Overlapping outlines can be uncertain. **Photo Analysis** uses an optional detector for everyday categories such as people and vehicles.
- **Editor** stores human-confirmed regions and names with a revision check. **Review** shows cursors, presence, notes, and import alerts.

The workspace interface is in Korean. Name search, hashing, and geometric shape analysis run without model checkpoints. The optional CPU models are DINOv2-S for visual retrieval, PP-OCRv5 for wordmark recognition and symbol extraction, and RF-DETR for photo detection. [Pinned checkpoints and setup](docs/HANDOFF.md#선택-모델-준비) · [Workspace and architecture details](README.md#상표-검색과-검토-워크스페이스)

## Import approved files and watch images

An import manifest lists local PNG, JPEG, or WebP files under its own directory. Provide a `code` for manual records or a `source` with `office`, `application`, `publication`, and `url` for publication records. Application numbers are strings so leading zeros are preserved. The URL is provenance metadata. Each office has its own application-number namespace.

```powershell
$model = '.\.lab\models\dinov2-small'
& $python -m read_api.fixtures .lab\fixtures
& $python -m read_api.jobs --model-dir $model enqueue .lab\fixtures\manifest.json
& $python -m read_api.jobs --model-dir $model worker
& $python -m read_api.jobs --model-dir $model watch-image SYN-01 --min-score 0.90
```

Subsequent imports check new images against the registered watch targets using stored descriptors. Use `--mode whole-symbol` for whole-image and symbol comparison after preparing the OCR checkpoints and indexing the watch target with them. Supply `--wordmark-model-dir .lab\models` to the worker in this mode. The score in the example is for the lab. Calibrate the alert threshold on relevant positives and negatives before using it for review.

Import progress resumes after the worker lease expires. Image alerts are deduplicated by the image pair, model version, and comparison mode. The job record reports comparisons that were unavailable because compatible vectors were missing. [Publication-source design and the public logo comparison](docs/SEARCH_RESEARCH.md#공보-수집과-이미지-감시)

## Verify locally

```powershell
python .\scripts\lab.py verify
& $python .\scripts\lab.py verify-read
& $python -m pip install playwright==1.65.3
& $python .\scripts\lab.py verify-lab --model-dir $model --browser 'C:\Program Files\Google\Chrome\Application\chrome.exe'
```

Add `--wordmark-model-dir .lab\models` to `verify-lab` to exercise OCR and the whole-symbol watch. These tests use isolated local data and cover server rollout and rollback, the authorized read API, search, import recovery, image watch notifications, and browser regression checks. [Verification record](docs/VERIFICATION.md)

The public logo pilot detected 20 of 24 symbol-only variants at a score of 0.90 using whole-image and symbol comparison, compared with 0 of 24 from whole-image scores alone. On the overlap benchmark, the current detector identified and localized 39 of 108 Lucide objects and 46 of 108 Ionicons objects. The 90% multi-object goal remains open. Real trademark data and approved feeds are needed to validate operational thresholds and live ingestion. [Model comparison](docs/MODULE_COMPARISON.md) · [Search experiments](docs/SEARCH_RESEARCH.md)

## License

The code is [MIT-licensed](LICENSE). The sample photo and the report illustration use their respective third-party terms. [Asset credits and notices](docs/THIRD_PARTY_NOTICES.md)

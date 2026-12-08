# 라이선스·상표권 고지 및 상용 도입 컴플라이언스 가이드

본 문서는 Trademark Intelligence Lab의 모델, 라이브러리, 데이터셋의 라이선스와 **법률사무소/기업 상용 도입 시 반드시 준수해야 할 권리·보안 기준**을 정리합니다. 모든 채택 자산은 코드([ml/licenses.py](../ml/licenses.py))에서도 중앙 관리되며, 허가되지 않은 모델은 `require_commercial_safe()`가 실행 시 차단합니다.

---

## 1. AI 모델 & 엔진 라이선스 매트릭스

| 모델 / 엔진 | 용도 | 라이선스 | 상용 도입 | 주의사항 및 도입 가이드 |
|---|---|---|---|---|
| **DINOv2-Base with Registers** (`facebook/dinov2-with-registers-base`) | 주력 LoRA v4 (`512d`) 시각 검색 + 패치 재정렬 백본 | **Apache-2.0** | 가능 (안전) | 원 저작권 및 Apache-2.0 고지 유지 (`trust_remote_code=False`) |
| **DINOv2-Small** (`facebook/dinov2-small`) | 기존 `384d` 시각 검색 베이스라인 | **Apache-2.0** | 가능 (안전) | 비교 기준선용 (현역은 Base-reg + LoRA v4) |
| **SigLIP 2 Base** (`google/siglip2-base-patch16-224`) | 다국어 텍스트↔이미지 관념 검색 (`768d`) | **Apache-2.0** | 가능 (안전) | 한·영·베트남어 등 비문자 심벌 관념 검색에 상용 안전 |
| **GroundingDINO-tiny** (`IDEA-Research/grounding-dino-tiny`) | 실사 사진 내 로고·엠블럼·간판 Zero-Shot 검출 (`OpenLogoGate`) | **Apache-2.0** | 가능 (안전) | Transformers 공식 내장(`trust_remote_code=False`). *참고: `Florence-2`는 `trust_remote_code=True` 원격 코드 실행 요구로 보안상 제외* |
| **OWLv2** (`google/owlv2-base-patch16-ensemble`) | 대안 Zero-Shot 로고/객체 검출기 | **Apache-2.0** | 가능 (안전) | Transformers 공식 내장(`trust_remote_code=False`) |
| **multilingual-e5-small** (`intfloat/multilingual-e5-small`) | 문자 간 다국어 관념 검색 & **NCL 13-2026 지정상품 추천** (`384d`, 118M) | **MIT** | 가능 (안전) | CPU·저사양 서버에서도 고속 동작 |
| **BGE-M3** (`BAAI/bge-m3`) | 고성능 다국어 텍스트 임베딩 (`1024d`, 568M, 선택 확장) | **MIT** | 가능 (안전) | 16GB+ 기업용 GPU 서버 권장 |
| **RT-DETR v2 R50vd** (`PekingU/rtdetr_v2_r50vd`) | 현역 WIPO 비엔나 16종 NMS-free 다중·겹침 객체 탐지 | **Apache-2.0** | 가능 (안전) | AGPL-3.0인 Ultralytics YOLO 계열의 상용 안전 대안 |
| **D-FINE Medium** (`ustc-community/dfine-medium-obj2coco`) | 차세대 NMS-free DETR (대량 실공보 데이터 확보 시 확장 옵션) | **Apache-2.0** | 가능 (안전) | 소규모(540장)에서는 RT-DETR v2 채택, 대규모 공보 학습 시 전환 가능 |
| **RF-DETR Small / Seg Small** | 실사진 COCO 탐지·인스턴스 분할 (선택 옵션) | **Apache-2.0** | 가능 (안전) | 일부 별도 크기 가중치 약관 확인 필요 |
| **Qwen2.5-VL-7B / Qwen3-VL-8B-Instruct** | 오프라인 VLM Teacher(자동 라벨링) · 곡선 문자 OCR · 심사 요약 | **Apache-2.0** | 가능 (안전) | **주의**: `Qwen2.5-VL-3B`는 Qwen Research License이므로 코드에서 자동 차단 (`7B/8B` Apache-2.0만 허용) |
| **BiRefNet** (`ZhengPeng7/BiRefNet`) | 실사 제품 외관 배경 제거 (선택 확장) | **MIT** | 가능 (안전) | *참고: `RMBG-2.0`은 CC-BY-NC 비상용 제한으로 제외* |
| **PP-OCRv5 Mobile** | 워드마크 문자 탐지·인식 (선택 실험) | **Apache-2.0** | 가능 (안전) | 언어별 체크포인트 추가 시 라이선스 개별 확인 |
| **Faiss** (`facebookresearch/faiss`) | 대규모 상표 벡터 고속 검색 (`HNSW32` / `IVF-SQ8`) | **MIT** | 가능 (안전) | 10만~50만+ 건 수 ms 이내 검색 |
| **DINOv3 / SAM 3** *(미채택)* | 차세대 비전 백본/분할 | **Meta 커스텀** | 조건부 검토 필요 | 상용 도입 전 Meta 약관 법무 검토 필요로 기본 파이프라인에서 제외 |
| **Ultralytics YOLO / VERTAG / FADE** *(미채택)* | 객체 탐지 / 일치 영역 시각화 | **AGPL-3.0 / CC BY-NC** | **상용 제한·불가** | 소스 공개 의무 및 비상업 제한 회피를 위해 완전 제외 (`Top-K MaxSim` 대체) |

---

## 2. 데이터셋 저작권 vs 상표권 고지 & 니스 분류 개정 관리

상표 AI 프로젝트에서는 **파일의 저작권(Copyright)**과 **도안에 포함된 브랜드의 상표권(Trademark)**을 반드시 구분해야 합니다.

| 데이터셋 / 분류표 | 라이선스 | GitHub 저장 방식 | 상표권 및 실무 주의사항 |
|---|---|---|---|
| **CNCF Artwork** (`cncf/artwork`, pinned commit) | CC-BY-4.0 / Apache-2.0 | **고정 매니페스트 JSON만 저장** (URL + Git blob SHA + 파일 SHA-256) | 각 로고의 상표권은 Linux Foundation 및 각 프로젝트에 귀속. 순수 기술 벤치마크·연구(Nominative / Research Use)로만 사용. |
| **Simple Icons** (`simple-icons/simple-icons`, v14.15.0) | **CC0-1.0** (SVG) | **고정 매니페스트 JSON만 저장** | SVG 파일은 CC0이나 묘사된 심벌의 상표권은 각 기업에 귀속. 원본 바이너리를 Git에 재배포하지 않고 로컬에서만 복원. |
| **Lucide / Tabler Icons** | **ISC / MIT** | 재현 빌더 스크립트 ([build_vienna_objects.py](../ml/datasets/build_vienna_objects.py)) | Lucide+Bootstrap(학습/검증)과 Tabler(교차 홀드아웃)를 분리해 스타일 과적합 차단. |
| **NCL 13-2026 분류표** ([ncl_13_2026_taxonomy.json](../data/ncl_13_2026_taxonomy.json)) | 공개 국제분류 메타 | **외부 JSON으로 분리 관리** | 2026년 니스 13판 개정(안경·선글라스→10류, 긴급차량→12류, 혀클리너→21류 등) 반영. 향후 WIPO/KIPO 개정 시 코드 수정 없이 JSON만 교체. |

---

## 3. 하드웨어 벤더 중립성 및 회사 서버(NVIDIA / CPU) 자동 최적화

- **코드·가중치 100% 벤더 중립**:
  - [ml/runtime.py](../ml/runtime.py)의 `select_device("auto")`가 내장 그래픽(iGPU)을 자동 제외하고 외장 GPU(NVIDIA CUDA / AMD ROCm) 또는 CPU를 자동 선택합니다.
  - 체크포인트(`safetensors`, `PeftModel` LoRA 어댑터)는 하드웨어 독립 포맷이므로 로컬 AMD RX 9070 XT에서 학습한 가중치를 회사 NVIDIA 서버에서 수정 없이 즉시 실행합니다.
- **미지 회사 GPU 스펙 자동 대응 (`recommend_model_tier`)**:
  - **NVIDIA CUDA 자동 가속**: Ampere 이상 GPU 감지 시 `allow_tf32=True` 자동 활성화.
  - **16GB+ VRAM (RTX 4080/4090/L4, RX 9070 XT)**: `LoRA v4` + `GroundingDINO-tiny` + `BGE-M3` + `Qwen3-VL-8B` (`bfloat16`) + `Faiss HNSW32`.
  - **8~12GB VRAM (RTX 4060/4070 등)**: `E5-Small` + 선택적 `bitsandbytes` 4-bit NF4 VLM 양자화 자동 적용 + 작업별 `LRU=1` 메모리 관리 권장.
  - **CPU 전용 서버**: `LoRA v4` + `E5-Small` + `Faiss IVF-SQ8` (4× RAM 압축) + `PP-OCRv5` 모바일 조합 권장.
- **환경별 PyTorch 설치**:
  - **회사 NVIDIA GPU (CUDA 12.x)**: `uv pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124` 후 `uv pip install -r requirements-ml.txt`
  - **로컬 AMD RX 9070 XT (Windows ROCm 7.2.1, Python 3.12)**: AMD Windows ROCm 휠 설치 후 `uv pip install -r requirements-ml.txt`
  - **CPU 전용 서버**: `uv pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu` 후 `uv pip install -r requirements-ml.txt`

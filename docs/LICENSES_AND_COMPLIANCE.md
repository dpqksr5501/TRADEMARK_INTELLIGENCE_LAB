# 라이선스·상표권 고지 및 상용 도입 컴플라이언스 가이드

본 문서는 Trademark Intelligence Lab의 모델, 라이브러리, 데이터셋의 라이선스와 **법률사무소/기업 상용 도입 시 반드시 준수해야 할 권리·보안 기준**을 정리합니다. 모든 채택 자산은 코드([ml/licenses.py](../ml/licenses.py))에서도 중앙 관리됩니다.

---

## 1. AI 모델 라이선스 매트릭스

| 모델 | 용도 | 라이선스 | 상용 도입 가능 여부 | 주의사항 및 도입 가이드 |
|---|---|---|---|---|
| **DINOv2-Small** (`facebook/dinov2-small`) | 기존 384d 시각 검색 베이스라인 | **Apache-2.0** | 가능 (안전) | 원 저작권 및 Apache-2.0 고지 유지 |
| **DINOv2-Base with Registers** (`facebook/dinov2-with-registers-base`) | 신규 768d/LoRA 512d 시각 검색 + 패치 재정렬 백본 | **Apache-2.0** | 가능 (안전) | 본 프로젝트에서 LoRA 파인튜닝 및 DualStatPool 기본 백본으로 채택 |
| **SigLIP 2 Base** (`google/siglip2-base-patch16-224`) | 다국어(5개국+한/영) 관념·시각 유사도 | **Apache-2.0** | 가능 (안전) | 텍스트↔도형 교차 검색 및 다국어 검색에 상용 안전 |
| **RF-DETR / RF-DETR-Seg / RT-DETR** | NMS-free 다중/겹침 객체 탐지·분할 (비엔나 도형 파인튜닝) | **Apache-2.0** | 가능 (안전) | AGPL-3.0인 Ultralytics YOLO 계열의 상용 안전 대안 |
| **Qwen2.5-VL-7B-Instruct** | 오프라인 배치 2D Grounding / 자동 라벨링 Teacher | **Apache-2.0** | 가능 (안전) | **주의**: 3B 모델은 Qwen Research License이므로 상용 배포 시 반드시 **7B(Apache-2.0)** 사용 |
| **PP-OCRv5 Mobile** | 워드마크 문자 탐지·인식 | **Apache-2.0** | 가능 (안전) | 다국어(태국어·베트남어 등) 확대 시 언어별 체크포인트 라이선스 확인 필요 |
| **DINOv3 / SAM 3** *(선택 확장)* | 차세대 비전/개념 분할 플러그인 | **Meta 커스텀 라이선스** | 조건부 검토 필요 | 상용 도입 전 Meta 사용 조건·표기 의무("Built with ...") 법무 검토 필요. 기본 배포에서 분리 |
| **Ultralytics YOLO / YOLOE** *(미채택)* | 객체 탐지/분할 | **AGPL-3.0** | 상용 시 유료 라이선스 필요 | 소스 공개 의무(AGPL) 회피를 위해 기본 아키텍처에서 제외 |
| **VERTAG / FADE** *(미채택)* | 상표 일치 영역 시각화 | **CC BY-NC 4.0** | **상용 불가** | 비상업 제한으로 코드·가중치 미사용 (자체 Dense Patch MaxSim으로 대체 구현) |

---

## 2. 데이터셋 저작권 vs 상표권 고지 (매우 중요)

상표 AI 프로젝트에서는 **파일의 저작권(Copyright)**과 **도안에 포함된 브랜드의 상표권(Trademark)**을 반드시 구분해야 합니다.

| 데이터셋 | 파일 저작권 라이선스 | GitHub 저장 방식 | 상표권 및 실무 주의사항 |
|---|---|---|---|
| **CNCF Artwork** (`cncf/artwork`, pinned commit) | CC-BY-4.0 / Apache-2.0 | **고정 매니페스트 JSON만 저장** (URL + Git blob SHA + 파일 SHA-256) | 각 프로젝트 로고의 상표권은 Linux Foundation 및 각 프로젝트에 귀속됩니다. 본 프로젝트에서는 순수 기술 벤치마크·학습 연구(Nominative / Research Use)로만 사용하며, 제휴·보증을 암시하지 않습니다. |
| **Simple Icons** (`simple-icons/simple-icons`, v14.15.0) | **CC0-1.0** (SVG 파일) | **고정 매니페스트 JSON만 저장** (URL + 파일 SHA-256 + 라이선스 메타데이터) | SVG 파일 자체는 CC0이나, 묘사된 심벌의 상표권은 각 기업(권리자)에 있습니다. 원본 로고 바이너리를 공개 저장소에 재배포하지 않고, 매니페스트와 재현 스크립트로 로컬에서만 복원합니다. |
| **Lucide Icons** (`lucide-static` 0.475.0) | **ISC** | 재현 빌더 스크립트 (`ml/datasets/build_vienna_objects.py`) | 비엔나 도형 분류 다중/겹침 객체 학습(Train/Val) 합성에 사용. |
| **Tabler Icons** (`@tabler/icons` 3.31.0) | **MIT** | 재현 빌더 스크립트 | 학습과 완전히 분리된 Cross-Style Holdout 테스트 및 미지원 오탐 평가에만 사용. |

---

## 3. 하드웨어 벤더 중립성 및 이식성 (AMD ROCm ↔ NVIDIA CUDA ↔ CPU)

- **코드 및 가중치 100% 벤더 중립**:
  - 모든 학습·추론 코드는 [ml/runtime.py](../ml/runtime.py)의 `select_device("auto")`를 통해 실행 환경의 GPU(NVIDIA CUDA / AMD ROCm) 또는 CPU를 자동 감지합니다.
  - 저장되는 체크포인트(`safetensors`, HuggingFace `PeftModel` LoRA 어댑터, `config.json`)는 하드웨어 종속성이 없는 표준 포맷이므로, **로컬 AMD GPU 또는 CPU에서 학습한 가중치를 회사 NVIDIA GPU 서버에서 수정 없이 그대로 로드·실행·추가 학습**할 수 있습니다.
- **환경별 PyTorch 설치 가이드**:
  - **회사 NVIDIA GPU (CUDA 12.x)**: `uv pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124` 후 `uv pip install -r requirements-ml.txt`
  - **로컬 AMD RX 9070 XT (Windows ROCm 7.2.1, Python 3.12)**: `repo.radeon.com/rocm/windows/rocm-rel-7.2.1/` 휠 설치 후 `uv pip install -r requirements-ml.txt`
  - **CPU 전용 서버**: `uv pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu` 후 `uv pip install -r requirements-ml.txt`

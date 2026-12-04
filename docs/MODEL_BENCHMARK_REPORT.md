# 상표 AI 아키텍처 개편 및 모델 성능 검증 보고서 (v2)

2026-12-04 KST · [라이선스 및 상용 컴플라이언스](LICENSES_AND_COMPLIANCE.md) · [재현형 브랜드 DB 안내](../data/README.md)

본 보고서는 기존 아키텍처의 성능 저하 원인을 코드·데이터·모델 레벨에서 진단하고, **실제 기업·브랜드 로고 DB(357개 브랜드, 1,905장)**와 **교차 아이콘 패밀리 비엔나 다중·겹침 객체 데이터셋**으로 개선 전/후를 동일 조건에서 정량 검증한 결과입니다.

---

## 1. 성능 저하 원인 분석 (Root Cause Analysis)

| 병목 영역 | 기존 구현의 원인 | v2 아키텍처 해결책 |
|---|---|---|
| **인코더·인덱스 결합** | `vision.py` / `image_index.py`에 `DINOv2-Small`, 384차원, 단일 SHA, CPU 전용이 하드코딩됨 | `PluggableVisualEncoder` + 동적 차원 인덱스 + 벤더 중립 런타임([ml/runtime.py](../ml/runtime.py): NVIDIA CUDA / AMD ROCm / CPU 자동 전환) |
| **레이아웃 편향 & 미등록 오탐** | Frozen 자연 이미지 백본이 "브랜드 정체성"보다 "가로/세로 배치"에 민감해 `icon_inverted` 적중률 `10.5%`, 미등록 0.90 오탐률 `22.7%` | **DINOv2-Base-with-Registers + LoRA (`r=16`, 2.22% 학습) + DualStatPool (512d) + Sub-center ArcFace ($K=3$) + Multi-Similarity Loss + Platt Calibration** |
| **부분 일치 근거 부족** | 단일 글로벌/심벌 벡터 내적만 수행 | **2단계 Dense Patch MaxSim Re-ranking** ([ml/retrieval/reranker.py](../ml/retrieval/reranker.py)) + 일치 영역 좌표 추출 |
| **관념·호칭·니스 분류 부재** | 외관 및 단순 편집거리 중심 | **SigLIP 2 (Apache-2.0)** 다국어 관념 검색 + 동남아 5개국/영문 **호칭(Phonetic) 키**([read_api/names.py](../read_api/names.py)) + **니스 상품류 필터링**([read_api/catalog.py](../read_api/catalog.py)) |
| **다중·겹침 객체 인식 한계** | 6종 고정 기하 템플릿(`mono_shapes.py`) 및 COCO 80종 탐지기; YOLO는 NMS 겹침 삭제·도메인 갭으로 부적합 | **WIPO 비엔나 분류 16종 + NMS-free `RT-DETR v2 R50vd` (Apache-2.0)** 도메인 파인튜닝 + **Lucide·Bootstrap 다중 스타일 + 55% 미지원 방해 도형 학습** + `Qwen2.5-VL-7B` 오프라인 Grounder |

---

## 2. 데이터 위생 및 과적합 방지 프로토콜

- **실제 브랜드 로고 DB (`data/brand_catalog_manifest.json`)**:
  - CNCF Artwork 공식 다중 레이아웃(가로·세로·심벌·컬러·흑백) + Simple Icons (CC0-1.0) 실제 글로벌 브랜드 심벌/락업으로 **357개 브랜드 / 1,905장** 구축.
  - 자동 누수 감사(`audit_leakage`)가 CNCF 내 리브랜딩 동일 이미지(`chubaofs`↔`cubefs` 5장)를 검출해 제거하여 **Train(204 브랜드) / Val(82 브랜드) / Sealed Test(71 브랜드, 중 미등록 `absent` 17개)** 간 **브랜드 중복 `0`, 픽셀 중복 `0`**을 확보.
- **교차 아이콘 패밀리 검증 (Cross-Family Holdout)**:
  - 객체 탐지기 학습은 **Lucide (ISC) + Bootstrap Icons (MIT)**만 사용하고, 최종 테스트는 **학습 때 단 한 번도 본 적 없는 Tabler Icons (MIT)** 및 **별도 미지원 음성 아이콘 8종 (24장)**으로 평가해 스타일 과적합을 차단.

---

## 3. 정량 벤치마크 결과

### 3-1. 실제 기업·브랜드 로고 검색 (Sealed Test 71개 미지 브랜드 · 227 양성 질의 · 97 미등록 질의 · 340 갤러리)

원자료: [docs/retrieval-v2-benchmark.json](retrieval-v2-benchmark.json) (실측 환경: RX 9070 XT `bfloat16`, 코드·가중치는 NVIDIA CUDA/CPU 동일 호환)

| 모델 (전부 Apache-2.0) | 차원 | 1단계 R@1 | 2단계 패치 재정렬 R@1 | R@5 | MRR | AUROC (양성 vs Hard Neg/미등록) | 미등록 `0.90` 오탐률 | **5% 오탐 예산 TPR** | **20° 회전 R@1** | **색 반전 R@1** | 질의 지연 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 기존 Frozen DINOv2-Small | 384 | 26.9% | 34.4% | 48.9% | 0.413 | 0.3829 | 22.68% | 5.7% | 17.5% | 15.0% | 3.3 + 6.3 ms |
| Frozen DINOv2-Base-reg | 768 | 44.9% | 54.6% | 70.9% | 0.621 | 0.4499 | 8.25% | 6.6% | 15.0% | 20.0% | 4.2 + 10.4 ms |
| Frozen SigLIP 2 Base | 768 | 74.5% | 82.8% | 88.1% | 0.854 | 0.7264 | 0.00% | 56.8% | 35.0% | 37.5% | 4.3 + 7.8 ms |
| **신규 Trademark LoRA (DINOv2-B-reg + ArcFace + MS)** | **512** | **92.1%** | **92.9%** | **97.8%** | **0.951** | **0.9375** | **0.00%** | **92.9%** | **77.5%** | **85.0%** | **3.5 + 9.2 ms** |

- **변형 유형별 Top-1 변화 (기존 DINOv2-S → 신규 LoRA)**:
  - 색 반전 심벌(`icon_inverted`): `10.5% → 94.7%` (**+84.2%p**)
  - 흑백 심벌(`icon_black`): `13.2% → 90.6%` (**+77.4%p**)
  - 컬러 심벌(`icon_color`): `24.1% → 88.9%` (**+64.8%p**)
  - 세로형 변형(`stacked_color`): `39.6% → 96.2%` (**+56.6%p**)
- **Val 보정 임계값(`0.6801`)의 미지 Test 적용 결과**: 미등록 브랜드 97건 중 오탐 **`1.03%` (1건)** 달성.

### 3-2. 다국어 관념 유사도 검색 (`SigLIP 2 Base`, Apache-2.0)

원자료: [docs/conceptual-siglip2-benchmark.json](conceptual-siglip2-benchmark.json) — 글자가 전혀 없는 **순수 심벌 아이콘 357개** 갤러리에서 영어·한국어·베트남어 텍스트 설명만으로 검색:

- **Recall@1**: **`11/14 (78.6%)`**, **Recall@5**: **`12/14 (85.7%)`**, **Recall@10**: **`13/14 (92.9%)`**
- 예시 1위 적중: `"quả táo"` (베트남어) → `si:apple`, `"사과 모양 로고"` → `si:apple`, `"고래와 컨테이너 로고"` → `si:docker`, `"주황색 구름 아이콘"` → `si:cloudflare`, `"뛰어오르는 퓨마 동물"` → `si:puma`.

### 3-3. 비엔나 16종 다중·겹침 객체 탐지기 (1차 과적합 진단 → 2차 다중 스타일·방해 도형 개선)

원자료: [docs/vienna-detector-benchmark.json](vienna-detector-benchmark.json) · [docs/vienna-detector-v2-benchmark.json](vienna-detector-v2-benchmark.json) · [docs/vienna-detector-v2-sweep.json](vienna-detector-v2-sweep.json)

| 버전 및 구성 | 지원 클래스 | Val F1 (P / R) | Val 겹침 쌍 | 봉인 Cross-Family (Tabler) F1 (P / R) | Cross-Family 미지원 오탐 (24장) | 장당 추론 시간 |
|---|---:|---:|---:|---:|---:|---:|
| 기존 기하 템플릿 (`mono_shapes.py`) | 6종 | — | — | Lucide 겹침 36.1% / Ionicons 42.6% | — | CPU 326 ms |
| **1차 DETR** (`RT-DETR R18vd`, 단일 Lucide 스타일, 음성 0%) | 16종 | 0.687 (0.672 / 0.704) | 139/243 (57.2%) | 0.440 (0.459 / 0.423) | 45건 | — |
| **2차 DETR** (`RT-DETR v2 R50vd`, Lucide+Bootstrap + 55% 방해 도형, `thr=0.40`) | 16종 | **0.847** (0.820 / 0.875) | **147/230 (63.9%)** | 0.547 (0.523 / 0.574) | 41건 | 31.8 ms |
| **2차 DETR** (`thr=0.70` 운영 권장 임계값) | 16종 | — | — | **0.585 (0.670 / 0.520)** | **22건 (-51%)** | **19.4 ms** |

- **한계 및 회사 실무 투입 시 고도화 방향**:
  - 2차에서 다중 스타일 + 방해 도형 학습으로 미지 스타일 F1을 `0.440 → 0.585`로 개선하고 오탐을 절반 이하로 줄였으나, 2개의 합성 아이콘 패밀리만으로 학습했기 때문에 실제 출원 도안의 자유형 일러스트(동물·왕관 등)에는 여전히 도메인 갭이 남습니다.
  - 회사 입사 후 **실제 특허청/5개국 공보 도안 + 비엔나 코드 메타데이터**가 확보되면, [ml/detection/detector.py](../ml/detection/detector.py)의 **`Qwen2.5-VL-7B` 오프라인 자동 라벨러**로 실제 공보 도안의 바운딩 박스를 생성하고 동일한 `train_rfdetr.py` 파이프라인으로 파인튜닝하면 실전 F1을 0.85+ 수준으로 끌어올릴 수 있습니다.

---

### 3-4. 대규모 상표 DB 벡터 검색 가속 (10만~50만 건 × 512차원 · `faiss-cpu` MIT)

원자료: [docs/ann-scale-benchmark.json](ann-scale-benchmark.json) · 구현: [ml/retrieval/ann_index.py](../ml/retrieval/ann_index.py) · 서비스 통합: [read_api/image_index.py](../read_api/image_index.py) (`LAB_ANN_BACKEND=auto`, 디스크 저장/즉시 로드 지원)

| DB 규모 (512d) | 검색 방식 | 인덱스 구축 | 쿼리 p50 | **쿼리 p95** | Exact 대비 속도 | **Recall@10** | Recall@50 | 추정 인덱스 RAM |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **100,000건** | 기존 NumPy Exact | 0.00 s | 3.477 ms | 3.673 ms | 1.0× | 100.0% | 100.0% | 195.3 MiB |
| **100,000건** | Faiss FlatIP (SIMD Exact) | 0.02 s | 2.568 ms | 2.819 ms | 1.3× | 100.0% | 100.0% | 195.3 MiB |
| **100,000건** | **Faiss HNSW32 (`L2→Cosine`)** | 6.64 s | **0.220 ms** | **0.247 ms** | **14.9×** | **100.0%** | **95.2%** | 219.7 MiB |
| **100,000건** | **Faiss IVF-SQ8 (4× RAM 압축)** | 1.15 s | 0.912 ms | 0.993 ms | 3.7× | 98.4% | 88.2% | **48.8 MiB** |
| **500,000건** | 기존 NumPy Exact | 0.00 s | 19.533 ms | 19.962 ms | 1.0× | 100.0% | 100.0% | 976.6 MiB |
| **500,000건** | Faiss FlatIP (SIMD Exact) | 0.10 s | 16.779 ms | 17.101 ms | 1.2× | 100.0% | 100.0% | 976.6 MiB |
| **500,000건** | **Faiss HNSW32 (`L2→Cosine`)** | 71.31 s | **0.298 ms** | **0.337 ms** | **59.2×** | **100.0%** | **91.2%** | 1,098.6 MiB |
| **500,000건** | **Faiss IVF-SQ8 (4× RAM 압축)** | 5.27 s | 1.987 ms | 2.108 ms | 9.5× | 92.0% | 70.8% | **244.1 MiB** |

- **실무 권장 구성**: 5개국 공보 합산 10만~50만 건 기준 RAM 여유가 있으면 **HNSW32**(`0.34 ms`, Top-10 무손실)를, 저메모리 서버에서는 **IVF-SQ8**(`244 MiB`, `2.1 ms`)로 상위 후보를 뽑은 뒤 2단계 Dense Patch MaxSim 재정렬을 적용하는 2단 파이프라인이 최적입니다.

---

## 4. 회사 PC(NVIDIA CUDA / CPU)에서 100% 재현 및 도입 절차

```powershell
# 1. 저장소 클론 및 가상환경 생성 (Python 3.12 권장)
git clone https://github.com/dpqksr5501/TRADEMARK_INTELLIGENCE_LAB.git
cd TRADEMARK_INTELLIGENCE_LAB
uv venv --python 3.12 .lab\ml-venv

# 2. 환경에 맞는 PyTorch 1줄 설치 (NVIDIA CUDA 예시)
uv pip install --python .lab\ml-venv\Scripts\python.exe torch torchvision --index-url https://download.pytorch.org/whl/cu124
uv pip install --python .lab\ml-venv\Scripts\python.exe -r requirements-ml.txt

# 3. 실제 브랜드 로고 DB 및 비엔나 객체 데이터셋 복원 (매니페스트 기반 동일 분할)
.\.lab\ml-venv\Scripts\python.exe -m ml.datasets.build_brand_db --cncf-brands 140 --simple-icon-brands 220
.\.lab\ml-venv\Scripts\python.exe -m ml.datasets.seed_db --manifest data/brand_catalog_manifest.json --sqlite data/trademark_seed.sqlite
.\.lab\ml-venv\Scripts\python.exe -m ml.datasets.build_vienna_objects --train-scenes 540 --val-scenes 90 --test-scenes 120 --test-negatives 24

# 4. 모델 학습 및 전체 벤치마크 검증 (NVIDIA / AMD / CPU 코드 무수정 자동 실행)
.\.lab\ml-venv\Scripts\python.exe -m ml.retrieval.train
.\.lab\ml-venv\Scripts\python.exe -m ml.retrieval.evaluate
.\.lab\ml-venv\Scripts\python.exe -m ml.retrieval.eval_conceptual
.\.lab\ml-venv\Scripts\python.exe -m ml.detection.train_rfdetr
.\.lab\ml-venv\Scripts\python.exe -m tests.test_architecture
```

# 상표·디자인 AI 아키텍처 개편 및 모델 성능 검증 보고서 (v2 → v4)

2026-12-08 KST · [라이선스 및 상용 컴플라이언스](LICENSES_AND_COMPLIANCE.md) · [v4 아키텍처 심층 감사](V4_ARCHITECTURE_AUDIT.md) · [재현형 브랜드 DB 안내](../data/README.md)

본 보고서는 기존 아키텍처(v1)의 성능 저하 원인을 코드·데이터·모델 레벨에서 진단한 뒤, **실제 기업·브랜드 로고 DB(357개 브랜드, 1,905장)**, **교차 아이콘 패밀리 비엔나 다중·겹침 객체 데이터셋**, **실사 로고·원근·가림·다국어·지정상품 스트레스 스위트(796건)**로 v2 → v3 → v4 개선 결과를 동일 조건에서 정량 검증한 기록입니다.

---

## 1. 성능 저하 원인 분석 및 세대별 해결책

| 병목 영역 | 기존 구현(v1)의 원인 | v2 → v4 아키텍처 해결책 |
|---|---|---|
| **인코더·인덱스 결합** | `DINOv2-Small`, 384차원, CPU 전용이 하드코딩됨 | `PluggableVisualEncoder` + 동적 차원 인덱스 + 벤더 중립 런타임([ml/runtime.py](../ml/runtime.py): NVIDIA CUDA / AMD ROCm / CPU 자동 전환 및 TF32/4-bit 지원) |
| **레이아웃 편향 · 회전 · 초저해상도 · 미등록 오탐** | Frozen 자연 이미지 백본이 배치/색상에 민감해 `icon_inverted` `10.5%`, 미등록 0.90 오탐 `22.7%` | **v2**: `DINOv2-Base-reg` + LoRA (`r=16`, 2.22% 학습) + `DualStatPool`(512d) + `Sub-center ArcFace` + `Multi-Similarity` + `Platt Calibration`<br>**v3**: `±35° 회전` + `좌우 반전(거울 도용)` + 확장 부분 크롭 증강<br>**v4**: `32~110px` 다중 가림 증강 + **`HR→LR Self-Distillation`** + 무부하 **`enhance_low_res_query` TTA** |
| **부분 일치 & 가림 방어** | 단일 글로벌 벡터 내적만 수행 | **가림 강인 2단계 `Top-K Truncated Dense Patch MaxSim`** ([ml/retrieval/reranker.py](../ml/retrieval/reranker.py), `top_match_ratio=0.60`) + 일치 영역 좌표 추출 |
| **실사 사진 · 디자인 도면 · 모방 변형 라우팅** | 실사 배경이 검색을 붕괴(`Raw R@1 0.0%`)시키고 COCO 탐지기는 로고 클래스 부재 | **무가중치 입력 자동 라우터**([ml/pipeline/router.py](../ml/pipeline/router.py)) + **실사 로고 게이트**(`GroundingDINO-tiny`, Apache-2.0, `trust_remote_code=False`) + **IDAMA 엣지 정렬**([ml/pipeline/photo_gate.py](../ml/pipeline/photo_gate.py)) + **검토자 피드백 증분 학습**([ml/retrieval/feedback_loop.py](../ml/retrieval/feedback_loop.py)) |
| **관념 · 교차 호칭 · 지정상품 · 식별력** | 라틴 문자 치환만 지원(한글↔영문 불가), 니스 8개 류 단순 매핑 | **한글 자모·발음 규칙 기반 교차 호칭 + 요부 추출**([ml/retrieval/names.py](../ml/retrieval/names.py)) + **`SigLIP 2 Base`**(이미지↔텍스트) + **`multilingual-e5-small`**(문자 관념 & **NCL 13-2026 지정상품 추천**) + **상표법 제33조 식별력 사전 진단**([ml/monitoring/goods_recommender.py](../ml/monitoring/goods_recommender.py)) + **4축 위험도 & 유사군·D-Day 평가**([ml/monitoring/scorer.py](../ml/monitoring/scorer.py)) |
| **다중·겹침 객체 인식** | 6종 기하 템플릿 및 COCO 80종 탐지기 | **WIPO 비엔나 16종 + NMS-free `RT-DETR v2 R50vd` (Apache-2.0)** + 오프라인 `Qwen2.5-VL-7B` / `Qwen3-VL-8B` 자동 라벨러([ml/detection/detector.py](../ml/detection/detector.py)) |

---

## 2. 데이터 위생 및 과적합 방지 프로토콜

- **실제 브랜드 로고 DB (`data/brand_catalog_manifest.json`)**:
  - CNCF Artwork 공식 다중 레이아웃(가로·세로·심벌·컬러·흑백) + Simple Icons (CC0-1.0) 실제 브랜드 심벌/락업으로 **357개 브랜드 / 1,905장** 구축.
  - 자동 누수 감사(`audit_leakage`)가 동일 픽셀(`chubaofs`↔`cubefs` 5장)을 검출·제거해 **Train(204 브랜드) / Val(82 브랜드) / Sealed Test(71 브랜드, 중 미등록 `absent` 17개)** 간 **브랜드 중복 `0`, 픽셀 중복 `0`** 확보.
- **교차 아이콘 패밀리 검증 (Cross-Family Holdout)**:
  - 객체 탐지기 학습은 **Lucide (ISC) + Bootstrap Icons (MIT)**만 사용하고, 최종 테스트는 **미지 Tabler Icons (MIT)** 및 **별도 미지원 음성 아이콘 8종 (24장)**으로 평가해 스타일 과적합을 차단.

---

## 3. 정량 벤치마크 결과

### 3-1. 실제 기업·브랜드 로고 검색 (Sealed Test 71개 미지 브랜드 · 227 양성 · 97 미등록 · 340 갤러리)

원자료: [v2](retrieval-v2-benchmark.json) · [v3](retrieval-v3-benchmark.json) · [v4](retrieval-v4-benchmark.json) (실측 환경: RX 9070 XT `bfloat16`, 코드·가중치는 NVIDIA CUDA/CPU 동일 호환)

| 모델 (전부 Apache-2.0) | 차원 | 1단계 R@1 | 2단계 MaxSim R@1 | R@5 | MRR | AUROC | 미등록 보정 오탐률 | **5% 오탐 예산 TPR** | **20° 회전 R@1** | **색 반전 R@1** | 질의 지연 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 기존 Frozen DINOv2-Small | 384 | 26.9% | 34.4% | 48.9% | 0.413 | 0.3829 | — (0.90기준 22.68%) | 5.7% | 17.5% | 15.0% | 3.3 + 6.3 ms |
| Frozen DINOv2-Base-reg | 768 | 44.9% | 54.6% | 70.9% | 0.621 | 0.4499 | — (0.90기준 8.25%) | 6.6% | 15.0% | 20.0% | 4.2 + 10.4 ms |
| Frozen SigLIP 2 Base | 768 | 74.5% | 82.8% | 88.1% | 0.854 | 0.7264 | — (0.90기준 0.00%) | 56.8% | 35.0% | 37.5% | 4.3 + 7.8 ms |
| Trademark LoRA v2 | 512 | 92.1% | **92.9%** | **97.8%** | 0.951 | **0.9375** | 1.03% (1/97, `0.6801`) | **92.9%** | 77.5% | **85.0%** | 3.5 + 9.2 ms |
| Trademark LoRA v3 (`±35°+반전`) | 512 | 92.95% | **92.95%** | 96.92% | 0.950 | 0.9344 | **0.00%** (0/97, `0.6851`) | 91.6% | 77.5% | **85.0%** | 4.3 + 9.8 ms |
| **Trademark LoRA v4 (`HR→LR 증류`)** | **512** | **93.83%** | 92.51% | **97.80%** | **0.956** | 0.9321 | **0.00%** (0/97, `0.7258`) | 88.5% | **82.5%** | **85.0%** | 4.3 + 3.8~9.3 ms |

- **v4 주요 진전**: 1단계 R@1이 `92.1% → 92.95% → 93.83%`로 상승했고, **20° 회전 R@1이 `77.5% → 82.5% (+5.0%p)`**로 개선되었으며, 보정 임계값(`0.7258`) 기준 **미등록 브랜드 오탐 `0.00% (0/97)`**을 달성했습니다.
- **참고 지표**: `v4`는 HR→LR 코사인 증류 영향으로 `hard_neg_mean`이 v3 `0.4688` 대비 `0.5011`로 소폭 상승했으며, 별도 InfoNCE 대조 실험은 보정 오탐(3/97) 및 R@1(92.51%) 회귀로 승격하지 않았습니다([상세 분석](V4_ARCHITECTURE_AUDIT.md#hrlr-대조-학습-후보)).

### 3-2. 다국어 관념 유사도 검색 (`SigLIP 2 Base`, Apache-2.0)

원자료: [docs/conceptual-siglip2-benchmark.json](conceptual-siglip2-benchmark.json) — 글자가 전혀 없는 **순수 심벌 아이콘 357개** 갤러리에서 영어·한국어·베트남어 텍스트 설명만으로 검색:

- **Recall@1**: **`11/14 (78.6%)`**, **Recall@5**: **`12/14 (85.7%)`**, **Recall@10**: **`13/14 (92.9%)`**
- 예시 1위 적중: `"quả táo"` (베트남어) → `si:apple`, `"사과 모양 로고"` → `si:apple`, `"고래와 컨테이너 로고"` → `si:docker`.

### 3-3. 비엔나 16종 다중·겹침 객체 탐지기 (`RT-DETR v2` vs `D-FINE Medium`)

원자료: [1차](vienna-detector-benchmark.json) · [2차](vienna-detector-v2-benchmark.json) · [스윕](vienna-detector-v2-sweep.json) · [D-FINE 비교](vienna-dfine-v3-benchmark.json)

| 버전 및 구성 | 지원 클래스 | Val F1 (P / R) | Val 겹침 쌍 | 봉인 Cross-Family (Tabler) F1 (P / R) | Cross-Family 미지원 오탐 (24장) | 장당 추론 시간 |
|---|---:|---:|---:|---:|---:|---:|
| 기존 기하 템플릿 (`mono_shapes.py`) | 6종 | — | — | Lucide 겹침 36.1% / Ionicons 42.6% | — | CPU 326 ms |
| 1차 DETR (`RT-DETR R18vd`, 단일 스타일) | 16종 | 0.687 (0.672 / 0.704) | 139/243 (57.2%) | 0.440 (0.459 / 0.423) | 45건 | — |
| `D-FINE Medium` (Apache-2.0, 12에폭 실측) | 16종 | 0.513 (0.423 / 0.651) | 116/230 (50.4%) | 0.358 (`thr=0.40`) / 0.325 (`thr=0.70`) | **2건 (`thr=0.70`)** | 21.5 ms |
| **현역 주력: `RT-DETR v2 R50vd` (`thr=0.40`)** | **16종** | **0.847** (0.820 / 0.875) | **147/230 (63.9%)** | **0.5486** (0.525 / 0.574) | 41건 | 33.9 ms |
| **현역 주력: `RT-DETR v2 R50vd` (`thr=0.70`)** | **16종** | — | — | **0.5853** (0.670 / 0.520) | **22건 (-51%)** | **20.5 ms** |

- **선정 이유**: 동일 540장 학습 환경에서는 `RT-DETR v2 R50vd`가 수렴 속도와 F1(`0.5853` vs `0.358`)에서 압도적으로 우수하므로 기본 체크포인트(`vienna-detr-v2-r50`)로 유지했습니다. `D-FINE Medium`은 향후 실제 특허청 공보 대량 데이터 확보 시 재투입할 수 있도록 코드 옵션으로만 보존합니다.

### 3-4. 대규모 상표 DB 벡터 검색 가속 (10만~50만 건 × 512차원 · `faiss-cpu` MIT)

[ANN 원자료](ann-scale-benchmark.json) · [ANN 구현](../ml/retrieval/ann_index.py)

| DB 규모 (512d) | 검색 방식 | 인덱스 구축 | 쿼리 p50 | **쿼리 p95** | Exact 대비 속도 | **Recall@10** | Recall@50 | 추정 인덱스 RAM |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **100,000건** | NumPy Exact | 0.00 s | 3.477 ms | 3.673 ms | 1.0× | 100.0% | 100.0% | 195.3 MiB |
| **100,000건** | **Faiss HNSW32 (`L2→Cosine`)** | 6.64 s | **0.220 ms** | **0.247 ms** | **14.9×** | **100.0%** | **95.2%** | 219.7 MiB |
| **100,000건** | **Faiss IVF-SQ8 (4× RAM 압축)** | 1.15 s | 0.912 ms | 0.993 ms | 3.7× | 98.4% | 88.2% | **48.8 MiB** |
| **500,000건** | NumPy Exact | 0.00 s | 19.533 ms | 19.962 ms | 1.0× | 100.0% | 100.0% | 976.6 MiB |
| **500,000건** | **Faiss HNSW32 (`L2→Cosine`)** | 71.31 s | **0.298 ms** | **0.337 ms** | **59.2×** | **100.0%** | **91.2%** | 1,098.6 MiB |
| **500,000건** | **Faiss IVF-SQ8 (4× RAM 압축)** | 5.27 s | 1.987 ms | 2.108 ms | 9.5× | 92.0% | 70.8% | **244.1 MiB** |

### 3-5. v4 종합 스트레스 · 실사 · 겹침 · 모니터링 벤치마크 (796건)

원자료: [comprehensive-v4-lora-v4-benchmark.json](comprehensive-v4-lora-v4-benchmark.json) · [pipeline-v4-benchmark.json](pipeline-v4-benchmark.json) · [monitoring-v3-benchmark.json](monitoring-v3-benchmark.json) (전 항목 오프라인 `HF_HUB_OFFLINE=1` 재현 확인 완료)

| 평가 스위트 | 세부 항목 (누수 0% · 미지 브랜드 54개) | Top-1 (R@1) | Top-5 (R@5) | 비고 |
|---|---|---:|---:|---|
| **Suite A: 변형 강인성** (486건) | 색상 이동(Hue 90°±) / 1.45× 비율 왜곡 / 좌우반전(Dual-View) / 25° 회전 / IDAMA 엣지 정렬 | **100.0%** | **100.0%** | 각 54/54 적중 |
| | 가림 블록 30% (`0.30×0.30`, `Top-K MaxSim` 재정렬) | **98.1%** | **100.0%** | MRR `0.9852` |
| | 가림 블록 45% (`0.45×0.45`, `Top-K MaxSim` 재정렬) | **87.0%** | **94.4%** | 단일 뷰 `85.2% → 87.0%`, R@10 `98.1%` |
| | 48×48px 초저해상도 (단일 뷰 / `Sharpen TTA`) | **77.8%** / 75.9% | 88.9% / **90.7%** | R@10 `94.4%` |
| | 32×32px 극초소형 (`Sharpen TTA`) | **53.7%** | **75.9%** | 단일 뷰 `51.9% → 53.7%` |
| **Suite B: 실사 합성 E2E** (50장) | 단일 로고 실사 — 게이트 없음 vs `OpenLogoGate` → `LoRA v4` | `0.0%` → **80.0%** | `10.0%` → **96.7%** | 로고 검출 IoU≥0.40 **29/30 (96.7%)** |
| | 겹친 2개 로고 실사 (20장 · 40개 객체) | 개별 **97.5%** · 둘 다 **95.0%** | **100.0%** | 두 박스 분리 `19/20 (95.0%)` |
| **Suite C: 입력 라우터** (144장) | `clean_logo` / `design_drawing` / `real_photo` | **84.7%** (122/144) | — | `clean 45/54`, `design 38/40`, `photo 39/50` |
| **Suite D: 문자·지정상품·피드백** | 한글↔영문 교차 호칭 · 요부 추출 (60쌍) | **F1 `0.929`** | — | **Precision `1.000`** (오탐 0/30), Recall `0.867` |
| | `NCL 13-2026` 지정상품 추천 (20건, `E5-Small`) | **100.0%** (20/20) | Top-3 **100.0%** | 선글라스→10류, 긴급차량→12류, 혀클리너→21류 반영 |
| | 상표법 제33조 식별력 사전 진단 (16건) | **100.0%** (16/16) | — | |
| | Active Learning LoRA 피드백 루프 (건당 증분 학습) | Val R@1 `96.93%→97.49%` | — | 오탐 `-0.088→-0.187`, 침해 `0.185→0.374` |

### 3-6. 정직한 한계 및 실무 투입 전 반드시 고려할 사항

1. **합성 실사 vs 실제 야생(In-the-Wild) 실사 차이**: Suite B와 `--projective-photo` 원근·광택 테스트(`3%·5%·8%` 면적에서 `5/8·6/8·7/8`, 상세: [v4 감사](V4_ARCHITECTURE_AUDIT.md))는 실제 사진 배경 위 합성 도안 기준입니다. 실제 의류 주름·강한 유리 반사·극단적 조명 현장에서의 성능은 회사 실사진 데이터셋(200~500장) 확보 후 재검증이 필요합니다.
2. **가림 비율 정의 및 32~48px 물리적 한계**: Suite A의 `30%`/`45%`는 박스 가로·세로 길이 비율(래스터 면적 ~9% / ~20%)입니다. 픽셀 해시가 다른 등록 변형에 전체 래스터 면적 기준 30%·45%를 가리면 R@1은 `74.1%` / `35.2%`로 낮아집니다. 또한 32~48px 로고는 DINOv2 패치 2~3개 안에 뭉개지므로, **크롭 크기 64px 미만 입력은 "저해상도 경고 + Top-5 후보 검토"** 규칙으로 운용해야 합니다.
3. **라우터 경계 사례 & 미등록 오탐 꼬리**: 흰 테이블 위 깔끔한 제품 사진처럼 라우터 신뢰도가 애매한 경우(11/50 실사 오분류) `clean_logo`로 빠질 수 있습니다. 반대로 무조건 이중 경로 최대값을 취하면 미등록 오탐 꼬리가 늘어날 수 있으므로, 운영 데이터에서 별도 임계값 교정이 필요합니다.
4. **대규모 DB(10만~50만 건)에서의 임계값 보정 & 단건 BatchNorm**: `0/97` 오탐은 표본 상 95% 신뢰상한 약 `3.04%`이며, 갤러리 규모가 340건에서 수십만 건으로 커지면 최댓값 분포가 이동합니다. `DualStatPool`의 단건 vs 배치 추론 일관성([batch-consistency](MONITORING_VERIFICATION.md#v4-단건배치-일관성))을 포함해 운영 전 대규모 임계값 재교정이 필요합니다.
5. **멀티 모델 동시 로드 시 메모리 예산**: 5개 모델을 모두 메모리에 유지하면 RX 9070 XT 기준 피크 VRAM reserved **`4,908 MiB`** (CPU RSS `4,081 MiB`)가 필요하고, `LRU=1` 전환 시 **`3,130 MiB`** (CPU RSS `2,983 MiB`)로 내려가는 대신 모델 재로딩 지연이 발생합니다([메모리 실측](V4_ARCHITECTURE_AUDIT.md#다섯-모델의-cpu-rocm-피크-메모리-및-지연)). 회사 8GB GPU 서버에서는 작업 큐 분리 또는 `LRU` 정책이 안전합니다.

---

## 4. 회사 PC(NVIDIA CUDA / CPU)에서 100% 재현 및 검증 절차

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
.\.lab\ml-venv\Scripts\python.exe -m tests.test_architecture
.\.lab\ml-venv\Scripts\python.exe -m ml.retrieval.train --output-dir .lab\models\trademark-lora-v4 --epochs 12
.\.lab\ml-venv\Scripts\python.exe -m ml.retrieval.evaluate --models trademark-lora --lora-dir .lab\models\trademark-lora-v4 --output .lab\retrieval-v4.json
.\.lab\ml-venv\Scripts\python.exe -m ml.pipeline.benchmark_comprehensive --lora-dir .lab\models\trademark-lora-v4 --output .lab\comprehensive-v4.json
.\.lab\ml-venv\Scripts\python.exe -m ml.detection.train_rfdetr --output-dir .lab\models\vienna-detr-v2-r50
```

오프라인 환경(캐시 완비 후)에서는 실행 전 `$env:HF_HUB_OFFLINE='1'; $env:TRANSFORMERS_OFFLINE='1'`을 설정하면 네트워크 없이 동일하게 검증할 수 있습니다.

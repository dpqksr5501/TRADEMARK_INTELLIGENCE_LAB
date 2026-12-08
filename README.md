# Trademark Intelligence Lab

**한국어** · [English](README.en.md)

상표·디자인 이미지 검색, 실사 사진 로고 영역 탐지, 다국어 관념·교차 호칭 비교, **NCL 13-2026** 지정상품 추천 및 식별력 사전 진단을 수행하는 순수 로컬 ML 저장소입니다. 모든 코드는 **AMD ROCm / NVIDIA CUDA / CPU**에서 수정 없이 동일하게 실행되며, **Apache-2.0 / MIT** 상용 안전 자산만 사용합니다.

## 주요 모델 파이프라인 (v4)

- **입력 자동 라우터 & 실사 로고 게이트**: 깨끗한 공보 로고 · 디자인 선화 도면 · 실사 사진을 자동 판별([router.py](ml/pipeline/router.py))하고, 실사 속 로고를 `GroundingDINO-tiny`(Apache-2.0)로 분리해 `Trademark LoRA v4`와 **IDAMA 디자인 엣지 정렬**로 연결([photo_gate.py](ml/pipeline/photo_gate.py) · [orchestrator.py](ml/pipeline/orchestrator.py)).
- **시각 브랜드 검색 & 가림 재정렬**: `DINOv2-Base-reg + LoRA v4 (512d)` (`HR→LR Self-Distillation`, Sealed Stage-1 **R@1 `93.83%`**, 20° 회전 `82.5%`, 보정 미등록 오탐 **`0.00%`**) + **`Top-K Truncated Dense Patch MaxSim`**(45% 가림 R@1 `87.0%` / R@5 `94.4%`).
- **비엔나 16종 다중·겹침 객체 탐지**: NMS-free `RT-DETR v2 R50vd` (`vienna-detr-v2-r50`) + 오프라인 `Qwen2.5-VL-7B` / `Qwen3-VL-8B` 자동 라벨러([detector.py](ml/detection/detector.py)).
- **교차 호칭 · 지정상품 · 식별력 · 피드백 학습**: 한글↔영문 발음 교차 호칭·요부 추출([names.py](ml/retrieval/names.py)), `multilingual-e5-small` 기반 **NCL 13-2026** 지정상품 추천 및 상표법 제33조 식별력 진단([goods_recommender.py](ml/monitoring/goods_recommender.py)), 4축 위험도 스코어러([scorer.py](ml/monitoring/scorer.py)), 검토자 피드백 기반 회귀 방지 LoRA 증분 학습([feedback_loop.py](ml/retrieval/feedback_loop.py)).

## 준비

Python 3.12 환경에서 장치에 맞는 PyTorch(NVIDIA CUDA / AMD ROCm / CPU)와 torchvision을 설치한 뒤 아래 명령을 실행합니다. 기존 `.lab/ml-venv` 환경을 그대로 사용할 수 있습니다.

```powershell
python -m pip install -r requirements-ml.txt
```

LoRA 체크포인트와 원본 모델 캐시는 각각 `.lab/models`와 `.lab/hf-cache`에 둡니다. 이미 준비한 환경에서 네트워크 없이 검증하려면 `HF_HUB_OFFLINE=1`과 `TRANSFORMERS_OFFLINE=1`을 설정합니다. PP-OCRv5를 사용하는 별도 실험은 [모델 인계 문서](docs/HANDOFF.md)를 참고하세요.

## 로컬 추론

두 장을 같은 배치에서 인코딩하고 모델 버전, 임베딩 차원, 코사인 유사도를 JSON으로 출력합니다. 지원 입력은 3 MiB 이하의 PNG·JPEG·WebP 정지 이미지입니다.

```powershell
python -m ml.retrieval.compare_pair query.png reference.png --lora-dir .lab/models/trademark-lora-v4
```

## 학습 · 평가 · 검증

| 작업 | Python 모듈 |
| --- | --- |
| 통합 v4 파이프라인 (라우터·실사 게이트·IDAMA·지정상품·리스크) | `ml.pipeline.orchestrator` |
| 브랜드 데이터 준비 · SQLite 메타데이터 내보내기 | `ml.datasets.build_brand_db` · `ml.datasets.seed_db` |
| 상표 검색 LoRA 학습 · 홀드아웃 평가 · 피드백 증분 학습 | `ml.retrieval.train` · `ml.retrieval.evaluate` · `ml.retrieval.feedback_loop` |
| 단건·배치 일관성 비교 · 근사 최근접 검색(`Faiss`) | `ml.retrieval.verify_batch_consistency` · `ml.retrieval.benchmark_ann` |
| 비엔나 도형 데이터 생성 · DETR 학습 | `ml.datasets.build_vienna_objects` · `ml.detection.train_rfdetr` |
| 검색·실사·겹침·라우터·호칭·지정상품·식별력 종합 평가 | `ml.pipeline.benchmark_comprehensive` |
| 모니터링 스코어러 · NCL 13-2026 지정상품 & 식별력 진단 | `ml.monitoring.scorer` · `ml.monitoring.goods_recommender` |

단위 테스트는 별도 패키지 설치 없이 `python -m tests.test_architecture`로 바로 실행할 수 있으며, `pytest`가 설치된 환경에서는 `python -m pytest -q`도 동일하게 동작합니다.

```powershell
python -m tests.test_architecture
python -m ml.retrieval.evaluate --models trademark-lora --lora-dir .lab/models/trademark-lora-v4 --output .lab/retrieval-v4.json
python -m ml.pipeline.benchmark_comprehensive --lora-dir .lab/models/trademark-lora-v4 --output .lab/comprehensive-v4.json
python -m ml.retrieval.verify_batch_consistency --lora-dir .lab/models/trademark-lora-v4 --threshold 0.7258 --output .lab/batch-consistency.json
```

전체 성능 수치는 [모델 성능 검증 보고서](docs/MODEL_BENCHMARK_REPORT.md), 설계 감사 및 한계 분석은 [v4 아키텍처 심층 감사](docs/V4_ARCHITECTURE_AUDIT.md), 재현 준비는 [데이터 안내](data/README.md), 라이선스·상표권 고지는 [라이선스 가이드](docs/LICENSES_AND_COMPLIANCE.md) 및 [외부 자산 고지](docs/THIRD_PARTY_NOTICES.md)를 확인하세요.

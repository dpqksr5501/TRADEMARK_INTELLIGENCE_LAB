# 모델 인계 (v4 아키텍처)

2026-12-08 KST · [README](../README.md) · [모델 벤치마크 보고서](MODEL_BENCHMARK_REPORT.md) · [v4 아키텍처 심층 감사](V4_ARCHITECTURE_AUDIT.md) · [라이선스 가이드](LICENSES_AND_COMPLIANCE.md)

웹/UI/PHP 계층을 분리한 순수 ML·모델 저장소 기준의 인계 문서입니다. 체크포인트는 `.lab/models/`에, 원본 베이스 모델 캐시는 `.lab/hf-cache/`에 보관합니다. 신규 학습은 `--output-dir`로 새 경로를 지정해 기존 기준선 체크포인트를 보존하세요.

## 현재 현역 모델 및 핵심 진입점

| 구성 요소 | 현역 모델 / 모듈 | 비고 |
|---|---|---|
| **시각 브랜드 검색 (주력)** | `.lab/models/trademark-lora-v4` ([ml/retrieval/train.py](../ml/retrieval/train.py) · [encoders.py](../ml/retrieval/encoders.py)) | `DINOv2-Base-reg` + LoRA(`512d`) + `HR→LR Self-Distillation`, Sealed Stage-1 R@1 `93.83%`, 20° 회전 `82.5%`, 보정 미등록 오탐 `0.00%` |
| **가림 강인 2단계 재정렬** | `dense_patch_maxsim` ([ml/retrieval/reranker.py](../ml/retrieval/reranker.py)) | `Top-K Truncated MaxSim` (`top_match_ratio=0.60`), 45% 가림 R@1 `87.0%` / R@5 `94.4%` |
| **입력 라우터 & 실사 로고 게이트** | [router.py](../ml/pipeline/router.py) · [photo_gate.py](../ml/pipeline/photo_gate.py) | 무가중치 3-클래스 라우터(`clean_logo`/`design_drawing`/`real_photo`) + `GroundingDINO-tiny` (`Apache-2.0`, `trust_remote_code=False`) + `IDAMA` 엣지 정렬 + `enhance_low_res_query` |
| **비엔나 16종 다중·겹침 탐지** | `.lab/models/vienna-detr-v2-r50` ([ml/detection/detector.py](../ml/detection/detector.py)) | `RT-DETR v2 R50vd` (`Apache-2.0`), Cross-Family `thr=0.70` F1 `0.5853` (`20.5ms/장`), 오프라인 `Qwen2.5/3-VL` 자동 라벨링 지원 |
| **호칭 · 관념 · 지정상품 · 식별력** | [names.py](../ml/retrieval/names.py) · [scorer.py](../ml/monitoring/scorer.py) · [goods_recommender.py](../ml/monitoring/goods_recommender.py) | 한글↔영문 교차 호칭 + 요부(`F1 0.929`, P `1.000`) + `SigLIP 2`(이미지↔텍스트) + `E5-Small` **NCL 13-2026** 지정상품 추천(`100%`) + 제33조 식별력 경고(`100%`) + 유사군/D-Day/화이트리스트 4축 스코어러 |
| **통합 파이프라인 & 피드백 학습** | [orchestrator.py](../ml/pipeline/orchestrator.py) · [feedback_loop.py](../ml/retrieval/feedback_loop.py) | `HotwideTrademarkPipeline` 단일 진입점 + 검토자 `[유사]`/`[오탐]` 피드백 기반 회귀 방지 LoRA 증분 학습 |
| **런타임 & 하드웨어 계층 선택** | [ml/runtime.py](../ml/runtime.py) | AMD ROCm / NVIDIA CUDA(TF32·4bit 자동 감지) / CPU 무수정 호환 + `recommend_model_tier()` |

## 오프라인 재검증 & 운영 시 먼저 확인할 항목

1. **오프라인 전체 점검** (`HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`):
   - `python -m tests.test_architecture` (단위 테스트)
   - `python -m ml.retrieval.evaluate --models trademark-lora --lora-dir .lab/models/trademark-lora-v4 --output .lab/retrieval-v4.json`
   - `python -m ml.pipeline.benchmark_comprehensive --lora-dir .lab/models/trademark-lora-v4 --output .lab/comprehensive-v4.json`
2. **단건 vs 배치 일관성 및 메모리 예산**:
   - `DualStatPool`의 단건 vs 배치 차이는 `ml.retrieval.verify_batch_consistency`로 점검합니다([기록](MONITORING_VERIFICATION.md#v4-단건배치-일관성)).
   - 5개 모델을 한 프로세스에 상주시키면 피크 VRAM이 `~4.9 GB`(CPU RSS `~4.1 GB`)까지 올라가므로, 8GB 이하 GPU나 저메모리 서버에서는 `scripts.profile_v4_models`로 프로파일링한 뒤 LRU 언로드 또는 작업 큐 분리를 적용하세요([상세](V4_ARCHITECTURE_AUDIT.md#다섯-모델의-cpu-rocm-피크-메모리-및-지연)).
3. **실무 데이터 투입 후 필수 과제**:
   - 실제 특허청 공보 도안 + 비엔나 코드 데이터로 `vienna-detr` 재학습(합성 아이콘 갭 해소) 및 실제 위조품/간판 촬영 사진 200~500장으로 `OpenLogoGate` + `LoRA v4` 임계값 재보정.
   - `data/ncl_13_2026_taxonomy.json` 및 `ml/monitoring/scorer.py`의 유사군 테이블을 특허청 최신 고시 기준으로 주기적 동기화.

## 선택 실험 및 과거 기록

- **PP-OCRv5 실험**: `requirements-wordmarks.txt`를 별도 환경에 설치하고 `ocr/`·`ocrdet/` 가중치를 준비합니다(`ml.retrieval.wordmarks.check_weights` 검증).
- **과거 웹 실습 기록**: 제거된 웹·MongoDB·경보 워커의 과거 검증 기록은 [웹 검증 기록](VERIFICATION.md)과 [모니터링 검증 기록](MONITORING_VERIFICATION.md)에 보존되어 있습니다. 정리 시점의 웹 스택 압축 백업은 로컬 `.lab/archive/web-stack-before-model-only.zip`에 남아 있습니다.

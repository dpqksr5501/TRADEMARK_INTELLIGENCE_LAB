# Trademark Intelligence Lab 인계

2026-12-04 KST · [한국어 README](../README.md) · [English README](../README.en.md) · [v2 모델 벤치마크 보고서](MODEL_BENCHMARK_REPORT.md) · [라이선스 가이드](LICENSES_AND_COMPLIANCE.md)

[프로젝트 맥락과 학습 목표](PROJECT_CONTEXT.md)에서 공부할 시스템과 구현 상태를 확인한다. 모델이나 기능을 바꾸기 전에는 [실험과 기술 선택 기록](ENGINEERING_LOG.md)에서 기존 실패, 적용 근거와 비교 조건을 확인한다.

## 실행 구조와 확인 결과

```text
브라우저 → Nginx → PHP 배포 및 세션 확인 → MongoDB
                 ↘ FastAPI 읽기·검색·검토 → MongoDB
승인된 로컬 공보 파일 → 반입 워커 → 색인 → 감시 비교 → 앱 내 검토
```

| 작업 경로 | 가져갈 구현 | 검증 |
|---|---|---|
| PHP 사이트 이전 | 두 로컬 실행 환경을 Nginx의 한 주소에서 전환하고 PHP 세션과 MongoDB를 공유 | 같은 URL에서 전환·롤백, 로그인, 등록·조회 |
| FastAPI 읽기 전환 | `GET /api/trademarks`만 전환하고 PHP에서 내부 세션 검증 | 응답 본문·헤더, 권한 유지, FastAPI 중단 뒤 PHP 복구 |
| 검색과 검토 | 이름·이형·5개국 호칭, 해시, 동적 차원 벡터(`DINOv2`/`SigLIP 2`/`LoRA`), 2단계 Dense Patch 재정렬, 니스 분류 필터, `Faiss HNSW/IVF-SQ8`, 편집 revision, 공동 검토 | 누수 0% 봉인 브랜드 평가, 100K/500K ANN 벤치마크, 브라우저 조작, 편집 충돌 |
| 다중 객체 분석 | WIPO 비엔나 16종 NMS-free `RT-DETR v2 R50vd` + 오프라인 `Qwen2.5-VL-7B` Grounder + 기존 실사진 RF-DETR/단색 도형 | 교차 패밀리(Tabler) F1·겹침 쌍·미지원 오탐 검증, `read_api` E2E 로드 |
| 공보 반입과 감시 | 관할국·출원번호로 식별하고 공보 호수와 URL을 기록. 재현형 실제 브랜드 시드(`data/`) 및 모델 버전별 저장 벡터로 감시 비교 | 동일 번호를 가진 두 관할, 작업 재시도, 경보 중복 제거, 비교 불가 표시 |

로컬 검증의 실행 명령은 README에 있다. 새 서버의 DNS·TLS·DB 접근 정책과 승인된 공보 소스의 실제 연결은 운영 환경에서 따로 검증한다. [통합 검증 기록](VERIFICATION.md)

## 품질 수치와 적용 기준

- **v2 실제 브랜드 로고 검색 (`Trademark LoRA` + 2단계 패치 재정렬).** 357개 실제 브랜드(1,905장)의 100% 누수 없는 봉인 테스트(71개 미지 브랜드, 340 갤러리)에서 **Top-1 `92.9%`**, **Top-5 `97.8%`**, **AUROC `0.9375`**, 미등록 브랜드 `0.90` 오탐 `0.0%` · 보정 임계값(`0.6801`) 오탐 `1.03%`(1/97건), 20° 회전 `77.5%`를 기록했다(기존 Frozen DINOv2-S는 Top-1 `26.9%`, 오탐 `22.7%`). [v2 벤치마크 보고서](MODEL_BENCHMARK_REPORT.md)
- **다국어 관념 검색 (`SigLIP 2 Base`).** 글자 없는 순수 심벌 357개 갤러리에서 영어·한국어·베트남어 텍스트 질의만으로 **Top-1 `78.6%` (11/14), Top-5 `85.7%` (12/14), Top-10 `92.9%` (13/14)**를 기록했다. [관념 검색 원자료](conceptual-siglip2-benchmark.json)
- **대규모 벡터 검색 (`Faiss` MIT).** 50만 건 × 512차원 기준 **`HNSW32 (L2→Cosine)` `p95 0.337 ms` (NumPy 대비 59.2× 가속, `Recall@10 100.0%`)**, **`IVF-SQ8` RAM 4배 압축(`244.1 MiB`, `p95 2.108 ms`)**을 확인했다. [ANN 벤치마크 원자료](ann-scale-benchmark.json)
- **비엔나 16종 다중·겹침 객체 탐지 (`RT-DETR v2 R50vd`, Apache-2.0).** 다중 스타일(Lucide+Bootstrap) + 55% 미지원 방해 도형 학습으로 **Val `F1 0.847`**(겹침 쌍 `63.9%`), **봉인 Cross-Family(Tabler) `F1 0.585`**(`thr=0.70`, `19.4 ms/장`, 미지원 오탐 `22/24`)를 기록했다. 실제 출원 일러스트는 회사 데이터 확보 후 `Qwen2.5-VL-7B` 자동 라벨링 + 추가 파인튜닝이 필요하다. [탐지 벤치마크 원자료](vienna-detector-v2-benchmark.json)
- **기존 CPU 기준선 (전체·심벌 감시 / 단색 도형 / 실사진).** CPU 전용 환경에서의 CNCF 24건 `whole-symbol`, 단색 도형 6종, Open Images 실사진 수치는 [검색·수집 연구](SEARCH_RESEARCH.md) · [도형 평가](MODULE_COMPARISON.md) · [실사진 검증](STAR_AND_CAR_EVALUATION.md)에 보존했다.

## 선택 모델 준비

DINOv2-S와 RF-DETR의 CPU 설치 및 고정 모델 다운로드는 [한국어 README](../README.md#선택-cpu-모델-준비)에 있다. 문자·심벌 검색과 `whole-symbol` 감시에는 DINOv2-S에 더해 PP-OCRv5가 필요하다. 모델 파일은 `.lab/models/`에 두며, 실행 시 고정된 SHA-256을 확인한다.

1. `& $python -m pip install -r requirements-wordmarks.txt`로 OCR 패키지를 준비한다. `$python`은 README 예제의 `.lab\read-venv\Scripts\python.exe`다.
2. [PP-OCRv5 한국어 인식기 고정본](https://huggingface.co/PaddlePaddle/korean_PP-OCRv5_mobile_rec_safetensors/tree/6ef525a357645ce46495c7ed1fef622c4e009e7a)의 `config.json`, `preprocessor_config.json`, `model.safetensors`를 `.lab/models/ocr/`에 둔다.
3. [PP-OCRv5 탐지기 고정본](https://huggingface.co/PaddlePaddle/PP-OCRv5_mobile_det_safetensors/tree/c5041d225cf951ff06900ab81a3c7d543c45e2ad)의 같은 세 파일을 `.lab/models/ocrdet/`에 둔다.
4. 기존 이미지에 OCR·심벌 색인이 필요하면 백필 결과의 `pending`을 확인한다. 서버 실행과 워커에서 같은 모델 경로를 사용한다.

```powershell
$model = '.\.lab\models\dinov2-small'
& $python .\scripts\lab.py run --with-lab --model-dir $model --wordmark-model-dir .lab\models
```

다른 터미널에서 같은 가상환경을 사용한다.

```powershell
$python = '.\.lab\read-venv\Scripts\python.exe'
$model = '.\.lab\models\dinov2-small'
& $python -m read_api.jobs --model-dir $model --wordmark-model-dir .lab\models backfill-wordmarks
```

## 운영 환경에서 확인할 항목

- 공식 소스별 자동 접근·보관 범위와 정정·철회 공보의 적용 규칙을 문서화한다. 원문 공보와 파서 버전, 마지막으로 성공한 호수, 누락 건수를 보존한다.
- 운영 자료로 감시 임계값과 처리량을 측정한다. 후보 색인을 바꿀 경우 기존 exact 검색을 기준으로 상위 후보 재현율, 갱신 지연, RAM을 함께 확인한다.
- 복잡한 상표는 도형 종류와 면적뿐 아니라 겹침, 문자 뒤 가림, 미지원 범주도 포함한다. 모델별 CPU 지연과 검토자가 정정해야 한 비율을 기록한다.

[검색·수집 연구](SEARCH_RESEARCH.md) · [모델 평가](MODULE_COMPARISON.md) · [외부 자산 고지](THIRD_PARTY_NOTICES.md)

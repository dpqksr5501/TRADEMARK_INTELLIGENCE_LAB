# Trademark Intelligence Lab 인계

2026-12-03 KST · [한국어 README](../README.md) · [English README](../README.en.md)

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
| 검색과 검토 | 이름·이형, 해시, 전체·부분 벡터, 문자·심벌, 구성요소 배치, 편집 revision, 공동 검토 | 브라우저 조작, 모델 버전, 캐시 재사용, 편집 충돌 |
| 공보 반입과 감시 | 관할국·출원번호로 식별하고 공보 호수와 URL을 기록. 모델 버전별 저장 벡터로 감시 비교 | 동일 번호를 가진 두 관할, 작업 재시도, 경보 중복 제거, 비교 불가 표시 |

로컬 검증의 실행 명령은 README에 있다. 새 서버의 DNS·TLS·DB 접근 정책과 승인된 공보 소스의 실제 연결은 운영 환경에서 따로 검증한다. [통합 검증 기록](VERIFICATION.md)

## 품질 수치와 적용 기준

- **전체·심벌 감시.** 공개 CNCF 로고 24개로 비교한 예에서 점수 `0.90`을 쓰면 세로형 16/24, 심벌형 20/24가 기준을 통과했다. 다른 프로젝트 쌍은 각각 1/552와 0/552였다. 전체 이미지만 비교할 때는 2/24와 0/24였다. 실제 상표의 유사도 판단에는 출처·관할·상품류와 담당자 검토를 함께 사용한다. [비교 표본과 계산 방식](SEARCH_RESEARCH.md#공보-수집과-이미지-감시)
- **단색 도형.** 고리만 입력하면 Lucide 18/18, Ionicons 18/18에서 이름과 위치를 맞혔다. 겹친 장면은 각각 39/108, 46/108이다. 새로운 실제 도안에서 90%를 목표로 검증하려면 원본 가족을 분리하고 보이는 윤곽·가려진 부분, 오탐, 장면 전체 적중을 함께 측정한다. [도형 평가](MODULE_COMPARISON.md)
- **실사진.** RF-DETR의 결과는 일반 객체 범주다. 검색에 사용할 부분은 사용자가 선택할 수 있다. 사진 객체 이름·위치 적중률과 해당 영역의 검색 순위를 각각 기록한다. [모델과 사진 검증](STAR_AND_CAR_EVALUATION.md)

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

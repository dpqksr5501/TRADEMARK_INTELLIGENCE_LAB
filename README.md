# Trademark Intelligence Lab

**한국어** · [English](README.en.md)

상표 데이터 수집·검색·검토 시스템을 직접 구현하고, 설계 선택을 같은 입력으로 비교하는 독립 학습 프로젝트입니다. Windows 로컬에서 PHP·MongoDB 사이트를 옮기고 Nginx의 한 주소에서 전환·롤백할 수 있습니다. PHP가 로그인 세션을 확인하고, `GET /api/trademarks`는 FastAPI로 전환할 수 있습니다.

확장 워크스페이스에서는 등록 상표 이름, 전체 이미지, 선택 영역, 문자와 심벌, 저장한 구성요소 배치로 검색합니다. 승인된 공보 파일은 출처와 함께 반입해 기존 감시 상표와 비교하며, 알림은 공동 검토 화면에 표시합니다. [프로젝트 인계](docs/HANDOFF.md) · [검증 기록](docs/VERIFICATION.md)

## 프로젝트 문서

- [v2 모델 아키텍처 개편 및 벤치마크 보고서](docs/MODEL_BENCHMARK_REPORT.md)는 실제 브랜드 357개 DB 기반 LoRA Metric Learning(`R@1 26.9% → 92.9%`), SigLIP 2 다국어 관념 검색, 비엔나 16종 NMS-free DETR 다중·겹침 객체 탐지 개선 결과를 정리합니다.
- [라이선스 및 상용 컴플라이언스 가이드](docs/LICENSES_AND_COMPLIANCE.md)는 Apache-2.0 중심 상용 안전 모델 선정, 데이터셋 저작권 vs 상표권 고지, NVIDIA CUDA / AMD ROCm / CPU 벤더 중립 설치법을 정리합니다.
- [재현형 실제 브랜드 DB (`data/`)](data/README.md)는 GitHub에서 내려받아 회사 PC에서도 1줄 명령으로 동일한 브랜드 DB·SQLite·MongoDB 시드를 복원하는 방법을 안내합니다.
- [맥락과 학습 목표](docs/PROJECT_CONTEXT.md)는 여러 관할의 공보 확인, 정제, 검색, 경보, 공동 검토까지 공부할 흐름과 현재 구현을 기록합니다.
- [실험과 기술 선택 기록](docs/ENGINEERING_LOG.md)은 비교한 방식, 적용한 방식의 비용과 단점, 실패를 재현한 조건, 다음 검증 기준을 설명합니다.
- [프로젝트 인계](docs/HANDOFF.md)는 다음 작업에서 먼저 확인할 실행 경로, 모델 준비, 최근 실측을 연결합니다.

## 저장소 받기

```powershell
git clone https://github.com/dpqksr5501/TRADEMARK_INTELLIGENCE_LAB.git
cd TRADEMARK_INTELLIGENCE_LAB
```

## 사이트에서 시작하기

확장 서버(`--with-lab`) 실행 후 [로컬 사이트](http://127.0.0.1:18080/)에 로그인하면 분석 홈이 열립니다.

- **예제 분석**을 누르면 겹친 도형이 열립니다. 오른쪽 목록에서 **고리**, **마름모**, **별**을 누르면 추정 윤곽이 바뀝니다. **도안 파일 분석**으로 같은 분석을 직접 해볼 수 있습니다.
- **사진 객체 분석**에서 사람·차량 등 실사진을 분석합니다. **등록 상표 검색**에서는 이름·이미지·구성요소로 예제 등록부를 검색합니다.
- 검색 결과의 미리보기에서 해당 상표를 편집기로 열 수 있습니다. **등록부**는 새 상표를 등록하는 곳입니다.

[겹친 도형 평가와 한계](docs/MONO_SHAPES.md)

**상표 검색 → 이미지 → 문자와 도형 함께**에서 등록 이름·판독 문자·심벌을 함께 비교할 수 있습니다. 국내 실제 로고, 미사용 프로젝트, 한 색으로 겹친 도형의 적중률과 90% 목표 판정은 [검색·객체 인식 검증 보고서](docs/MODULE_COMPARISON.md)에 있습니다.

```text
                        source PHP 127.0.0.1:18081
브라우저 -> Nginx                                 -> MongoDB 127.0.0.1:18083
          127.0.0.1:18080 target PHP 127.0.0.1:18082
```

`source`와 `target`은 별도 폴더에 배포한 PHP 프로세스입니다. 프록시는 한 번에 한 환경으로 요청을 보냅니다. 두 환경은 같은 로컬 MongoDB와 PHP 세션 경로를 사용합니다. 테스트 런타임은 모두 루프백에만 바인딩됩니다. PHP 내장 서버와 로컬 MongoDB의 무인증 구성은 합성 데이터 실습용입니다.

## 준비

- Python 3.10 이상
- PHP CLI와 PHP용 MongoDB 확장
- 로컬 `mongod` 및 `nginx` 실행 파일

Windows에서는 PHP 버전·아키텍처·NTS 여부가 같은 MongoDB DLL을 선택합니다. `verify`로 확인한 조합은 PHP 8.5.13 x64 NTS, PHP MongoDB 2.5.9, MongoDB Community 8.0.38, Nginx 1.31.10입니다. [PHP Windows 다운로드](https://www.php.net/downloads.php?os=windows&osvariant=windows-downloads) · [MongoDB 확장 설치](https://www.php.net/mongodb.installation) · [MongoDB Community](https://www.mongodb.com/try/download/community) · [Nginx 다운로드](https://nginx.org/en/download.html)

## 실행과 전환

실행 파일이 `PATH`에 있고 PHP에서 MongoDB 확장이 활성화됐으면 저장소 루트에서 실행합니다.

```powershell
python .\scripts\lab.py run
```

휴대용 Windows 바이너리는 직접 지정할 수 있습니다. 아래 경로는 설치한 위치로 바꿉니다.

```powershell
python .\scripts\lab.py run --php 'C:\lab\php\php.exe' --php-extension 'C:\lab\php\php_mongodb.dll' --mongod 'C:\lab\mongo\mongod.exe' --nginx 'C:\lab\nginx\nginx.exe'
```

1. 출력된 로컬 패스워드 파일을 열어 `http://127.0.0.1:18080/`에서 로그인합니다. 샘플 `LAB-001`을 등록합니다. 화면의 활성 서버가 `source`인지 확인합니다.
2. `lab>`에 `deploy-target`을 입력합니다. 출력된 대상 미리보기 주소에서 같은 샘플이 조회되는지 확인합니다.
3. `switch`를 입력하고 원래 주소를 새로 고칩니다. `target` 표시를 확인하고 다른 코드로 상표를 하나 등록합니다.
4. `rollback`을 입력하고 같은 주소에서 `source` 표시와 두 상표를 확인합니다. `quit`으로 실습 프로세스를 종료합니다.

`--port`로 시작 포트를 변경하면 연속한 네 포트를 사용합니다. `--state-dir`로 실행 파일의 배포 사본, 로그 및 MongoDB 데이터 폴더 위치를 지정할 수 있습니다. 기본 `run` 상태는 `.lab/run` 아래에 남습니다. 새 실행마다 로그인 비밀번호가 생성되고 기존 합성 데이터는 MongoDB에 유지됩니다.

## 자동 검증

```powershell
python .\scripts\lab.py verify
```

휴대용 바이너리라면 위 실행 예시에서 `run`을 `verify`로 바꿉니다. 검증 스크립트는 격리된 합성 DB에서 실제 HTTP 요청을 보냅니다. 로그인, 유효성 검사, 별도 배포, 전환 전후의 응답 본문, 세션 유지, 전환 후 쓰기와 롤백, 대상 서버 중지 후 복구를 확인합니다. 실행별 로그 경로가 출력됩니다. [검증 결과](docs/VERIFICATION.md)

## FastAPI 읽기 경로

P1에서는 동일한 `GET /api/trademarks`만 FastAPI에서 처리할 수 있습니다. `POST /login`, `POST /trademarks`, HTML과 다른 메서드는 현재 PHP 환경으로 갑니다. Nginx는 내부 요청으로 현재 PHP 서버에 로그인 세션을 확인합니다. 승인한 읽기 요청을 FastAPI에 전달할 때 브라우저 쿠키를 제거하고 실행 시 생성한 내부 토큰을 설정합니다. [Nginx 인증 서브요청](https://nginx.org/en/docs/http/ngx_http_auth_request_module.html)

Python 3.11 이상 환경을 따로 준비하고 필요한 패키지를 설치합니다. Nginx는 `nginx -V` 출력에 `--with-http_auth_request_module`이 포함된 빌드를 사용합니다.

```powershell
python -m venv .lab\read-venv
.\.lab\read-venv\Scripts\python.exe -m pip install -r requirements-read-api.txt
.\.lab\read-venv\Scripts\python.exe .\scripts\lab.py run --with-read-api
```

휴대용 바이너리는 위와 같은 `--php`, `--php-extension`, `--mongod`, `--nginx` 인자를 추가합니다. 시작하면 읽기도 PHP가 처리합니다. `lab>`에서 `switch-read`로 FastAPI를 활성화하고 `rollback-read`로 PHP로 돌아옵니다. 로그인한 브라우저에서 `http://127.0.0.1:18080/api/trademarks`의 JSON과 `X-Lab-Backend` 응답 헤더를 비교할 수 있습니다. FastAPI 프로세스는 기본값으로 루프백 `18084`를 사용합니다.

```powershell
.\.lab\read-venv\Scripts\python.exe .\scripts\lab.py verify-read
```

이 검증은 PHP 응답과 FastAPI 응답의 상태, JSON 본문, 캐시·보안 헤더를 비교합니다. PHP를 통한 신규 로그인·등록, 비로그인 요청 거부, 정상 롤백과 FastAPI 중지 후 PHP 복구도 재현합니다. [검증 결과](docs/VERIFICATION.md)

## 상표 검색과 검토 워크스페이스

Python 3.12 이상 환경에 검색·협업 패키지를 설치한 뒤 `--with-lab`을 사용합니다. 검증 환경은 Python 3.14였습니다. 기존 읽기 API 전환은 `switch-read`와 `rollback-read`로 조작합니다.

```powershell
python -m venv .lab\read-venv
.\.lab\read-venv\Scripts\python.exe -m pip install -r requirements-lab.txt
.\.lab\read-venv\Scripts\python.exe .\scripts\lab.py run --with-lab
```

서버 주소에서 로그인한 다음 **상표 검색 → 이미지**를 엽니다. 부분 검색에서 이미지 위 두 모서리를 누르거나 좌표를 입력해 영역을 고릅니다. 결과의 **미리보기**에서 일치 영역을 확인합니다. `public/lab.html`을 파일로 열면 서버 주소 안내가 나타납니다.

- **이름·이미지 해시.** 이름은 원문, 등록된 다른 표기, 라틴 문자 부호를 정리한 완전 일치, 부분 일치와 편집 유사도로 비교합니다. 예를 들어 `Đăng Quang`은 `Dang Quang`으로도 찾을 수 있습니다. 검색 결과에는 등록 원문과 일치 근거가 표시됩니다. 이미지는 원본 SHA-256, 정규화 픽셀 SHA-256, pHash 거리를 함께 제공합니다.
- **전체·부분 이미지.** `--model-dir`을 지정한 상태에서 DINOv2-S로 색인한 이미지를 검색합니다. 부분 검색 좌표는 방향을 보정한 이미지 기준 `x0,y0,x1,y1`입니다. 저장된 전체 벡터나 같은 ROI를 요청하면 추론 없이 재사용합니다. 수동 ROI 입력과 연결 요소를 이용한 영역 추천을 지원합니다.
- **이미지 검색 메모리 예산.** 전체·부분·문자와 도형 검색은 저장된 특징을 버전별로 읽어 재사용합니다. `LAB_SEARCH_CACHE_MIB`로 프로세스당 예산을 바꾸고, `0`이면 MongoDB에서 블록 단위로 읽습니다. `LAB_SEARCH_REFRESH_SECONDS`의 기본값은 60초이며 정상 등록·영역 수정·가져오기는 다음 검색 때 반영됩니다. [속도와 순위 비교](docs/SEARCH_RESEARCH.md#로컬-검색-색인과-갱신)
- **공동 검토.** 같은 방의 접속자와 커서를 실시간으로 표시합니다. 상태·메모는 MongoDB에 저장하고, 예상 revision이 달라지면 다시 불러올 수 있게 충돌을 표시합니다. 방 이름은 합성 데이터 실습용으로 자유롭게 정합니다.

### 선택 CPU 모델 준비

**상표 검색 → 구성요소**에서 저장된 구성요소 이름을 입력하면 같은 상표 안의 반복된 도형도 각각의 위치로 열립니다. **두 구성요소의 배치로 찾기**를 열면 삼각형이 십자 왼쪽에 있는 도안처럼 위치 조건을 지정할 수 있고, 미리보기에 두 영역이 함께 표시됩니다. 좌우·상하는 영역 중심을, 겹침은 영역 사각형의 교차 면적을 기준으로 합니다. **편집 → 단색 도형 후보 찾기**에서 제안된 영역을 확인해 추가하거나, 직접 영역을 그리고 한국어 이름을 입력할 수 있습니다.

**사진 분석 → 분석 정밀도 → 혼잡 장면**은 같은 Small 가중치를 640픽셀 입력으로 한 번 실행한다. **낮은 점수 후보 포함**로 후보를 펼칠 때 추가 추론은 발생하지 않는다. 경계를 보고 싶다면 아래 명령에서 별도 폴더 `rf-detr-seg-small`과 저장소 `Roboflow/rf-detr-seg-small`, revision `f4dbd7b1421861b638a68ceb50dbde7d64395307`을 사용한다. 사진에서 객체를 선택하면 해당 인스턴스의 마스크가 나타난다. [실측 결과](docs/SEARCH_RESEARCH.md#혼잡-장면과-보이는-경계)

상단 **사진 분석**에서 샘플을 분석하거나 사진을 선택하면 한 번의 추론으로 여러 객체의 범주·점수·위치를 표시합니다. 번호 목록이나 사진을 눌러 객체를 선택하고, **선택 객체로 상표 검색**를 누르면 선택한 내용으로 시각 검색을 실행합니다. **편집**에서 등록 코드를 열면 이미지 교체, 영역 추가·수정·삭제, 확대와 저장이 가능합니다. 같은 기록을 두 사람이 편집하면 저장 전에 버전을 확인합니다. **공동 검토**를 열 때 협업 연결을 시작합니다.

실사진 시험에서는 겹친 객체 인식에 RF-DETR Small이 가장 적합했습니다. 아래 명령은 한 모델만 받습니다. 가벼운 구성은 저장소 ID를 `Roboflow/rf-detr-nano`, revision을 `9f201577d9415f0378084748d27e68586e6b3600`으로 바꾸고 별도 모델 폴더를 사용합니다. 사진 탐지만 필요하면 `--photo-detector-dir`만, 이름·해시 검색만 필요하면 두 모델 인자를 모두 생략합니다. [모델 비교](docs/SEARCH_RESEARCH.md#실사진-다중-객체-인식)

```powershell
$detector = '.\.lab\models\rf-detr-small'
$id = 'Roboflow/rf-detr-small'
$revision = '3bdc465063270f99769da5a1b4c00c68bd2d439d'
New-Item -ItemType Directory -Force -Path $detector | Out-Null
foreach ($file in @('config.json', 'preprocessor_config.json', 'model.safetensors')) {
    curl.exe --fail --silent --show-error --location --output (Join-Path $detector $file) "https://huggingface.co/$id/resolve/$revision/$file"
    if ($LASTEXITCODE -ne 0) { throw "Download failed for $file" }
}
# 아래의 CPU 패키지·DINOv2-S 준비 후 실행
.\.lab\read-venv\Scripts\python.exe .\scripts\lab.py run --with-lab --model-dir .\.lab\models\dinov2-small --photo-detector-dir $detector
```

웹 AI의 기본값은 CPU 스레드 최대 4개와 추론 프로세스 1개입니다. 첫 요청에서 모델을 읽고 60초 동안 추론이 없으면 프로세스를 종료합니다. `--cpu-threads 2`, `--ai-idle-seconds 30`처럼 조절할 수 있습니다. 기존 코드·저장 영역의 호환 벡터 조회에는 워커를 기동하지 않습니다. 검색과 편집에 쓰는 데이터 및 모델은 로컬에 둡니다.

CPU용 PyTorch와 torchvision을 설치합니다. Meta의 Apache-2.0 DINOv2-S 모델은 고정 revision의 safetensors와 설정 두 개만 준비합니다. 실행 시 앱은 로컬 파일과 SHA-256을 확인하고 CPU에서 동작합니다. [DINOv2-S 체크포인트](https://huggingface.co/facebook/dinov2-small/tree/ed25f3a31f01632728cabb09d1542f84ab7b0056) · [PyTorch CPU 설치](https://pytorch.org/get-started/previous-versions/)

```powershell
$python = '.\.lab\read-venv\Scripts\python.exe'
& $python -m pip install torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cpu
& $python -m pip install -r requirements-vision.txt
$model = '.\.lab\models\dinov2-small'
$revision = 'ed25f3a31f01632728cabb09d1542f84ab7b0056'
New-Item -ItemType Directory -Force -Path $model | Out-Null
foreach ($file in @('config.json', 'preprocessor_config.json', 'model.safetensors')) {
    curl.exe --fail --silent --show-error --location --output (Join-Path $model $file) "https://huggingface.co/facebook/dinov2-small/resolve/$revision/$file"
    if ($LASTEXITCODE -ne 0) { throw "Download failed for $file" }
}
& $python .\scripts\lab.py run --with-lab --model-dir $model
```

문자와 심벌 검색 또는 `whole-symbol` 감시에 필요한 PP-OCRv5 모델 배치와 기존 색인의 백필 절차는 [모델 준비](docs/HANDOFF.md#선택-모델-준비)에 있습니다.

### 로컬 파일 등록과 감시

서비스가 실행 중인 상태에서 다른 터미널을 열어 합성 상표와 영역 좌표를 생성하고 가져옵니다. 서비스와 작업 CLI에 같은 모델 경로를 사용하면 임베딩까지 색인합니다. 해시만 사용할 때는 모델 인자를 생략합니다. `--port`를 바꿨다면 MongoDB의 포트는 시작 포트에 3을 더한 값입니다. 기본 명령은 `trademark_lab` DB를 사용합니다.

```powershell
$python = '.\.lab\read-venv\Scripts\python.exe'
$model = '.\.lab\models\dinov2-small'
& $python -m read_api.fixtures .lab\fixtures
& $python -m read_api.jobs watch orbit
& $python -m read_api.jobs --model-dir $model enqueue .lab\fixtures\manifest.json
& $python -m read_api.jobs --model-dir $model worker
& $python -m read_api.jobs status
& $python -m read_api.jobs alerts
```

파일은 매니페스트 디렉터리 아래의 PNG·JPEG·WebP를 사용합니다. 완료한 작업은 같은 내용·모델로 재등록해도 반복 실행되지 않습니다. 워커가 중단되면 기본 120초 임대 만료 이후 `worker`에서 이어갑니다. 워크스페이스의 가져오기 기록에서 이름 감시와 이미지 감시 결과를 볼 수 있습니다.

각 상표 항목의 선택 필드 `"aliases": ["Đăng Quang", "ดาวสมุทร"]`에는 공식 자료나 검토자가 확인한 다른 표기를 최대 8개 입력합니다. 이 필드가 있으면 해당 상표의 다른 표기 목록을 갱신하며, 빈 배열은 목록을 비웁니다. 표기를 생략한 매니페스트는 현재 목록을 사용합니다. 이름 검색과 감시 규칙은 등록된 다른 표기를 함께 확인합니다. 동작 중인 OCR 모델의 사용 가능 언어는 모델 구성에 따릅니다.

### 공보 파일과 이미지 감시

승인받은 공보나 반입 파일은 일반 `code` 필드 대신 출처를 기록할 수 있습니다. 출원번호는 문자열로 입력해 앞의 `0`을 보존합니다. 아래 URL은 로컬 실습용입니다.

```json
{"trademarks":[{"name":"샘플 도안","image":"sample.png","source":{"office":"VN","application":"0007","publication":"TEST-01","url":"https://example.test/publications/01"}}]}
```

감시할 상표 이미지를 먼저 색인한 뒤 `watch-image`로 등록합니다. 아래 값은 실습용 비교 점수입니다. `whole-symbol`은 전체와 심벌을 비교하며, 미리 색인된 감시 이미지와 워커의 OCR 모델 설정이 필요합니다. `--mode whole`은 기본값이며 DINOv2-S 전체 벡터를 비교합니다. 같은 상표 코드의 감시 규칙은 다시 등록하면 갱신됩니다.

```powershell
& $python -m read_api.jobs --model-dir $model watch-image SYN-01 --mode whole-symbol --min-score 0.90
& $python -m read_api.jobs --model-dir $model enqueue .lab\incoming\manifest.json
& $python -m read_api.jobs --model-dir $model --wordmark-model-dir .lab\models worker
```

비교는 새로 가져온 도안과 감시 대상으로 등록된 DB의 상표 사이에서 실행됩니다. 같은 도안 쌍의 경보는 모델·검색 방식·이미지 내용별로 중복을 제거합니다. 필요한 버전의 벡터가 없으면 가져오기 기록에 비교 불가 건수를 표시합니다. 출처, 버전 충돌, 5개국 공보를 연결할 때의 범위는 [수집·이미지 감시 연구 기록](docs/SEARCH_RESEARCH.md#공보-수집과-이미지-감시)을 참고하세요.

### 통합 검증

다른 실습 서버를 종료한 상태에서 실행합니다. `--browser`에는 설치된 Chromium 계열 브라우저를 지정합니다. 브라우저 컨텍스트 두 개에서 독립 로그인, 커서, 검토 상태 충돌과 복구를 확인하고, 파일 작업 중단과 CPU 검색을 함께 검증합니다. `--model-dir`을 생략해 모델 없는 경로도 검사할 수 있습니다.

```powershell
$python = '.\.lab\read-venv\Scripts\python.exe'
& $python -m pip install playwright==1.65.3
& $python .\scripts\lab.py verify-lab --model-dir .lab\models\dinov2-small --browser 'C:\Program Files\Google\Chrome\Application\chrome.exe'
& $python -m scripts.benchmark_search .lab\models\dinov2-small
```

[통합 검증 결과](docs/VERIFICATION.md) · [모델·연구 선택 근거와 측정](docs/SEARCH_RESEARCH.md) · [UI 레퍼런스와 자산 출처](docs/DESIGN_AND_PROVENANCE.md)

### 합성 DB 백업·복원 실습

공식 MongoDB Database Tools의 `mongodump`와 `mongorestore`를 `PATH`에 준비합니다. 이 예제는 별도 로컬 포트와 상태 폴더에 소스·대상 MongoDB를 띄워, 같은 아카이브를 빈 대상 네임스페이스에 두 번 복원합니다.

```powershell
python -m scripts.verify_backup --port 18144 --model-dir .lab/models/dinov2-small
```

실행 파일을 직접 지정하려면 `--mongod`, `--mongodump`, `--mongorestore`를 사용합니다. [복원 검증 기록](docs/VERIFICATION.md#격리된-mongodb-백업복원)

## 라이선스

프로젝트 코드는 [MIT](LICENSE)를 따릅니다. 사진과 외부 아이콘을 사용한 보고서 그림에는 해당 저작물의 조건이 적용됩니다. [외부 자산 고지](docs/THIRD_PARTY_NOTICES.md)

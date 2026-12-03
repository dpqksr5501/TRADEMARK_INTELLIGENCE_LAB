# 로컬 이전 검증 결과

별과 자동차의 최신 전후 비교에서는 실제 Chrome에서 전시장 자동차를 다시 검색했다. 탐지된 자동차를 선택하면 자동차, 같은 좌표를 수동 입력하면 사람이 1위였다. 검색 응답의 실제 좌표·임베딩 호출 횟수·1위 코드와 점수를 독립 계산과 대조했다. 아래 자동차 실패 사례는 이 수정 전의 기록이다. [동일 자료 Florence-2 비교와 검증 결과](STAR_AND_CAR_EVALUATION.md)

## 업무 홈과 단색 도형 분석

모델을 설치한 구성과 모델 파일이 없는 구성에서 각각 Chrome과 실제 PHP·FastAPI·MongoDB를 실행했다. 데스크톱과 320px 모바일에서 로그인 → 홈 상표명 검색 → 등록 결과, 홈 등록 목록 → 해당 상표 편집, 예제 분석 → 도형별 윤곽 전환 → 구성요소 검색 → 편집을 확인했다. 이미지 임베딩을 사용할 수 있을 때는 선택한 도형의 좌표가 실제 부분 검색 API에 전달되는지도 확인했다. 빈 이미지, 세션·CSRF, 변경된 픽셀 버전, 키보드 본문 이동, 가로 넘침을 검사했다. 완전 구성에서는 실사진 업로드·검색을 포함한 axe-core 4.11.1 자동 검사 11개 화면 상태에서 위반 0건이었다. 실제 직원 사용성 인터뷰는 별도 검증이 필요하다. [도형 분리와 이름 평가](MONO_SHAPES.md)

같은 변경본의 격리 환경에서 P0의 서버 이전·롤백, P1의 읽기 경로 전환·롤백도 다시 실행했다. 각 롤백 뒤에 같은 로그인 세션에서 등록 데이터를 읽었다.

실사진 두 장의 브라우저 경로에서는 사람·자동차 탐지 위치의 IoU가 각각 0.9094, 0.8679였다. 선택한 영역을 DINOv2-S로 다시 검색했을 때 사람은 1위가 같은 범주였고 자동차는 사람 이미지가 1위였다. 이 검사는 입력부터 미리보기까지 연결되는지 검증하며, 객체 탐지 적중과 유사 이미지 검색 순위는 따로 해석해야 한다.

## 구성요소 편집과 혼잡 장면

Chrome에서 겹치는 두 영역에 같은 한국어 이름을 저장하고 다시 열었다. 구성요소 검색은 같은 상표에 대해 두 결과를 반환했고, 각 미리보기에 해당 영역이 표시됐다. 등록된 원본의 픽셀 해시는 이름 변경 전후에 일치했다. 이름만 바꿔도 이전 편집 버전으로 저장하면 HTTP 409로 충돌을 반환했다. 레거시 문서의 읽기, 임베딩 서비스가 없는 상태에서의 영역 편집과 이후 벡터 복구도 실제 MongoDB에서 확인했다.

실사진 업로드, 분석 결과에서 선택한 박스의 부분 검색, 혼잡 장면 해상도 전환, 낮은 점수 후보 토글을 실제 브라우저로 확인했다. 마스크 모델 구성에서는 선택한 객체의 PNG를 Chrome에서 디코딩했다. 모델별 비용과 겹침·경계 정확도는 [실사진 측정](SEARCH_RESEARCH.md#혼잡-장면과-보이는-경계)에 기록했다.

```powershell
python -m pip install psutil==7.2.2
python -m scripts.compare_photo_detectors .lab/openimages/manifest.json .lab/models/rf-detr-small .lab/small-640.json --high-detail
python -m scripts.compare_photo_detectors .lab/openimages/manifest.json .lab/models/rf-detr-seg-small .lab/seg-small.json
python -m scripts.benchmark_photo_masks .lab/openimages/manifest.json .lab/models/rf-detr-seg-small .lab/visible-masks.json
```

마지막 명령은 공식 사이트의 `test-masks-0.zip`부터 `test-masks-3.zip`까지를 매니페스트와 같은 폴더에서 읽는다. 원본 사진과 마스크 묶음은 저장소 밖에 두고 결과 수치와 이미지 ID를 기록했다. [Open Images 배포 페이지](https://storage.googleapis.com/openimages/web/download_v7.html)

도안 성능은 자체 생성한 48장도 다시 실행해 확인했다. 자동 영역과 6개 참조 도형의 DINOv2-S 이름 후보 1위가 함께 맞은 수는 103/144였다. 색이 다른 겹침은 14/18, 같은 색의 겹침은 2/18이었다. 후자에서는 18개 중 3개만 박스 IoU 0.5를 넘겨 영역 분리가 먼저 실패했다. 편집기의 겹치는 영역과 이름 수정은 이 실패를 사람이 복구하는 경로다. [조건별 측정값](object-region-benchmark.json)

구성요소 검색 후 원본이나 이름이 바뀌면 이전 버전에 대한 이미지 미리보기 요청은 HTTP 409를 반환한다. 예제 상표의 `triangle`을 검색해 3개 영역과 그 미리보기를 실제 데모에서 확인했다. 기본 모델의 Chrome 검증 7개 화면에서 설정한 axe WCAG A/AA 규칙 위반은 0건이었다. 모델 없이 실행한 구성에서도 구성요소 검색과 편집이 통과했다.

## P0 · PHP 실행 환경 이동

2026-12-03 KST에 Windows 로컬 환경에서 `scripts/lab.py verify`를 실제 실행했습니다. 런타임은 PHP 8.5.13 x64 NTS, PHP MongoDB 확장 2.5.9, MongoDB Community 8.0.38, Nginx 1.31.10, Python 3.14입니다.

| 확인 항목 | 관측 결과 |
|---|---|
| 기존 PHP 환경 | Nginx를 통해 로그인 후 `LAB-001` 등록 성공(303), JSON 조회 성공(200) |
| 앱 검증 | 미인증 조회·등록 401, 잘못된 폼 토큰 403, 중복 등록 409, 빈 이름 422 |
| 별도 PHP 배포 | `target` 직접 연결에서 `source`와 동일한 조회 JSON. 이때 Nginx는 여전히 `source`로 라우팅 |
| Nginx 전환 | 같은 주소에서 PHP의 `X-Lab-Backend`와 Nginx의 `X-Lab-Upstream`이 `target` 및 `127.0.0.1:18082`로 바뀜. 로그인 세션이 이어졌고 `LAB-002`가 등록됨 |
| 정상 롤백 | 두 헤더가 `source` 및 `127.0.0.1:18081`로 돌아왔으며, 같은 세션에서 두 상표 조회 |
| 대상 중지 후 롤백 | 두 번째 전환에서 `target`을 중지하자 Nginx가 HTTP 504를 반환. 수동 롤백 후 HTTP 200과 두 상표를 확인 |

대상 중지 시 Nginx 오류 로그에 업스트림 연결 시간 초과(WinSock 10060)가 기록됐습니다. 검증은 실행 환경에 따라 발생 가능한 502 또는 504와 실제 대상 업스트림을 확인합니다. 롤백 테스트는 이후 실제 조회 응답과 데이터를 다시 비교합니다.

사용자 실행 경로인 `scripts/lab.py run`에서도 `deploy-target`, `switch`, `rollback`, `quit`을 순서대로 실행했습니다. 활성 서버 표시가 `source → target → source` 순서로 바뀌었고 종료 후 해당 실습 프로세스가 종료된 것을 확인했습니다.

두 PHP 환경은 같은 Windows 호스트에서 서로 다른 프로세스·포트·배포 폴더로 실행됐습니다. MongoDB 인스턴스와 로컬 세션 경로는 공유했습니다. 물리 호스트 간 이동, 데이터베이스 복제나 이전, 실제 DNS·TLS, 회사 운영 환경은 이번 실측의 범위 밖입니다.

## P1 · FastAPI 읽기 경로 전환

2026-12-03 KST에 기존 Windows 런타임과 FastAPI 0.165.0, PyMongo 4.20.2, Uvicorn 0.55.0으로 `scripts/lab.py verify-read`를 실행했습니다. 외부에서 보이는 실습 URL은 `http://127.0.0.1:18080/api/trademarks`입니다.

| 확인 항목 | 관측 결과 |
|---|---|
| 조회 응답 | PHP와 FastAPI 모두 200. 빈 결과, 상표 코드 정렬, 한국어와 슬래시를 포함한 JSON 바이트, 콘텐츠 타입·캐시·보안 헤더가 일치 |
| 로그인 권한 | 기존 PHP 로그인 세션으로 FastAPI 조회 성공. 익명·잘못된 세션은 기존과 같은 401 JSON. Nginx 앞에서 내부 토큰을 임의로 보낸 요청도 401 |
| 내부 경로 | FastAPI 직접 조회는 승인 증빙 없이 401. PHP 세션 확인 경로에 직접 접근하면 404 |
| 전환 범위 | `GET /api/trademarks`만 `X-Lab-Backend: fastapi`. POST·HEAD와 인코딩된 다른 경로는 PHP에서 이전과 같은 404. 신규 로그인과 등록은 PHP에서 303, 등록한 상표는 FastAPI에서 바로 조회 |
| 정상 롤백 | 같은 URL에서 PHP 응답 헤더가 돌아왔으며, 같은 세션으로 새로 추가한 상표까지 조회 |
| FastAPI 중지 | 조회 HTTP 504 재현. PHP 화면은 200. Nginx에서 읽기 경로를 PHP로 되돌린 후 동일한 조회 응답과 로그인 권한 복구 |

Python 패키지를 설치하지 않은 기본 실행 환경에서 P0 `verify`를 다시 통과했습니다. P1 수동 명령 `switch-read`와 `rollback-read`에서도 읽기 서버가 `php → fastapi → php`로 바뀌고, PHP 서버는 `source`를 유지했습니다.

Nginx와 FastAPI 사이의 내부 토큰은 이 루프백 실습에서 프로세스를 구분하기 위해 실행할 때마다 생성합니다. 운영 환경에 배포할 경우 실제 인증과 서비스 간 신뢰 경계를 별도로 검토합니다.

## P1 · 검색, 작업 복구, 실시간 검토

2026-12-03 KST에 CPU 모델 경로와 모델 없는 경로에서 `verify-lab`을 각각 실행했습니다. nginx·PHP·FastAPI·MongoDB와 실제 Chrome 브라우저의 독립 로그인 세션 두 개를 사용했습니다. 모든 실데이터 대신 생성 코드로 만든 자체 합성 상표 6종을 사용했습니다.

| 검증 | 관측 결과 |
|---|---|
| 이름·해시 | 대소문자 정규화 정확 일치, 오타 유사 검색, 같은 파일 SHA-256과 다시 저장한 PNG의 동일 픽셀·pHash 거리 0 확인 |
| 실제 CPU 모델 | 새 이미지 업로드의 DINOv2-S 호출 1회, 저장된 전체·부분 벡터 조회 호출 0회. 신규 수동 ROI와 1픽셀 너비 ROI는 CPU 호출 1회로 검색 |
| 부분 검색 | 결과 코드 중복 제거와 일치 영역 반환. 손상 이미지, 4096픽셀 초과 입력, 범위 밖 ROI 거부 확인 |
| 모델 없는 경로 | 이름·해시·검토 기능 작동. 벡터 요청에는 명시적으로 503 반환 |
| 입력 및 권한 | 익명 401, 변형 요청에서 폼 토큰 누락 403, 세션이 있어도 다른 Origin의 WS 연결 403 |
| 자동화·복구 | 매니페스트를 두 번 등록해 작업 1개 유지. 첫 상표와 알림을 기록하고 체크포인트 전 워커를 중지. 임대 만료 후 다른 워커가 완료해 상표 6개와 고유 알림 6개 확인 |
| 공동 검토 | 두 로그인 세션의 접속·커서 동기화. 이전 revision 제출은 409. 다른 방은 별도의 접속 상태와 메모를 반환했고, 다시 접속했을 때 저장한 메모가 복원됨 |
| 기존 기능 회귀 검사 | P0 서버 전환·롤백과 P1 읽기 API 전환·롤백을 다시 통과 |

대용량 PNG의 Base64 업로드 과정에서 최초 검증 시 일반 PHP의 16KiB 본문 제한이 내부 인증 서브요청에도 적용돼 Nginx 500이 발생했습니다. Nginx 로그에서 인증 서브요청의 413을 확인한 뒤, 본문을 전달하지 않는 내부 인증 위치에 이미지 API와 같은 최대 5MiB를 설정했습니다. 큰 PNG와 변형·유효성 요청을 다시 실행했고, 일반 PHP 경로의 16KiB 제한을 유지했습니다.

정량 측정은 합성 상표의 영역 실험과 무작위 벡터 행렬을 대상으로 했습니다. [연구 선택 근거와 측정](SEARCH_RESEARCH.md) · [측정 원본](search-benchmark.json)

## UI 개편과 반복 검증

2026-12-03 KST에 격리된 로컬 DB로 `verify`, `verify-read`, `verify-lab`을 실행했습니다. `verify`와 `verify-read`에서 실제 업스트림을 중지해 504를 재현하고 PHP 세션과 데이터가 있는 같은 URL로 롤백했습니다. CPU 모델이 있는 Chrome과 모델 없는 Edge에서 통합 검증을 실행했고, 실제 열어 둔 데모를 Chrome 158.0.8127.89와 Firefox 159.0으로 확인했습니다.

| 확인한 흐름 | 관측과 결과 |
|---|---|
| 검색 경쟁 상태 | 두 요청의 응답 순서를 뒤집자 이전 화면에서 오래된 결과가 새 결과를 덮었습니다. 수정 후 두 번째 요청이 첫 번째 요청을 취소하고 최신 결과를 유지합니다. 무관한 문자열에서는 빈 결과를 표시합니다. |
| 공동 검토 | 저장 응답을 잠시 지연시키면 이전 화면에서 그사이 작성한 메모가 사라졌습니다. 수정 후 추가 작성분을 초안으로 남겼고, 방 이동 확인 취소와 다른 사용자의 revision에 맞춰 초안을 보존한 뒤 재저장하는 흐름도 확인했습니다. |
| 색인 이미지 교체 | 검색 전에 이미지를 바꿔 기존 픽셀 식별자로 검색하면 409와 다시 불러오기 안내가 나옵니다. 같은 이미지 버전으로 복원한 뒤 동일 요청이 성공합니다. 보호된 이미지에는 `private, no-store`를 설정했습니다. |
| 화면·폼 | 기존 320px 화면은 문서 폭이 382px였습니다. 수정 후 320·390·768·1440px에서 가로 스크롤이 없었습니다. 잘못된 암호는 401의 폼 오류를 표시하고 암호 필드에 초점을 둡니다. 중복 상표 코드는 409를 유지하며 입력한 이름을 다시 표시합니다. |
| 부분 검색 | 터치 두 점 선택과 키보드 좌표 입력, 안 되는 좌표의 오류와 초점, EXIF 회전 JPEG의 방향 보정, 새 ROI의 CPU 호출과 저장 ROI 캐시를 확인했습니다. Preview에는 질의와 일치 영역을 나란히 표시하고 닫으면 원래 버튼에 초점이 돌아갑니다. |
| 접근성·외부 호출 | axe-core 4.11.1의 WCAG A/AA 관련 자동 검사 세 가지 상태 및 실제 비교 화면에서 위반 0건을 관측했습니다. 마지막 비교 화면은 Chrome과 Firefox에서 추가 검토 표시도 0건이었습니다. 이 브라우저 흐름의 앱 HTTP 요청은 모두 로컬 주소로 갔습니다. 실물 모바일 장비와 실제 스크린 리더는 이 실행 범위에 포함되지 않았습니다. |
| 종료와 세션 복구 | 쿠키를 제거한 뒤 401과 다시 로그인 링크를 확인했습니다. QA 전용 루프백 포트가 반환됐고 실습 데모는 원래 포트에서 응답합니다. |

## 실사진 워크스페이스와 자원 수명

Chrome에서 RF-DETR Small과 DINOv2-S를 켜고 실제 Nginx·PHP 세션·FastAPI·MongoDB를 경유했다. 이름 검색 첫 화면에서는 협업 WebSocket, 검토 메모, 가져오기 알림 요청이 0건이었다. Edge에서는 두 모델을 끈 상태로 이름·해시 검색과 편집·공동 검토를 실행했다. 320px 화면에서 가로 넘침을 검사했고 Chrome의 파일 진입·데스크톱 검색·편집·자연 사진 분석·좁은 화면 검색·사진 부분 검색에서 axe 4.11.1의 해당 WCAG 자동 규칙 위반은 0건이었다.

- 자전거 폴로 예제의 **Analyze sample photo** 요청 1건에서 Small의 인스턴스 후보 21개가 반환됐다. 실제 사진을 파일 선택기로 열 때도 선택 1회로 같은 결과를 얻었다. 사람·자전거가 각각 2개 이상 반환되는지, 번호와 목록이 대응하는지, 선택한 박스가 다음 부분 검색 요청에 그대로 전달되는지 확인했다. 후보 수는 모델 출력 개수다.
- 사람·자동차 실사진을 각각 업로드해 박스·범주 적중을 확인했다. 목표 박스와의 IoU는 0.9094와 0.8679였다. 선택 영역 검색은 48개의 실사진 참조와 합성 상표를 함께 색인한 DB에서 검증했다. 자동차 질의의 시각 유사도 1위는 사람 참조 사진이었다. 브라우저의 상위 결과 코드·점수가 같은 crop에서 독립 계산한 코사인 순위와 일치했다.
- **Editor**에서 영역을 추가해 저장한 후 새로 열어 좌표를 확인하고, 좌표 수정과 삭제를 실행했다. 열어 둔 편집 초안은 화면을 오가도 유지된다. 검토 방의 초안 충돌·재접속 및 PHP 로그인과 중복 등록 회귀도 재검증했다.
- P0에서 Nginx로 PHP 환경을 전환하고 롤백한 뒤 세션과 양쪽 쓰기가 유지됐다. P1에서 `GET /api/trademarks`를 FastAPI로 전환한 뒤 PHP와 응답 바이트·인가 결과를 대조했다. FastAPI 정지 후 504를 확인하고 PHP로 롤백해 200을 복구했다.

### 메모리와 지연

Windows에서 기본 4 CPU 스레드·60초 유휴 설정으로 AI 워커가 매번 새로운 PID로 시작하고 종료되는 두 주기를 관측했다. 이름·해시·기존 벡터 검색 직후 API 작업 집합은 79.45MiB였다. 사진 탐지 중 약 598~600MiB, 워커 종료 뒤 82.02MiB와 82.61MiB였다. 최초 HTTP 요청은 각각 4.64초와 3.85초, 웜 요청 각 6회의 p95는 298ms와 518ms였다. 소표본 지연값에는 장비의 다른 작업 영향이 포함된다. [API 실측](local-ai-profile.json)

별도 실행에서 사진 탐지 후 새 crop의 DINOv2-S 추론 1회까지 실행했다. 실습 런처와 PHP·MongoDB·Nginx·Python·콘솔 자식 프로세스 전체의 Windows 작업 집합 합계는 유휴 357.69MiB, 100ms 간격 관측 최대 961.83MiB, 모델 해제 후 357.72MiB였다. 브라우저·시스템 캐시는 제외했고 공유 페이지가 중복 집계될 수 있다. 이 변경은 AI 네이티브 메모리의 수명을 워커 프로세스에 묶은 구조적 개선이다. 장기 다중 사용자 부하와 OS 절전·복귀는 검증 범위 밖이다. [전체 실습 프로세스 실측](stack-memory-profile.json)

### 재현

데이터 준비 스크립트에 Open Images 공식 test·validation bounding box CSV, 이미지 메타데이터 CSV와 boxable 클래스 표를 제공한다. `scripts.prepare_openimages_eval`이 고정 시드의 매니페스트와 사진을 만든다. 각 고정 모델 디렉터리에 대해 아래 실험을 독립 프로세스로 실행한다. [데이터 다운로드](https://storage.googleapis.com/openimages/web/download_v7.html)

```powershell
python -m scripts.prepare_openimages_eval .lab/openimages --output .lab/openimages/manifest.json
python -m scripts.compare_photo_detectors .lab/openimages/manifest.json .lab/models/rf-detr-small .lab/small-report.json
python -m scripts.benchmark_real_photos .lab/openimages/manifest.json .lab/models/dinov2-small .lab/models/resnet-18 .lab/models/rtdetr-r18 --output .lab/retrieval-report.json
```

`verify-lab`에서 `LAB_REAL_PHOTO_MANIFEST`와 `LAB_REAL_PHOTO_REPORT`를 위 매니페스트 및 retrieval 보고서 절대 경로로 설정하면 사진 브라우저 검증도 실행한다. 자원 측정은 QA 환경에 `psutil==7.2.2`를 설치하고 `LAB_PROFILE_RESOURCES=1`을 설정한다.

## 격리된 MongoDB 백업·복원

MongoDB Community 8.0.38을 루프백 `18144`, `18145`에 각각 띄웠습니다. MongoDB Database Tools 100.20.0 Windows ZIP을 공식 공개키의 OpenPGP 서명으로 검증했고, `mongodump --archive --gzip`과 `mongorestore --nsFrom/--nsTo --stopOnError`로 동일 아카이브를 두 개의 빈 대상 네임스페이스에 복원했습니다. `--drop`을 사용하지 않았습니다. [도구와 서명 검증 절차](https://www.mongodb.com/docs/database-tools/verify/gpg/) · [복원 옵션](https://www.mongodb.com/docs/database-tools/mongorestore/)

- 상표 6건, 색인 이미지 6건, 알림 6건, 작업·감시·검토 기록 각 1건과 컬렉션 인덱스가 두 복원본에 모두 원본과 일치했습니다.
- 복원본의 이름 검색과 저장된 검토 revision 1을 읽었습니다. DINOv2-S 부분 벡터를 재조회했을 때 추론 호출은 0회였습니다. 원본 데이터도 비교했고 양쪽 테스트 인스턴스를 종료했습니다.
- 아카이브는 65,990바이트였고 SHA-256은 `994a1ed0ebfe3e5609c4afed45bd6a6ca3284af51dc27361816f2371226ae810`입니다. 실험은 합성 데이터이고, DB 쓰기가 진행되는 운영 시스템의 일관성, TLS/DNS 전환 및 실제 대상 서버의 복구 시간은 별도 검증이 필요합니다. [재현 스크립트](../scripts/verify_backup.py)
## 공보 반입과 이미지 감시 통합 시험

2026-12-03 KST에 Windows와 로컬 MongoDB·Nginx·PHP·FastAPI, Chrome에서 `verify-lab`을 실행했다. DINOv2-S와 PP-OCRv5를 CPU 스레드 2개로 실행했다. 베트남과 태국에서 출원번호가 같은 합성 레코드가 각각 저장됐고, 다른 도안은 해당 감시 기준을 통과하지 못했다. 작업이 첫 경보를 기록한 직후 종료되도록 한 뒤 임대 만료 후 재실행했다. 비교 건수 3건, 경보 2건이 유지됐고 재시도로 추가 경보가 생기지 않았다. 다음 공보에 동일 출원번호를 다시 넣어도 상표 ID가 그대로였다.

이전 모델로 설정된 감시가 비교 불가로 표시됐고, 동일 도안에 대해 전체·심벌 모드를 활성화하면 그 모드와 버전을 가진 별도 경보가 생성됐다. 로그인한 Chrome에서 관할과 출원번호, 비교 불가 건수, 전체·심벌 점수를 확인했다. `/api/lab/shapes`는 어두운 배경의 얇은 고리에서 이름·박스·PNG 마스크를 반환했다. 기존 로그인, 이미지 전체·부분 검색, 캐시 재사용, 키보드·터치 ROI, 공동 검토 회귀 검사도 통과했다. [통합 테스트 코드](../scripts/verify_features.py) · [공보 반입 규칙과 공개 로고 비교](SEARCH_RESEARCH.md#공보-수집과-이미지-감시)

별도로 `verify-read`를 실행했다. 같은 URL의 응답 본문과 PHP 세션 권한이 FastAPI 전환과 PHP 복귀 후에도 유지됐다. PHP에서 등록한 새 항목은 읽기 전환 양쪽에서 조회됐고, FastAPI를 멈춘 뒤 PHP로 롤백하자 인증된 읽기가 복구됐다.

# 상표 검색 구현 근거와 CPU 실험

단색 상표에서 같은 색의 도형이 겹치는 경우는 별도로 평가했다. 기존 18개와 외부 아이콘으로 합성한 장면에서 이름·위치와 이름·전체 윤곽을 각각 측정했다. [단색 도형의 분리·명명 비교 및 원자료](MONO_SHAPES.md)

## 로컬 검색 색인과 갱신

전체 이미지·부분 영역·문자와 도형 검색은 버전별 float32 벡터를 읽기 전용 블록으로 유지한다. 전체와 부분 검색은 벡터를 한 번에 비교하며, 부분 검색은 상표마다 가장 높은 영역 점수를 사용한다. 문자·도형 검색은 기존 OCR 점수식과 같은 점수를 계산한다. OCR이 더할 수 있는 최대 점수로도 순위에 들 수 없는 행은 이름·이형 조회에서 제외한다. 유사도 동점은 등록 코드로, 상표 안의 영역 동점은 저장 순서로 정렬한다. 이름·해시는 MongoDB에서 제한 크기의 상위 결과만 메모리에 뽑고, 구성요소 검색은 조건에 맞는 결과를 모으면 읽기를 끝낸다. [NumPy 행렬 연산](https://numpy.org/doc/stable/reference/generated/numpy.matmul.html) · [Faiss 정확·근사 색인 비교](https://github.com/facebookresearch/faiss/wiki/Faiss-indexes)

등록과 가져오기, 영역 수정, 벡터 보완은 공용 MongoDB 변경 번호를 갱신한다. 다음 이미지 검색은 번호가 다르면 해당 모델의 색인을 다시 읽는다. 직접 DB를 수정하거나 쓰기 직후 변경 번호 기록이 빠진 경우는 기본 60초 재확인으로 복구한다. 유효 기간을 넘긴 색인은 15초 간격 점검에서 회수한다. 프로세스당 기본 보관 예산은 256 MiB이며 메모리 한도에 닿으면 MongoDB에서 블록 단위로 읽어 같은 순위 계산을 수행한다. 운영 환경에서 즉시 변경 추적이 필요하고 복제본 세트를 사용한다면 변경 스트림을 비교할 수 있다. [MongoDB 변경 스트림 지원 조건](https://www.mongodb.com/docs/manual/changestreams/)

### 2026-12-03 Windows CPU 측정

384차원 합성 벡터를 사용했다. 1만 건 게이트웨이 측정은 PHP 로그인 뒤에 동일한 코드 검색 20개를 두 설정에서 실행했다. 기존 벡터를 사용한 질의이며 이미지 추론 시간은 포함하지 않는다. 색인을 껐을 때는 같은 블록 연산을 쓰면서 MongoDB에서 매번 읽었다.

| 시험 | 중앙값 | p95 |
|---|---:|---:|
| 1만 건 HTTP · 색인 끔 | 263.20 ms | 317.80 ms |
| 1만 건 HTTP · 메모리 색인 | 8.06 ms | 41.13 ms |
| 1만 건 로컬 MongoDB · 기존 문서별 비교, 이전 건수 제한만 해제 | 430.34 ms | 451.75 ms |
| 1만 건 로컬 MongoDB · 메모리 색인 | 1.56 ms | 1.92 ms |
| 10만 벡터 · 메모리 내 계산 | 7.24 ms | 10.19 ms |

HTTP 첫 검색은 243.75 ms였고, 색인을 켜고 끈 두 설정에서 20개 질의의 상위 10개 순위가 같았다. 로컬 MongoDB 비교에서 동시 질의 4개의 p95는 7.97 ms였으며, 1 MiB 한도로 읽기를 강제한 경우도 동일 순위를 반환했다. 1만 건 전체 이미지 색인의 추정 메모리는 15.23 MiB였다. 10만 벡터의 146.48 MiB는 벡터만 계산한 값이다. 실출원 자료에서는 도형마다 저장할 영역 수, OCR 양, 동시 저장 빈도에 따라 비용이 달라진다.

```powershell
python -m scripts.benchmark_image_index
python -m scripts.benchmark_image_index --mongo-uri mongodb://127.0.0.1:18083
```

MongoDB를 지정한 벤치마크는 별도 합성 테스트 DB를 생성한다. 운영 DB와 같은 서버에서 실행하면 서버 자원을 공유한다. 공식 공보 규모에서 RAM·응답 목표를 넘으면 HNSW의 후보 재현율, 8비트 양자화 후 원본 재채점, BSON 벡터 타입의 콜드 로딩을 동일 데이터로 비교한다. ICLR 2026 TurboQuant는 압축 후보이며 기존 384차원 상표 벡터의 후보 누락 여부는 따로 검증해야 한다. [BSON 벡터 규격](https://github.com/mongodb/specifications/blob/master/source/bson-binary-vector/bson-binary-vector.md) · [TurboQuant 논문](https://proceedings.iclr.cc/paper_files/paper/2026/hash/5c802ef38ab6e366c2ea06eee554c088-Abstract-Conference.html)

### 상표 검색 품질

새 모델을 로드하지 않고 전체 도안과 상대 도안의 잘라낸 심벌까지 비교했다. 미사용 CNCF 심벌 검색의 1위는 29/35에서 30/35, 상위 5개는 32/35에서 31/35였고 세로형 1위는 모두 34/35였다. 미등록 8건 중 유사도가 0.90 이상인 건수는 두 방식 모두 2건이었다. 국내 공개 도안의 두 묶음에서도 1위 적중 변화가 없었다. 자동 순위에는 현 방식의 점수식을 사용한다. 다음 모델 비교에는 실제 검토 쌍, 미등록 도안, 흔한 심벌만 공유하는 오경보를 포함하고 회사 권리자와 공개 시점으로 학습·검증 자료를 나눈다. [BMVC 2026 TM-DINOv3 상표 평가](https://www.bmva.org/bmvc/2026/proceedings/papers/paper_01843.html)

## 실사진 다중 객체 인식

### 혼잡 장면과 보이는 경계

같은 실사진 144장, CPU 4스레드, 최대 50개 후보에서 비교했다. 점수 0.35 초과, 정답 범주 일치 및 박스 IoU 0.5 이상을 적중으로 센다. p95는 웜업 후 전처리·추론·박스 디코딩까지의 시간이며, 메모리는 단독 측정 프로세스의 Windows 최고 작업 집합이다.

| 설정 | 다중 객체 적중 | 겹친 쌍 모두 적중 | 같은 범주 겹친 쌍 모두 적중 | 장면 전체 적중 | p95 | 메모리 |
|---|---:|---:|---:|---:|---:|---:|
| Small 512 기본 | 444/564 | 107/190 | 55/106 | 60/110 | 177 ms | 568 MiB |
| Small 640 혼잡 장면 | 453/564 | 111/190 | 62/106 | 60/110 | 291 ms | 591 MiB |
| Seg Small 384 | 429/564 | 100/190 | 51/106 | 53/110 | 205 ms | 607 MiB |

640은 같은 가중치로 입력 해상도를 높여 1회 추론한다. 512 대비 객체 적중률 차이의 95% 구간은 −0.4~+3.3%p, 같은 범주가 겹친 쌍은 +2.0~+12.2%p였다. 다중 장면 110장을 단위로 같은 장면의 두 결과를 함께 재추출한 백분위 부트스트랩(10,000회, seed 20261203)이다. 모델을 비교한 같은 표본이므로 회사 자료에서의 개선 폭은 별도로 측정해야 한다. [512 결과](rf-detr-small-comparison.json) · [640 결과](rf-detr-small-640-comparison.json) · [Seg 결과](rf-detr-seg-small-comparison.json)

**낮은 점수 후보.** 512에서 검토 기준을 0.20 초과로 낮추면 객체 적중이 483/564, 겹친 쌍이 129/190이 된다. 비교 가능한 이미지·범주 조합에서 정답에 대응하지 못한 예측은 150개에서 412개로 늘었다. 개별 정답이 있는 범주만 집계하고 그룹·그림 주석이 있는 이미지·범주 조합은 제외했다. 중복과 위치 오류를 따로 기록했다. 화면은 기본 결과를 먼저 보여 주고 낮은 점수 후보는 같은 추론 결과에서 펼친다. [오류 분석 참고 연구 TIDE](https://dbolya.com/tide/) · [집계 코드](../scripts/compare_photo_detectors.py)

**실제 마스크.** Open Images 테스트 마스크 묶음 0~3과 고정 표본의 교집합은 사진 25장, 대상 여섯 범주의 정답 마스크는 53개였다. 같은 Seg 모델의 예측에서 이름과 보이는 영역의 IoU를 평가했다. IoU 0.5에서 화면용 마스크 PNG는 42/53, 예측 박스 내부를 채운 경우는 33/53이었다. 긴 변 최대 512픽셀에서 점수순으로 일대일 대응했다. 가려진 부분의 복원은 평가하지 않았다. [마스크 측정값](visible-mask-benchmark.json) · [재현 코드](../scripts/benchmark_photo_masks.py) · [공식 주석과 라이선스](https://storage.googleapis.com/openimages/web/download_v7.html)

Seg Small은 Roboflow 공식 Apache-2.0 가중치의 revision `f4dbd7b1421861b638a68ceb50dbde7d64395307`을 사용한다. 로딩 시 설정·가중치의 SHA-256을 검증한다. 선택한 객체의 마스크만 화면에 겹쳐 표시하고 각 인스턴스의 마스크를 독립적으로 유지한다. 회사 전용 도형 이름은 담당자가 확인해 저장할 수 있으며, 자동 인식 성능의 수용 시험에는 회사 분류표와 정답 도안이 필요하다. [원 논문](https://arxiv.org/abs/2511.09554) · [고정 모델과 라이선스](https://huggingface.co/Roboflow/rf-detr-seg-small/tree/f4dbd7b1421861b638a68ceb50dbde7d64395307)

### 기존 탐지기와의 비교

사진 분석은 한 장을 한 번 디코딩하고, 선택한 DETR 모델의 한 번의 forward에서 각 인스턴스의 범주 점수와 박스를 함께 얻는다. 같은 범주가 여러 개여도 각각 번호를 부여한다. 점수 0.35 이상을 내림차순으로 정렬하고 분석 화면에서는 최대 50개, 기존 부분 검색 추천에서는 최대 12개를 제공한다. DINOv2-S는 사용자가 선택한 영역의 시각적 유사도를 계산할 때 사용한다. [RF-DETR 논문](https://arxiv.org/abs/2511.09554) · [RT-DETR 논문](https://openaccess.thecvf.com/content/CVPR2024/html/Zhao_DETRs_Beat_YOLOs_on_Real-time_Object_Detection_CVPR_2024_paper.html) · [DINOv2 모델 카드](https://github.com/facebookresearch/dinov2/blob/main/MODEL_CARD.md)

Open Images에서 사람·자동차·트럭·버스·자전거·오토바이 각 24장, 총 144장의 test 사진을 고정했다. 각 범주에서 작은·중간·큰 목표 객체를 8장씩 선정했다. 다중 객체 평가는 같은 사진에 있는 여섯 범주의 개별 정답 박스를 다시 읽어 같은 범주끼리 IoU 0.5 이상에서 점수순으로 일대일 대응했다. 그룹·그림 박스는 제외했다. 겹침은 두 정답 박스 사이 IoU 0.10 이상으로 정의했다. 이는 사각형이 겹친다는 뜻이며 가려진 픽셀의 정답 마스크를 뜻하지 않는다. 모델 선택에 사용한 같은 표본의 결과로, 실제 회사 자료에서의 최종 수용 시험은 별도로 필요하다. [공식 데이터셋](https://storage.googleapis.com/openimages/web/factsfigures_v7.html) · [재현 코드](../scripts/compare_photo_detectors.py)

| CPU 모델 | 대표 객체의 이름·위치 적중¹ | 다중 장면의 인스턴스 적중² | 겹친 쌍 모두 적중² | 같은 범주 겹친 쌍 모두 적중² | 다중 장면 전체 적중² | 단독 추론 p95 |
|---|---:|---:|---:|---:|---:|---:|
| RT-DETR R18vd | 117/144 | 426/564 | 89/190 | 42/106 | 51/110 | 143 ms |
| RF-DETR Nano | 126/144 | 419/564 | 99/190 | 48/106 | 56/110 | 98 ms |
| RF-DETR Small | 130/144 | 444/564 | 107/190 | 55/106 | 60/110 | 177 ms |

¹ 상위 12개 제안 안에 목표가 있는지 평가했다. ² 장면 전체 화면과 같은 최대 50개 조건이다. 속도는 4 CPU 스레드, 웜업 후 한 장씩 실행한 전처리·탐지·후처리 시간이다. HTTP 지연에는 업로드·대기·IPC 비용이 추가된다. Open Images의 범주 주석이 부분적이어서 이 결과로 전체 예측의 정밀도나 COCO mAP를 산출하지 않았다. [RT-DETR 상세](rt-detr-r18-comparison.json) · [Nano 상세](rf-detr-nano-comparison.json) · [Small 상세](rf-detr-small-comparison.json)

실습 데모는 겹친 쌍의 두 범주를 모두 찾는 성능을 우선해 Small을 선택했다. 단일 모델만 설정할 수 있고 Nano로 교체할 수 있다. Small도 객체가 다섯 개 이상인 39장 중 11장에서만 주석 인스턴스를 전부 찾았다. 모델 어휘는 COCO의 일상 객체 범주다. 회사 고유 상표 요소의 이름, 특정 차종, 세밀한 마스크는 별도 정답·평가 범위다. RT-DETR R18vd의 `motorbike` 표기를 `motorcycle`로 정규화해 이전 중간 집계 96/144를 117/144로 바로잡았다.

부분 검색은 validation에서 분리한 실제 참조 사진 48장과 비교했다. DINOv2-S가 정답 범주를 1위에 둔 횟수는 전체 사진 97/144, 정답 박스로 자른 사진 104/144였다. 정답 박스의 상위 5개 안에 같은 범주가 든 경우는 132/144였다. 같은 조건의 ResNet-18 CNN의 부분 검색 1위는 88/144였다. 실제 브라우저 시험에서는 Small이 자동차를 올바르게 탐지하고도 해당 crop의 유사도 1위가 사람 참조로 나온 사례가 있었다. 코드가 반환한 순위와 별도로 직접 계산한 코사인 순위가 일치했다. [사진별 검색 실측](real-photo-benchmark.json)

2026-12-03 KST에 Windows에서 CPU PyTorch 2.14.1과 공식 `facebook/dinov2-small`을 사용했습니다. safetensors의 공식 SHA-256이 일치했고, 224×224 입력의 384차원 정규화 벡터와 16×16 패치 맵을 로컬에서 확인했습니다. 모델은 고정 가중치를 사용했습니다. 전처리는 EXIF 방향 보정·흰색 합성, 4:1보다 긴 입력의 비율 제한 패딩, 공식 resize·center crop 순서로 수행합니다. 벡터의 모델·설정·전처리 식별자가 같은 경우에만 재사용합니다. [DINOv2 공식 구현과 라이선스](https://github.com/facebookresearch/dinov2) · [고정 체크포인트](https://huggingface.co/facebook/dinov2-small/tree/ed25f3a31f01632728cabb09d1542f84ab7b0056) · [Transformers의 DINOv2 출력 설명](https://huggingface.co/docs/transformers/model_doc/dinov2)

NumPy는 exact cosine과 pHash의 저주파 성분, Pillow는 로컬 이미지 디코딩·전처리, RapidFuzz는 정규화한 상표 이름의 편집 유사도에 사용합니다. PyMongo는 영속 상태와 조건부 갱신을 담당하고, Nginx의 내부 인증 요청은 PHP 세션 판정을 검색·검토 API에 연결합니다. [NumPy 행렬 곱](https://numpy.org/doc/stable/reference/generated/numpy.matmul.html) · [Pillow 이미지 문서](https://pillow.readthedocs.io/en/stable/reference/Image.html) · [RapidFuzz](https://github.com/rapidfuzz/RapidFuzz) · [Nginx 인증 서브요청](https://nginx.org/en/docs/http/ngx_http_auth_request_module.html)

## 최신 논문을 적용한 범위

- **TM-DINOv3 · BMVC 2026.** 상표 특화 모델과 범용 인코더를 비교하는 근거입니다. 논문의 튀르키예 상표 삼중항 평가와 이 레포의 동일 출처 코드 찾기를 별개로 기록합니다. 이용 조건과 실제 가중치를 확인할 수 있는 승인된 표본이 확보되면 상표 도메인 검색을 평가할 수 있습니다. [학회 초록](https://www.bmva.org/bmvc/2026/proceedings/papers/paper_01843.html) · [저자 평가 저장소](https://github.com/tubitak-bilgem-yte/TURPAT-Logo-3K-Eval)
- **VERTAG/FADE · ACCV 2026.** 검색 결과에 일치 영역을 표시하는 설계의 참고입니다. 공개 FADE 가중치는 CC BY-NC 4.0 범위입니다. [공식 프로그램](https://accv2026.org/conference-program/) · [가중치 라이선스](https://huggingface.co/MrFrogIsMe/vertag-fade)
- **T-RADAR · SIGIR 2026 데모.** 검색과 공동 검토 화면 흐름을 검토했습니다. 저자 저장소의 재사용에는 서면 허가가 필요합니다. 레포의 코드·합성 데이터는 독립 구현입니다. [저자 구현](https://github.com/yongchoooon/tradar) · [저장소 라이선스](https://raw.githubusercontent.com/yongchoooon/tradar/main/LICENSE)
- **INSID3 · CVPR 2026.** 고정 백본 특징을 여러 영역에 재사용하는 실험에 참고했습니다. 이 실험은 자체 단순 패치 평균과 연결 요소를 비교했습니다. [학회 논문](https://openaccess.thecvf.com/content/CVPR2026/papers/Cuttano_INSID3_Training-Free_In-Context_Segmentation_with_DINOv3_CVPR_2026_paper.pdf)

## 합성 상표 비교 실측

원본 기하 도형 상표 6개와 위치·색상·겹침을 바꾼 질의 12장, 장당 영역 3개를 사용했습니다. Hit는 질의가 만들어진 원본 상표 코드가 상위 K개 고유 코드에 포함된 경우입니다. 처리 시간은 CPU에서 ROI 3개의 전처리·벡터 추출에 걸린 경과 시간입니다. HTTP와 MongoDB 비용은 따로 측정해야 합니다.

| 방식 | forward / 처리 이미지 수 | p95 | Hit@1 | Hit@3 | 작은 영역 Hit@1 |
|---|---:|---:|---:|---:|---:|
| 개별 crop | 3 / 3 | 116.1ms | 24/36 | 36/36 | 10/12 |
| 배치 crop | 1 / 3 | 103.4ms | 24/36 | 36/36 | 10/12 |
| 공유 패치 평균 | 1 / 1 | 41.1ms | 35/36 | 36/36 | 11/12 |

개별 crop과 배치 crop의 최대 벡터 성분 차이는 이번 측정에서 0이었습니다. 새 프로세스의 첫 CPU 모델 로드와 실행은 약 4.09초였고, 영역 실험 중 프로세스 최대 working set은 468.1MiB였습니다. 연결 요소 자동 제안은 정답 영역 36개 중 25개에서 IoU 0.5 이상이었습니다. 작은 영역과 겹친 영역에 사람이 수정할 수 있도록 수동 좌표를 유지합니다. 실제 서비스 색인의 기본값은 배치 crop으로 두고, 공유 패치 평균은 허가된 실제 표본에서 다시 비교합니다.

무작위 384차원 행렬에 대한 exact Top-10 계산은 1만 건에서 p95 0.14ms, 10만 건에서 1.93ms였습니다. 벡터 행렬은 각각 약 14.65MiB, 146.48MiB였습니다. MongoDB 읽기·직렬화·인덱스까지 포함한 서비스 지연의 근거는 따로 측정해야 합니다. 이 실습의 작은 코퍼스에선 NumPy를 유지합니다. [측정 원본](search-benchmark.json)

## 객체 영역 시험과 대안 인코더

원본 기하 도형 6종의 깨끗한 참조 이미지를 하나씩 만들고, 별도로 만든 합성 장면 48장의 객체 144개를 평가했습니다. 8개 조건마다 장면 6장과 객체 18개가 있습니다. 수동 ROI 지표는 정답 박스를 잘라 6개 참조 중 원래 도형이 몇 위인지 측정합니다. 자동 ROI 지표는 실제 박스와 IoU 0.5 이상인 제안을 일대일로 연결한 수입니다. 자동 제안이 박스를 놓치거나 여러 객체를 병합한 경우 수동 ROI 점수로 보완하지 않았습니다. [측정 원본](object-region-benchmark.json) · [실행 코드](../scripts/benchmark_object_regions.py)

| 조건 | DINOv2-S 수동 Hit@1 | ResNet-18 수동 Hit@1 | 이전 자동 ROI | 채택한 자동 ROI |
|---|---:|---:|---:|---:|
| 분리된 도형 | 18/18 | 18/18 | 15/18 | 15/18 |
| 작은 도형 | 18/18 | 12/18 | 18/18 | 16/18 |
| 회전 | 11/18 | 9/18 | 15/18 | 15/18 |
| 다른 색끼리 겹침 | 16/18 | 16/18 | 3/18 | 14/18 |
| 같은 색끼리 겹침 | 17/18 | 17/18 | 3/18 | 3/18 |
| 어두운 배경 | 18/18 | 17/18 | 0/18 | 15/18 |
| 잡음·선이 있는 배경 | 18/18 | 18/18 | 15/18 | 14/18 |
| 낮은 대비 | 18/18 | 16/18 | 0/18 | 15/18 |
| 합계 | **134/144** | **123/144** | **69/144** | **107/144** |

- **인코더.** DINOv2-S와 ResNet-18의 수동 ROI Hit@3은 각각 144/144, 140/144였습니다. CPU에서 장면당 ROI 3개를 전처리하고 임베딩을 추출해 순위를 구하는 데 걸린 조건별 p95 범위는 100.89–113.07ms와 15.91–23.87ms였습니다. 둘 다 고정 가중치이며, ResNet-18 비교에는 512차원 평균 풀링 벡터를 사용했습니다. 서비스에는 DINOv2-S를 유지했습니다. [ResNet 논문](https://openaccess.thecvf.com/content_cvpr_2016/html/He_Deep_Residual_Learning_CVPR_2016_paper.html) · [비교 가중치 고정 버전](https://huggingface.co/microsoft/resnet-18/tree/f45a6faa12e0381f5620c5c8d7e916bca90f2c44)
- **영역 제안.** 그림 가장자리의 대표색과 변동에서 배경 대비를 추정하고, 충분히 큰 다른 색 덩어리만 분리하는 방식을 기본값으로 채택했습니다. 제안 182개 중 107개를 정답에 연결했고, 연결한 박스에서 DINOv2-S를 적용해 전체 144개 중 103개에서 원래 도형을 1위로 찾았습니다. 이전 방식은 제안 130개 중 정답 연결 69개와 최종 1위 64개였습니다. 이번 시험에서 작은 도형은 2개, 잡음 배경은 1개의 박스가 줄었습니다. 흰색·검정에 가까운 색·연한색 단색 배경 3장에는 새 방식이 박스를 제안하지 않았습니다. 기존 등록 이미지의 저장된 영역을 유지하고 새 등록 또는 명시적 재색인에 새 방법을 적용합니다.
- **한계.** 이 시험은 미리 정한 6종에서 가장 유사한 것을 고르는 합성 검색입니다. 별도의 원본 외 도형 2개에도 유사도 0.7107과 0.7715의 순위 결과가 나왔으므로, 유사도를 객체 분류의 신뢰 확률이나 모르는 객체의 거부 기준으로 읽을 수 없습니다. 같은 색이 겹친 장면의 자동 생성 박스는 3/18이었고 회전 조건의 수동 1위는 11/18이었습니다. 실제 상표 권리 판단, 업종별 분류, 실제 데이터의 재현율, 픽셀 단위 분할은 이 시험 범위 밖입니다. 다음 실제 데이터 시험에서는 서로 닮은 음성 사례와 출처가 다른 사진을 모집단별로 분리하고, 동일한 인코더 선정과 다른 날짜의 검수를 분리해야 합니다. [TM-DINOv3 실제 상표 삼중항 실험](https://www.bmva.org/bmvc/2026/proceedings/papers/paper_01843.html)

재실행하려면 고정 ResNet 체크포인트의 설정 두 파일과 `model.safetensors`를 별도 폴더에 두고 실행합니다. 코드는 두 모델의 체크섬을 대조합니다.

```powershell
python -m scripts.benchmark_object_regions .lab/models/dinov2-small .lab/models/resnet-18 --output docs/object-region-benchmark.json
```
## 공보 수집과 이미지 감시

인계 문서에 기록된 대상은 베트남·인도네시아·태국·필리핀·말레이시아다. 실습에서는 승인받은 파일을 받는 기존 매니페스트를 공통 입력으로 쓴다. 수집기는 원본과 획득 권한을 관리하고, 워커는 파일 검증·색인·비교를 담당한다. 새 상표는 `office + application`으로 식별하고 공보 호수와 출처 URL을 함께 보존한다. 서로 다른 국가의 동일 출원번호나 동일 로고는 별개 상표로 취급한다. 출처는 첫 등록 기준으로 저장하며 각 이미지 알림에도 입력 공보의 출처를 남긴다. 정정·철회·권리 상태는 내용을 검토한 뒤 등록에 반영해야 한다. 국가별 변환 규칙은 WIPO ST.96을 참고하며, 내부 입력은 README의 JSON을 사용한다. [WIPO ST.96 v10.0](https://www.wipo.int/documents/d/standards/docs-en-03-96-01.pdf)

| 관할 | 공식 확인 경로 | 반입 전 검증할 항목 |
|---|---|---|
| 베트남 | [IP Viet Nam WIPO Publish 안내](https://www.ipvietnam.gov.vn/en_US/web/guest/gioi-thieu-sach-tap-chi/-/asset_publisher/7nNLE5DAOCm1/content/cuc-so-huu-tri-tue-thu-nghiem-he-thong-thu-vien-so-ve-so-huu-cong-nghiep-tren-nen-tang-wipo-publi-1) | 공표판 및 정정판의 식별자, 베트남어 원문과 검색용 정규화 |
| 인도네시아 | [DGIP 공식 공고](https://www.dgip.go.id/) · [PDKI 상태 조회 안내](https://dgip.go.id/index.php/faq/daftar-faq/merek/merek) | Berita Resmi Merek 공보와 등록 상태의 연결, 누락된 이미지 처리 |
| 태국 | [태국 DIP 상표 검색](https://search.ipthailand.go.th/trademark) | 태국어 원문, 현지 날짜와 시각, 동일 항목의 공고·상태 검색 |
| 필리핀 | [IPOPHL Trademark Gazette](https://onlineservices.ipophil.gov.ph/) | Gazette 호수·페이지 추적과 이미지·출원번호 일치 확인 |
| 말레이시아 | [MyIPO Trademark Journal](https://www.myipo.gov.my/trademark-journal/) | 호수별 처리, 본문과 정정판의 대조 |

공식 조회 화면과 자동 반입 권한은 기관별로 확인한다. WIPO Global Brand Database의 약관은 자동 질의나 대량 수집을 제한한다. 실제 수집기를 연결하면 승인된 API·파일부터 사용하고, 원본 해시, 마지막으로 완료한 공보 호수·페이지, 파서 버전, 파서가 보류한 건수를 보존한다. 공보 원본에서 이미지가 빠지면 누락 상태를 유지하고 뒤이은 공보를 정상 데이터처럼 대체하지 않는다. [WIPO Global Brand Database 이용 조건](https://www.wipo.int/en/web/global-brand-database/terms_and_conditions)

`watch-image`는 기존 MongoDB 상표 중 지정한 감시 대상과 새로 가져온 도안을 비교한다. `whole`은 DINOv2 전체 벡터, `whole-symbol`은 비율을 보존한 전체 벡터와 심벌 벡터의 시각 점수를 사용한다. 문자인식은 심벌 영역을 찾는 데 쓴다. 비교에서는 이미 색인된 벡터를 읽으므로 추가 추론은 0회다. 감시 규칙을 최대 64개씩 읽어 모드별로 참조 벡터를 묶어 조회한다. 벡터 읽기와 내적 비용은 감시 대상 수에 비례한다. 모델 또는 심벌 추출 버전이 어긋나면 작업 기록에 비교 불가 건수를 남긴다. 알림의 근거로 원본 참조, 비교 모드, 점수, 양쪽 이미지의 픽셀 해시, 모델 버전을 보존한다. 같은 모드·버전·이미지 쌍의 경보 ID는 고정이다.

기존 공개 CNCF 24개 프로젝트의 가로형을 감시 대상으로 두고 세로형·심벌형을 각각 비교했다. 동일 프로젝트 24쌍, 다른 프로젝트 552쌍씩을 사용했다. 실험 점수 `0.90`은 비교용이다.

| 질의 | 전체 적중 / 다른 프로젝트 오탐 | 전체·심벌 적중 / 다른 프로젝트 오탐 |
|---|---:|---:|
| 세로 배치 | 2/24 · 0/552 | 16/24 · 1/552 |
| 심벌만 | 0/24 · 0/552 | 20/24 · 0/552 |

이 비교는 로고 배치 변경에 대한 성능을 측정한다. 실제 유사 상표에서의 운영 점수는 다언어 문자, 작은 심벌, 동종 상품의 유사 로고, 서로 다른 브랜드의 어려운 음성·시각 사례를 포함해 따로 정한다. 출원·권리 변경 사실과 시각 점수는 담당자가 검토한다. BMVC 2026의 TURPAT-Logo-3K와 적응형 상표 임베딩 연구는 전체 상표 검색 기준 후보로 검토할 수 있다. [CNCF 로고 출처](https://github.com/cncf/artwork/blob/64e9b173afa1ce482702ffa85d3f6cf60b49835a/LICENSE.md) · [BMVC 2026 상표 검색 논문](https://www.bmva.org/bmvc/2026/proceedings/papers/paper_01843.html)

현재 실습의 사용자 검색은 exact cosine으로 전체 DB를 검색한다. 상시 감시에서 전체 DB 후보 생성이 필요해지면, 공보 배치별 색인 스냅샷을 한 번 재사용하는 exact 검색부터 기준선으로 삼고 같은 데이터에서 HNSW·양자화의 후보 재현율, 갱신 지연과 RAM을 비교한다. 가동 지표는 관할별 마지막 성공 공보, 적체, 색인 누락률, 모델 버전 불일치, 사람이 확인한 경보 적중률과 함께 본다. 스크래퍼의 동시성·호출 간격은 수집 출처별 이용 조건과 실제 HTTP 응답을 기준으로 둔다.

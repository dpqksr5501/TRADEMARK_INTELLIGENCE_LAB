# 별 후보, 자동차 부분 검색, Florence-2 비교

2026년 12월 3일 로컬 CPU에서 측정했다. 별과 실사진은 서로 다른 입력이다. 단색 도안은 도형마다 이름과 위치를 맞혀야 하고, 실사진은 객체를 찾은 뒤 사용자가 선택한 영역과 비슷한 등록 이미지를 검색해야 한다. 이름과 위치가 모두 맞은 수, 이름을 무시하고 위치만 맞은 수, 검색 결과 범주가 맞은 수를 각각 기록했다. [장면별 정답·원본 예측·검색 순위·사진 출처](revision-comparison.json)

## 단색 도안

기존 방식은 장면 전체를 소수의 도형으로 설명하는 후보 조합에 점수를 준다. 별 일부가 다른 도형의 잉크와 겹치면 전체 조합에서 탈락할 수 있었다. 새 방식은 같은 96픽셀 격자와 기존 후보를 재사용한다. 별 후보 최대 220개에서 뾰족한 끝과 양옆 배경, 팔 사이의 패인 부분을 검사하고, 먼저 선택한 도형이 설명하지 못한 잉크가 충분한 경우에만 별을 추가한다. 별 하나만 겹쳐서 중복 제안되는 경우도 억제한다. 학습이나 모델 다운로드가 필요 없다.

| 도안 | 정답 | 이전 이름+박스 | 개선 이름+박스 | Florence-2 이름+박스 | 별만 이전 → 개선 | 전체 복원 마스크 이전 → 개선 |
|---|---:|---:|---:|---:|---:|---:|
| 기존 합성 6장 | 18 | 14 | 14 | 0 | 3/3 → 3/3 | 14 → 14 |
| 기존 Tabler 36장, 이번 개발에 사용 | 108 | 34 | 41 | 0 | 1/18 → 8/18 | 25 → 32 |
| 새 Phosphor 36장 | 108 | 12 | 22 | 0 | 0/18 → 10/18 | 9 → 19 |
| 새 Phosphor 혼합 도안 12장, 지원 도형만 채점 | 24 | 1 | 2 | 0 | 0 → 1 | 1 → 2 |

Phosphor는 다른 제작자의 아이콘을 사용했으며 시드 314179로 회전·가로세로 비율·반복·겹침을 정했다. 같은 원화를 여러 번 쓴 합성 평가라서 108개가 독립적인 상표 108건을 뜻하지는 않는다. 새 기본 도안에서 26개를 제안했고 22개가 맞았다. 별 8개, 고리 18개, 마름모 18개를 놓쳤다. 미지원 도형 단독 또는 빈 화면 10장에서는 전후 모두 기본 도형 제안이 0개였다. 실제 출원 도안의 정확도는 별도 평가가 필요하다. [Phosphor Icons 원본 및 MIT 라이선스](https://github.com/phosphor-icons/core)

동일한 새 도안에서 Florence-2는 이름을 무시하면 박스 15/108개를 맞혔고, 이름까지 맞힌 경우는 0개였다. 각 장에 박스 하나씩을 출력했고 가장 흔한 이름은 비행기(8장), 핸드백(5장), 교통표지(4장)였다. 범주명을 미리 알려주지 않는 객체 탐지 프롬프트 `<OD>`의 결과다. 특정 도형 이름을 주는 탐색이나 도형에 맞춰 학습한 모델은 별도 실험이다.

별 선택 단계만 계측했을 때 새 도안 36장의 중앙값은 1.32ms, 95백분위는 2.97ms였다. 같은 호출에서 기존 후보 생성·선택까지의 중앙값은 527.06ms였다. 기존 코드를 동결해 얻은 결과와 현재 코드의 별 보완 단계만 끈 결과가 100장 모두에서 이름·좌표·점수까지 일치했다.

## 자동차 검색

RF-DETR Small이 반환한 자동차를 선택하면 DINOv2-S가 먼저 탐지 박스 그대로 검색한다. 최고 코사인 유사도가 0.25 미만일 때만 주변을 포함한 후보를 최대 한 번 더 검색한다. 두 번째 최고 점수가 최소 0.02 올라야 그 영역과 결과를 채택한다. 두 수치는 이 48장 갤러리에서 정한 값이다. 검색 결과 미리보기에는 실제 사용한 좌표를 표시한다. 수동으로 좌표를 편집하면 직접 지정한 영역만 사용한다.

일반 후보는 각 변 바깥쪽으로 해당 축 길이의 25%만큼 여백을 더한다. 좌우 프레임에 닿은 세로로 긴 자동차 박스는 긴 변의 1.5배에 해당하는 정사각형을 이미지 안쪽으로 옮겨 주변을 확보한다. 한쪽으로 잘린 전시장 자동차에서 기존 RF 박스는 (926, 333, 1024, 484)였고 실제 채택한 박스는 (798, 296, 1024, 522)였다. 브라우저에서 수동으로 원래 영역을 검색하면 사람이 1위, 탐지된 자동차를 선택하면 자동차가 1위였다. 독립 갤러리 계산에서 자동차 순위는 2위에서 1위로 바뀌었다. 모든 자동차에 일괄 적용하면 첫 미사용 사진에서 1위가 12/24에서 11/24로 하락했다. 이 결과를 본 뒤 조건부 재검색을 채택하고, 추가 평가 사진을 새로 뽑았다.

대상 범주가 맞는 탐지 박스 가운데 지정 객체와 가장 많이 겹친 박스를 선택했다. 이는 사용자가 그 객체를 정확히 골랐을 때의 검색 성능을 측정한다. IoU 0.5에 미달한 탐지는 전체 쿼리 분모에 실패로 포함했다. 갤러리는 6범주 각 8장이고 검색 점수는 등록 이미지와의 코사인 유사도다. 정답 범주나 등록 이미지의 이름을 검색 점수에 쓰지 않았다. 1위와 5위 이내 적중은 같은 범주의 참조 사진을 찾은 수로, 동일 차량을 식별한 수와는 다르다.

### 자동차 검색 결과

![겹친 별과 전시장 자동차에 대해 세 방식의 실제 좌표와 결과를 비교한 그림](star-car-examples.png)

그림 위는 새로 찾은 별이 있는 첫 Phosphor 장면(layout-01)이다. 아래는 전시장 원본에서 탐지 박스와 검색 영역을 그렸다. 오른쪽 차량의 박스는 Florence-2가 IoU 0.952, RF-DETR이 0.868이었다. 노란 검색 영역은 중앙에 있는 다른 자동차의 앞바퀴까지 포함한다. 같은 범주의 참조 사진이 1위가 된 결과에는 이 주변 정보가 기여했을 수 있다. [Autoviva 원본 사진](https://www.flickr.com/photos/autovivacom/6143753505) · [CC BY 2.0, 축소 및 주석 추가](https://creativecommons.org/licenses/by/2.0/) · [Phosphor 원화와 MIT 라이선스](https://github.com/phosphor-icons/core)

| 자동차 사진 묶음 | 대상 위치가 맞은 사진 | 1위 이전 → 개선 | 5위 이내 이전 → 개선 | 추가 검색 → 채택 |
|---|---:|---:|---:|---:|
| 기존 개발 24장 | 23/24 | 12 → 14 | 22 → 21 | 4 → 4 |
| 첫 미사용 24장, 일괄 확장 기각에 사용 | 22/24 | 12 → 12 | 21 → 22 | 3 → 2 |
| 규칙 확정 후 독립 36장 | 33/36 | 16 → 18 | 28 → 29 | 3 → 2 |

독립 평가의 1위 적중은 작은 자동차에서 5/12 → 6/12, 중간 크기에서 3/12 → 4/12, 큰 자동차에서 8/12 → 8/12였다. 1위를 새로 맞힌 두 사진의 기존 1위는 각각 오토바이와 사람이었다. 36장 중 18장은 여전히 자동차를 1위로 찾지 못했다. 이 중 3장은 지정 자동차에 맞는 탐지 박스도 없었다. 전후가 다른 사례가 두 건인 소표본에서 일반적인 개선 폭을 확정하기는 어렵다. 첫 묶음의 다른 다섯 범주 15장에서는 검색 결과가 같았다.

## 실사진에서 이름과 위치

| 평가 사진 | 여섯 범주 정답 객체 | RF-DETR 위치만 / 이름+위치 | Florence-2 위치만 / 이름+위치 |
|---|---:|---:|---:|
| 기존 개발 자동차 24장 | 78 | 75 / 75 | 73 / 69 |
| 첫 미사용 39장 | 103 | 92 / 89 | 90 / 83 |
| 독립 자동차 사진 36장, 주변 객체 포함 | 118 | 105 / 104 | 97 / 84 |
| 새 사진 두 묶음 합계 75장 | 221 | 197 / 193 | 187 / 167 |

자동차 인스턴스만 보면 첫 39장에서 RF-DETR 57/69, Florence-2 59/69였고, 독립 36장에서는 RF-DETR 98/112, Florence-2 80/112였다. 두 모델에 같은 픽셀과 주석을 사용했다. CPU 추론 스레드 2개로 75장 전체의 장당 중앙값은 RF-DETR 0.55초, Florence-2 6.75초였고, 95백분위는 각각 0.74초와 12.53초였다. 관측한 단일 평가 프로세스 최대 작업 집합은 각각 564MiB와 1,705MiB였다. HTTP·MongoDB·브라우저 시간과 메모리는 제외했다. 일부 구간에 다른 평가 작업이 겹쳐 지연은 이 PC의 관측치로 해석해야 한다.

## 재현 환경과 출처

RF-DETR Small은 기본 해상도·점수 0.35·최대 50개, Florence-2-base-ft는 FP32 CPU·768픽셀·beam 3·최대 512토큰으로 평가했다. 두 모델은 같은 이미지 픽셀과 같은 정답을 받았다. 이름은 예측 뒤에 소문자·공백·미리 정한 동의어만 정규화했다. 박스 또는 도형 마스크 IoU 0.5 이상에서 각 정답과 각 예측을 한 번씩만 연결했다. 실사진은 Open Images의 사람·자동차·버스·트럭·자전거·오토바이 개체 박스 중 그룹 및 그림 주석을 제외했다. 다른 범주와 일부 객체의 주석이 빠질 수 있어 실사진 정밀도나 mAP는 산출하지 않았다. [Open Images 주석과 라이선스](https://storage.googleapis.com/openimages/web/download_v7.html)

Florence-2는 Microsoft 모델의 Transformers 네이티브 변환본을 가중치 SHA-256으로 검증하고 외부 모델 코드를 실행하지 않는 오프라인 추론으로 비교했다. 가중치 파일은 463,178,864바이트이고 서비스의 실행 의존성은 기존과 같다. [공식 Microsoft 모델 카드와 MIT 라이선스](https://huggingface.co/microsoft/Florence-2-base-ft) · [실행한 변환본의 고정 리비전](https://huggingface.co/florence-community/Florence-2-base-ft/tree/0b03b6f15a4a211370fb204aee4e7dd48887ea37)

공개 사진은 메타데이터에 CC BY 2.0과 제작자·원본 URL이 있는 것만 골랐다. ID·원본 URL·정규화 픽셀 해시로 이전 192장 및 평가 묶음 간 중복을 검사했다. 원본 사진과 가중치는 로컬 평가 디렉터리에 두고, 결과 파일에는 사진별 출처와 측정값을 기록했다.

재현 명령은 저장소 루트에서 실행한다. `$w`는 기존 Open Images 메타데이터·등록 갤러리 manifest·Tabler 래스터·모델이 준비된 디렉터리다. Phosphor 아카이브는 `@phosphor-icons/core` 2.1.1이며 준비 단계에서 파일 해시를 검사한다. Florence-2는 위 고정 리비전의 safetensors·모델 설정·프로세서·토크나이저 파일을 `$w/models/florence-2-base-ft`에 둔다.

```powershell
$w = 'C:/path/to/local/eval-work'
$d = "$w/revision-eval"
$env:LAB_CPU_THREADS = '2'
$env:HF_HUB_OFFLINE = '1'
python -m scripts.prepare_revision_eval icons "$d/phosphor-2.1.1.tgz" "$d/phosphor" --browser 'C:/Program Files/Google/Chrome/Application/chrome.exe'
python -m scripts.prepare_revision_eval photos "$w/openimages-photo-qa" "$d/photos.json"
python -m scripts.prepare_revision_eval photos "$w/openimages-photo-qa" "$d/confirmation.json" --exclude "$d/photos.json"
foreach ($method in 'before','after','florence') {
    python -m scripts.benchmark_revision_objects $w $method marks "$d/$method-marks.jsonl"
}
foreach ($method in 'rf','florence') {
    python -m scripts.benchmark_revision_objects $w $method photos "$d/$method-development.jsonl" --manifest "$w/openimages-photo-qa/manifest.json" --development
    python -m scripts.benchmark_revision_objects $w $method photos "$d/$method-photos.jsonl"
    python -m scripts.benchmark_revision_objects $w $method photos "$d/$method-confirmation.jsonl" --manifest "$d/confirmation.json"
}
python -m scripts.benchmark_revision_photos "$w/openimages-photo-qa" "$w/models" "$d/dev-search.json"
python -m scripts.benchmark_revision_photos "$w/openimages-photo-qa" "$w/models" "$d/fresh-search.json" --fresh "$d/photos.json"
python -m scripts.benchmark_revision_photos "$w/openimages-photo-qa" "$w/models" "$d/confirmation-search.json" --fresh "$d/confirmation.json"
python -m scripts.report_revision_eval $d "$w/openimages-photo-qa/manifest.json" docs/revision-comparison.json
```

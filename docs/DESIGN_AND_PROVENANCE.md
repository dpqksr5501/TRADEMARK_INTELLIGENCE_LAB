# 화면 설계와 자산 출처

## 실제 적용한 설계

사내 상표 검토자가 파일 분석, 등록 상표 조회, 기존 기록 편집을 바로 시작할 수 있도록 홈을 구성했다. ‘도안 파일 분석’을 첫 동작으로 두고 ‘예제 분석’을 보조 버튼으로 두었다. 홈 검색창은 실제 등록부를 조회하고, 이미지가 준비된 상표는 코드순 최대 여섯 건을 표시한다. 도형의 추정 윤곽을 선택하는 화면과 이름·영역을 저장하는 편집기를 분리했다. 업무명과 실행 결과를 버튼에 쓰는 방식은 KRDS와 기업용 제품 문구 지침을 참고했다. [KRDS 가이드라인](https://www.krds.go.kr/html/site/outline/outline_05.html) · [IBM Carbon Content](https://www.carbondesignsystem.com/building-blocks/foundations/content) · [GOV.UK Button](https://design-system.service.gov.uk/components/button/)

홈의 분해 예시 그림 `shape-study.webp`와 분석용 원본 `mono-demo.png`는 이 프로젝트에서 만든 기하 도형이다. 화면에 회사 로고나 타사의 제품 화면은 사용하지 않았다.

| 근거 | 적용한 변경 |
|---|---|
| [WIPO Global Brand Database 사용자 가이드](https://www.wipo.int/documents/d/global-brand-database/docs-en-user-guide.pdf#page=19) | 이름·이미지 검색의 진입점을 나누고, 파일 업로드와 기존 코드 중 하나를 고르게 했다. 해시와 시각적 유사도를 별도로 표시한다. |
| [WCAG 2.2](https://www.w3.org/TR/WCAG22/) · [Reflow 1.4.10](https://www.w3.org/WAI/WCAG22/Understanding/reflow) · [Dragging Movements 2.5.7](https://www.w3.org/WAI/WCAG22/Understanding/dragging-movements) | 320 CSS px 폭에서 주 검색·검토 기능을 한 열로 재배치한다. 두 번 누르는 영역 선택과 좌표 텍스트 입력을 함께 제공한다. 키보드 초점 표시, 검색으로 건너뛰기, 완료·오류 상태의 라이브 리전도 적용했다. |
| [GOV.UK 파일 업로드](https://design-system.service.gov.uk/components/file-upload/) · [오류 메시지](https://design-system.service.gov.uk/components/error-message/) | 선택 전에 형식과 크기 한도를 표시한다. 오류는 해당 폼에서 보여주고 로그인 재시도 시 암호 필드로 초점을 복원한다. 중복 코드 오류에서 등록한 텍스트를 유지한다. |
| [Carbon 검색 패턴](https://v10.carbondesignsystem.com/patterns/search-pattern/) · [빈 상태](https://v10.carbondesignsystem.com/patterns/empty-states-pattern/) | 검색 전·대기·빈 결과·실패를 구분한다. 늦은 요청이 새 검색 결과에 섞이지 않도록 이전 요청을 취소한다. |
| [T-RADAR 데모](https://github.com/yongchoooon/tradar) · [VERTAG/FADE](https://huggingface.co/MrFrogIsMe/vertag-fade) · [INSID3 논문](https://openaccess.thecvf.com/content/CVPR2026/papers/Cuttano_INSID3_Training-Free_In-Context_Segmentation_with_DINOv3_CVPR_2026_paper.pdf) | 결과의 일치 영역과 원본 이미지를 같이 표시하고, 검토 회의에서 메모 충돌을 드러내는 흐름을 자체 구현했다. 영역 후보의 성능과 영역을 이미 알려준 경우의 검색 성능을 따로 측정했다. |

## 사용 자산과 배포 시 확인할 범위

배포물에 들어 있는 사진과 아이콘의 출처 및 라이선스 본문은 [외부 자산 고지](THIRD_PARTY_NOTICES.md)에 정리했다.

- 사진 분석 예제 `public/bikepolo.jpg`는 Radek Kołakowski의 **bikepolo**다. 2026-12-03에 원 게시물의 저자와 CC BY 2.0 표시를 직접 확인했다. Open Images의 1024×576 JPEG를 사용했고 화면에서 탐지 윤곽과 번호를 겹쳐 표시한다. 예제와 함께 저자·원본·라이선스 링크를 표시한다. 이 사진의 배포 조건은 CC BY 2.0이다. 나머지 평가 사진과 모델 파일은 저장소 바깥에 있다. [원 게시물](https://www.flickr.com/photos/radekkolakowski/9121544854) · [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/) · [Open Images 권리 고지](https://storage.googleapis.com/openimages/web/factsfigures_v7.html)
- RF-DETR Small·Nano와 RT-DETR R18vd는 각각 체크포인트 카드에 Apache-2.0이 표시되어 있다. 검증한 설정과 safetensors 파일의 SHA-256을 로드 전에 확인한다. [Small 고정본](https://huggingface.co/Roboflow/rf-detr-small/tree/3bdc465063270f99769da5a1b4c00c68bd2d439d) · [Nano 고정본](https://huggingface.co/Roboflow/rf-detr-nano/tree/9f201577d9415f0378084748d27e68586e6b3600) · [R18vd 고정본](https://huggingface.co/PekingU/rtdetr_r18vd/tree/ac77a11ff0170a41b771c03264987f8ce2b0d753)
- 이미지 편집기는 캔버스에서 선택한 영역과 속성 패널이 연결되는 방식을 참고해 자체 HTML·CSS로 작성했다. 좌표 입력과 두 번 클릭을 모두 지원한다. 검색과 사진 분석은 조회 화면으로 운영한다. [Figma 공식 속성 패널 설명](https://help.figma.com/hc/en-us/articles/360039832014-Design-prototype-and-explore-layer-properties-in-the-right-sidebar) · [W3C 단일 포인터 대안](https://www.w3.org/WAI/WCAG22/Understanding/dragging-movements.html)

- **로그인 사진.** `public/inspection.webp`는 이 프로젝트를 위해 만든 생성 이미지다. 추상 종이 도형과 확대 렌즈를 표현했고 프롬프트에 실존 상표, 기존 화면, 사진 레퍼런스나 작가 이름을 넣지 않았다. 배경 이미지 한 장으로만 사용하며 평가 데이터에는 포함하지 않았다. 생성 결과가 유일하거나 제3자 권리가 없다는 보증은 없다. [OpenAI 이용약관의 콘텐츠 조항](https://openai.com/policies/terms-of-use/)
- **상표·UI 자산.** 데모 상표와 평가 장면은 `read_api/fixtures.py`와 `scripts/benchmark_object_regions.py`에서 생성한 기하 도형이다. UI HTML·CSS·JS와 단색 도형 표식도 이 저장소에서 작성했다. 시스템 글꼴을 사용한다. 외부 UI의 화면, 아이콘, 회사 로고, 등록상표 데이터셋을 복사하거나 포함하지 않았다. 저장소 코드의 라이선스는 [MIT](../LICENSE)다.
- **가중치.** 사용 중인 Meta DINOv2-S와 별도 비교한 `microsoft/resnet-18`은 공개 모델 카드에 Apache-2.0으로 표시된다. 파일은 로컬에서 각각 체크섬을 확인하고 Git에는 포함하지 않는다. 모델 카드의 라이선스 표시는 모델 학습에 쓰인 이미지나 국내 상표 데이터의 이용 허가를 부여하지 않는다. [Meta DINOv2 모델 카드](https://github.com/facebookresearch/dinov2/blob/main/MODEL_CARD.md) · [ResNet-18 고정 버전](https://huggingface.co/microsoft/resnet-18/tree/f45a6faa12e0381f5620c5c8d7e916bca90f2c44)
- **논문 구현과 데이터.** T-RADAR 코드의 재사용에는 서면 허가가 필요하다. 검토한 FADE 가중치는 CC BY-NC 4.0이다. 두 프로젝트에서 코드·가중치·이미지를 가져오지 않았다. TURPAT-Logo-3K는 평가 설계에 참고했고 상표 도형 시험에는 자체 합성 데이터, 일상 객체 인식 시험에는 Open Images를 사용했다. [T-RADAR 저장소 조건](https://raw.githubusercontent.com/yongchoooon/tradar/main/LICENSE) · [FADE 가중치 조건](https://huggingface.co/MrFrogIsMe/vertag-fade) · [TURPAT 공식 발표](https://www.bmva.org/bmvc/2026/proceedings/papers/paper_01843.html)
- **검증 도구 및 서버.** axe-core 4.11.1(MPL-2.0)은 개발 검증에만 사용하며 앱에서 로드하지 않는다. PHP와 Nginx 및 MongoDB Community는 별도 설치한다. MongoDB Community에는 자체 SSPL 조건이 적용된다. Python 패키지는 `requirements-*.txt`에 고정한다. 의존성이나 서버 바이너리를 함께 배포할 경우 각 패키지의 조건과 고지를 확인한다. [axe-core 소스와 라이선스](https://github.com/dequelabs/axe-core) · [PHP 라이선스](https://www.php.net/license/3_01.txt) · [Nginx 라이선스](https://nginx.org/LICENSE) · [MongoDB SSPL](https://www.mongodb.com/legal/licensing/server-side-public-license)

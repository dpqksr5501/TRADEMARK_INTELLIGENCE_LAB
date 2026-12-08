# 모델 평가 자산 출처

## 종합 평가 배경

- `data/benchmark_backgrounds/bikepolo.jpg`는 Radek Kołakowski의 **bikepolo**다. Open Images의 1024×576 JPEG를 사용한다. [원 게시물](https://www.flickr.com/photos/radekkolakowski/9121544854) · [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/) · [Open Images 권리 고지](https://storage.googleapis.com/openimages/web/factsfigures_v7.html)
- `inspection.webp`는 이 프로젝트에서 생성한 추상 종이 도형 이미지이고, `shape-study.webp`는 프로젝트에서 만든 기하 도형이다.
- 종합 평가의 장면은 위 세 배경에 알려진 로고를 합성해 만든다. 이전 수치와 비교할 수 있도록 세 파일의 원본 바이트와 로딩 순서를 보존했다. 합성 장면의 보고 수치는 독립 촬영 데이터의 성능 추정과 구분한다.

## 도형과 가중치

- 합성 상표와 픽셀 주석은 `ml/datasets/fixtures.py`와 관련 평가 스크립트에서 생성한다. 보고서에 사용한 타사 사진과 아이콘의 크레디트는 별도 고지에 남아 있다. [외부 자산 고지](THIRD_PARTY_NOTICES.md)
- RF-DETR Small·Nano와 RT-DETR R18vd의 로컬 로더는 설정과 safetensors 체크섬을 확인한다. [Small 고정본](https://huggingface.co/Roboflow/rf-detr-small/tree/3bdc465063270f99769da5a1b4c00c68bd2d439d) · [Nano 고정본](https://huggingface.co/Roboflow/rf-detr-nano/tree/9f201577d9415f0378084748d27ae686e6b3600) · [R18vd 고정본](https://huggingface.co/PekingU/rtdetr_r18vd/tree/ac77a11ff0170a41b771c03264987f8ce2b0d753)
- DINOv2-S와 별도 비교한 ResNet-18 가중치는 로컬에서 해시를 검증한다. 모델 파일과 외부 학습 데이터는 Git에 포함하지 않는다. [DINOv2 모델 카드](https://github.com/facebookresearch/dinov2/blob/main/MODEL_CARD.md) · [ResNet-18 고정본](https://huggingface.co/microsoft/resnet-18/tree/f45a6faa12e0381f5620c5c8d7e916bca90f2c44)
- 기존 연구는 T-RADAR, FADE와 TURPAT-Logo-3K를 검토했다. 비교 구현은 자체 합성 데이터와 Open Images를 사용했다. [T-RADAR 조건](https://raw.githubusercontent.com/yongchoooon/tradar/main/LICENSE) · [FADE 가중치 조건](https://huggingface.co/MrFrogIsMe/vertag-fade) · [TURPAT 발표](https://www.bmva.org/bmvc/2026/proceedings/papers/paper_01843.html)

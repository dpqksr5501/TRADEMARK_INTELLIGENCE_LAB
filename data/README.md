# 재현형 실제 브랜드 로고 DB 및 평가 시드 (`data/`)

이 디렉터리에는 저작권·상표권 및 Git 저장소 용량을 안전하게 지키면서도, **어느 PC(회사 NVIDIA GPU 서버, 로컬 AMD GPU, CPU 서버)에서나 100% 동일한 실제 브랜드 로고 DB와 평가셋을 복원**할 수 있는 고정 매니페스트와 경량 시드 DB가 들어 있습니다.

## 포함 파일

- `brand_catalog_manifest.json`: 고정 커밋 SHA, 공식 원천 URL, 파일 SHA-256, 브랜드 패밀리 단위 분할(`train` 60% / `val` 20% / `test` 20%), 미등록 브랜드(`absent`), 니스 분류(`nice_classes`), 다국어 별칭(`aliases`), 라이선스 메타데이터.
- `ncl_13_2026_taxonomy.json`: 2026년 니스 분류 13판(`NCL 13-2026`) 개정(선글라스/안경→10류, 긴급차량→12류, 혀클리너→21류 등)을 반영한 지정상품 추천용 동적 외부 분류 테이블.
- `trademark_seed.sqlite`: GitHub에서 바로 열어볼 수 있는 경량 SQLite 시드 DB (상표 메타데이터·니스 분류·별칭·라이선스·출처 URL 포함, 이미지 바이너리 제외).
- `benchmark_backgrounds/`에는 종합 평가가 합성 장면을 만드는 데 사용하는 배경이 들어 있습니다. [자산 출처](../docs/DESIGN_AND_PROVENANCE.md)

## 회사 PC / 새 환경에서 1줄 복원 방법

```powershell
# 1. 실제 브랜드 로고 이미지 다운로드와 실험 매니페스트 생성
python -m ml.datasets.build_brand_db --cncf-brands 140 --simple-icon-brands 220 --manifest .lab/brand_catalog_manifest.json

# 2. 메타데이터를 새 로컬 SQLite 파일에 내보내기
python -m ml.datasets.seed_db --manifest .lab/brand_catalog_manifest.json --sqlite .lab/trademark_seed.sqlite

# 3. 비엔나 도형 분류 기반 다중·겹침 객체 데이터셋 생성 (Lucide 학습 / Tabler 미지원·교차 평가)
python -m ml.datasets.build_vienna_objects
```

> 상세 라이선스 및 상표권 준수 가이드: [docs/LICENSES_AND_COMPLIANCE.md](../docs/LICENSES_AND_COMPLIANCE.md)

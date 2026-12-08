# Third-party asset notices

The [project MIT license](../LICENSE) covers the project code. The following bundled images include material used under separate terms.

| File | Credit and license | Changes |
|---|---|---|
| [`data/benchmark_backgrounds/bikepolo.jpg`](../data/benchmark_backgrounds/bikepolo.jpg) | *bikepolo* by Radek Kołakowski. [Original](https://www.flickr.com/photos/radekkolakowski/9121544854) · [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/) | The bundled 1024×576 Open Images copy serves as a benchmark background. |
| [`docs/star-car-examples.png`](star-car-examples.png), lower panel | Photograph by Autoviva. [Original](https://www.flickr.com/photos/autovivacom/6143753505) · [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/) | Resized and annotated with detection and search boxes. |
| [`docs/star-car-examples.png`](star-car-examples.png), upper panel | Icons from [`@phosphor-icons/core` 2.1.1](https://www.npmjs.com/package/@phosphor-icons/core/v/2.1.1), under the MIT license reproduced below. | Rasterized, transformed, composed into a synthetic scene, and annotated. |

[Asset provenance and optional checkpoint licenses](DESIGN_AND_PROVENANCE.md) · [Commercial ML model & dataset license compliance](LICENSES_AND_COMPLIANCE.md)

## Reproducible manifest-only datasets (not bundled as images in Git)

- **CNCF Artwork** (`cncf/artwork`, pinned commit `64e9b173afa1ce482702ffa85d3f6cf60b49835a`): Files licensed under CC-BY-4.0 / Apache-2.0; project trademarks remain property of the Linux Foundation and respective CNCF projects. Referenced via manifest hashes only for nominative ML evaluation.
- **Simple Icons** (`simple-icons/simple-icons`, v14.15.0): SVG files dedicated to the public domain under CC0-1.0; depicted marks remain trademarks of their respective brand owners. Referenced via manifest hashes only.
- **Lucide Icons** (`lucide-static` 1.87.0, ISC License), **Bootstrap Icons** (`bootstrap-icons` 1.13.2, MIT License), and **Tabler Icons** (`@tabler/icons` 3.55.0, MIT License): Downloaded locally on demand to synthesize cross-family Vienna figurative object datasets.
- **Optional Open-Weight Models (Apache-2.0)**: `facebook/dinov2-small`, `facebook/dinov2-with-registers-base`, `google/siglip2-base-patch16-224`, `PekingU/rtdetr_r18vd`, `PekingU/rtdetr_v2_r50vd`, `Roboflow/rf-detr-small`, `Qwen/Qwen2.5-VL-7B-Instruct`, and `PaddlePaddle/PP-OCRv5`.

## Phosphor Icons license

```text
MIT License

Copyright (c) 2023 Phosphor Icons

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

"""Compare two local trademark images using the same checkpoint and inference batch."""

import argparse
import json
from pathlib import Path

from .encoders import PluggableVisualEncoder
from .vision import MAX_IMAGE_BYTES, decode_image


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('images', nargs=2, type=Path, metavar='IMAGE')
    parser.add_argument('--lora-dir', required=True, type=Path)
    parser.add_argument('--hf-cache', type=Path, default=Path('.lab/hf-cache'))
    parser.add_argument('--device', default='cpu')
    args = parser.parse_args()

    images = []
    for path in args.images:
        try:
            with path.open('rb') as stream:
                images.append(decode_image(stream.read(MAX_IMAGE_BYTES + 1)))
        except (OSError, ValueError) as error:
            parser.error(f'{path}: {error}')

    encoder = PluggableVisualEncoder('trademark-lora', checkpoint_dir=args.lora_dir,
                                     cache_dir=args.hf_cache, device=args.device)
    embeddings = encoder.embed(images, batch_size=2)
    score = float((embeddings[0] @ embeddings[1]).clip(-1.0, 1.0))
    print(json.dumps({'model_version': encoder.version, 'embedding_dim': encoder.embed_dim,
                      'device': encoder.runtime.backend, 'cosine_similarity': score}), flush=True)


if __name__ == '__main__':
    main()

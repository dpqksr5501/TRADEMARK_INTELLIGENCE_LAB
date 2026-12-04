"""Bounded, exact CPU search over immutable blocks of image features."""

from collections import OrderedDict
from dataclasses import dataclass
from itertools import islice
import os
from sys import getsizeof
from threading import Lock
from time import monotonic

import numpy as np

from .vision import DIMENSION


BLOCK_ROWS = 512
WORDMARK_FIELDS = dict.fromkeys(('wordmark_vector', 'wordmark_symbol', 'wordmark_text', 'wordmark_version',
                               'wordmark_emblem_revision'), 1)


class WordmarkIndexPending(ValueError):
    pass


def top_indices(scores, limit):
    """Order by descending score, then by already sorted document ID."""
    if len(scores) <= limit:
        selected = np.arange(len(scores))
    else:
        cutoff = np.partition(scores, len(scores) - limit)[-limit]
        ahead = np.flatnonzero(scores > cutoff)
        ties = np.flatnonzero(scores == cutoff)[:limit - len(ahead)]
        selected = np.concatenate((ahead, ties))
    return selected[np.lexsort((selected, -scores[selected]))]


def matrix(values):
    result = np.asarray(values, dtype=np.float32)
    if result.ndim != 2 or result.shape[1] < 16 or not np.isfinite(result).all():
        raise ValueError('Indexed vectors are invalid. Re-index affected images.')
    result.flags.writeable = False
    return result


def load_wordmark(row):
    whole = np.frombuffer(row['wordmark_vector'], '<f4')
    symbol = np.frombuffer(row['wordmark_symbol'], '<f4') if row.get('wordmark_symbol') else None
    return whole, symbol, row['wordmark_text']


@dataclass(frozen=True)
class VectorBlock:
    codes: tuple
    vectors: np.ndarray
    starts: np.ndarray | None = None
    regions: tuple = ()
    symbols: np.ndarray | None = None
    symbol_rows: np.ndarray | None = None
    texts: tuple = ()
    max_ocr_confidence: float = 1.

    @property
    def resident_bytes(self):
        arrays = sum(getsizeof(array) for array in (self.vectors, self.starts, self.symbols, self.symbol_rows)
                     if array is not None)
        codes = getsizeof(self.codes) + sum(getsizeof(code) for code in self.codes)
        regions = getsizeof(self.regions) + sum(getsizeof(box) + getsizeof(label) + 160 for box, label in self.regions)
        texts = getsizeof(self.texts) + sum(
            getsizeof(words) + sum(getsizeof(word) + getsizeof(word['text']) + 192 for word in words)
            for words in self.texts)
        return arrays + codes + regions + texts

    def vector_hits(self, query, limit):
        scores = self.vectors @ query
        if self.starts is None:
            return [(float(scores[i]), self.codes[i], None, '') for i in top_indices(scores, limit)]
        best_scores = np.maximum.reduceat(scores, self.starts)
        hits = []
        for i in top_indices(best_scores, limit):
            start = self.starts[i]
            end = self.starts[i + 1] if i + 1 < len(self.starts) else len(scores)
            box, label = self.regions[start + int(np.argmax(scores[start:end]))]
            hits.append((float(best_scores[i]), self.codes[i], box, label))
        return hits


def region_block(rows):
    codes, vectors, starts, regions = [], [], [], []
    for row in rows:
        boxes, features = row['regions'], row['region_vectors']
        if len(features) != len(boxes):
            raise ValueError('Mismatch between indexed regions and vectors.')
        labels = row.get('region_labels') or [''] * len(boxes)
        entries = [(feature, (tuple(box), label)) for feature, box, label in zip(features, boxes, labels, strict=True)
                   if feature is not None]
        if entries:
            codes.append(row['_id'])
            starts.append(len(vectors))
            for feature, region in entries:
                vectors.append(feature)
                regions.append(region)
    if vectors:
        offsets = np.asarray(starts, dtype=np.intp)
        offsets.flags.writeable = False
        return VectorBlock(tuple(codes), matrix(vectors), offsets, tuple(regions))
    return None


def wordmark_block(rows, version):
    if any(row.get('wordmark_version') != version for row in rows):
        raise WordmarkIndexPending('문자·도형 색인 준비 중입니다. 기존 이미지 색인 상태를 확인하세요.')
    whole, symbols, texts, symbol_rows = [], [], [], []
    for i, row in enumerate(rows):
        base, symbol, words = load_wordmark(row)
        whole.append(base)
        texts.append(words)
        if symbol is not None:
            symbols.append(symbol)
            symbol_rows.append(i)
    positions = np.asarray(symbol_rows, dtype=np.intp)
    positions.flags.writeable = False
    confidence = max((word['confidence'] for words in texts for word in words), default=1.)
    return VectorBlock(tuple(row['_id'] for row in rows), matrix(whole),
                       symbols=matrix(symbols) if symbols else None, symbol_rows=positions, texts=tuple(texts),
                       max_ocr_confidence=max(1., confidence))


def read_blocks(collection, mode, version):
    filters = {} if mode == 'wordmark' else {'embedding_model': version}
    columns = {
        'global': {'global_vector': 1},
        'region': {'region_vectors': 1, 'regions': 1, 'region_labels': 1},
        'wordmark': WORDMARK_FIELDS,
    }[mode]
    with collection.find(filters, columns).sort('_id', 1).batch_size(BLOCK_ROWS) as cursor:
        while rows := list(islice(cursor, BLOCK_ROWS)):
            if mode == 'region':
                if block := region_block(rows):
                    yield block
            elif mode == 'wordmark':
                yield wordmark_block(rows, version)
            else:
                yield VectorBlock(tuple(row['_id'] for row in rows), matrix([row['global_vector'] for row in rows]))


@dataclass(frozen=True)
class Snapshot:
    revision: int
    expires: float
    blocks: tuple | None
    resident_bytes: int
    ann_index: object | None = None


class ImageSearchIndex:
    def __init__(self, images, revisions, capacity_bytes=256 * 1024 * 1024, refresh_seconds=60):
        if capacity_bytes < 0 or refresh_seconds <= 0:
            raise ValueError('The image cache needs a non-negative memory budget and a positive refresh interval.')
        self.images = images
        self.revisions = revisions
        self.capacity_bytes = capacity_bytes
        self.refresh_seconds = refresh_seconds
        self.ann_backend = os.environ.get('LAB_ANN_BACKEND', 'auto').strip().lower()
        self.ann_min_rows = int(os.environ.get('LAB_ANN_MIN_ROWS', '10000'))
        self._lock = Lock()
        self._snapshots = OrderedDict()

    def changed(self):
        self.revisions.update_one({'_id': 'image-search'}, {'$inc': {'revision': 1}}, upsert=True)

    def discard_expired(self):
        if self._lock.acquire(blocking=False):
            try:
                now = monotonic()
                for key in [key for key, entry in self._snapshots.items() if entry.expires <= now]:
                    del self._snapshots[key]
            finally:
                self._lock.release()

    def blocks(self, mode, version):
        if self.capacity_bytes == 0:
            return read_blocks(self.images, mode, version)
        key = (mode, version)
        with self._lock:
            marker = self.revisions.find_one({'_id': 'image-search'}, {'revision': 1})
            revision = marker['revision'] if marker else 0
            entry = self._snapshots.get(key)
            if entry is None or entry.revision != revision or entry.expires <= monotonic():
                # Store the revision observed before reading. A write during the
                # scan invalidates this snapshot on the next search.
                now = monotonic()
                self._snapshots = OrderedDict((k, v) for k, v in self._snapshots.items()
                                              if k != key and v.revision == revision and v.expires > now)
                entry = self._load(mode, version, revision)
                self._snapshots[key] = entry
            self._snapshots.move_to_end(key)
        return entry.blocks if entry.blocks is not None else read_blocks(self.images, mode, version)

    def search_global(self, query, version, limit):
        """Use Faiss ANN snapshot when available for large corpora, else exact block scan."""
        if self.capacity_bytes > 0:
            key = ('global', version)
            _ = self.blocks('global', version)
            with self._lock:
                entry = self._snapshots.get(key)
                ann = entry.ann_index if entry is not None else None
            if ann is not None:
                return [(score, code, None, '') for score, code, _ in ann.search(query, limit)]
        return None

    def _load(self, mode, version, revision):
        blocks = []
        used = 0
        retained = sum(entry.resident_bytes for entry in self._snapshots.values())
        loader = read_blocks(self.images, mode, version)
        try:
            for block in loader:
                used += block.resident_bytes
                if used > self.capacity_bytes:
                    return Snapshot(revision, monotonic() + self.refresh_seconds, None, 0)
                while used + retained > self.capacity_bytes:
                    _, expired = self._snapshots.popitem(last=False)
                    retained -= expired.resident_bytes
                blocks.append(block)
        finally:
            loader.close()
        ann_index = None
        if mode == 'global' and blocks and self.ann_backend != 'numpy':
            total_rows = sum(len(b.codes) for b in blocks)
            if total_rows >= self.ann_min_rows:
                try:
                    from ml.retrieval.ann_index import ScalableVectorIndex, faiss_available
                    if faiss_available():
                        all_vecs = np.concatenate([b.vectors for b in blocks], axis=0)
                        all_codes = [code for b in blocks for code in b.codes]
                        ann_index = ScalableVectorIndex(all_vecs.shape[1], backend=self.ann_backend).build(all_vecs, all_codes)
                except Exception:
                    ann_index = None
        return Snapshot(revision, monotonic() + self.refresh_seconds, tuple(blocks), used, ann_index=ann_index)

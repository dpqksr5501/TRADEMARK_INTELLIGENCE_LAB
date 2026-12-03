"""Measure exact image search with repeatable local synthetic vectors."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from heapq import nsmallest
import json
from types import SimpleNamespace
from uuid import uuid4

import numpy as np
from pymongo import MongoClient

from read_api.catalog import Catalog
from read_api.image_index import BLOCK_ROWS, VectorBlock
from read_api.vision import DIMENSION
from scripts.benchmark_search import peak_memory_mib, sample_time, stats


MODEL = 'local-index-benchmark'
TOP = 10


def make_vectors(size):
    random = np.random.default_rng(20261203)
    vectors = random.standard_normal((size, DIMENSION), dtype=np.float32)
    vectors /= np.linalg.norm(vectors, axis=1)[:, None]
    return vectors


def ensure_equal(actual, expected):
    assert [hit['code'] for hit in actual] == [hit['code'] for hit in expected]
    np.testing.assert_allclose([hit['score'] for hit in actual], [hit['score'] for hit in expected], atol=1e-6)


def document_scan(catalog, query):
    # Former query shape, with the 2,000-record check lifted just for measurement.
    with catalog.images.find({'embedding_model': MODEL}, {'global_vector': 1}).batch_size(12) as rows:
        ranked = ((float(np.asarray([row['global_vector']], dtype=np.float32)[0] @ query), row['_id']) for row in rows)
        hits = nsmallest(TOP, ranked, key=lambda hit: (-hit[0], hit[1]))
    return catalog._attach_names([{'score': min(1., score), 'code': code} for score, code in hits])


def seed_gallery(catalog, vectors):
    for start in range(0, len(vectors), BLOCK_ROWS):
        batch = vectors[start:start + BLOCK_ROWS]
        catalog.images.insert_many([
            {'_id': f'IMG-{i:07d}', 'embedding_model': catalog.encoder.version, 'global_vector': row.tolist()}
            for i, row in enumerate(batch, start)
        ])
        catalog.trademarks.insert_many([
            {'_id': f'IMG-{i:07d}', 'name': f'Mark {i}'} for i in range(start, start + len(batch))
        ])
    catalog.image_search.changed()


def mongo_benchmark(uri, size, samples):
    # Use a separate database for every run. Keep it available for inspection.
    with MongoClient(uri, timeoutMS=20000, serverSelectionTimeoutMS=5000) as mongo:
        db = mongo[f'lab_index_bench_{uuid4().hex[:12]}']
        catalog = Catalog(db, SimpleNamespace(version=MODEL), refresh_seconds=600)
        streaming = Catalog(db, catalog.encoder, cache_mib=0)
        vectors = make_vectors(size)
        seed_gallery(catalog, vectors)
        offsets = np.linspace(0, size - 1, samples, dtype=int)
        _, cold = sample_time(catalog._vector_results, vectors[0], 'global', TOP)
        timings = {key: [] for key in ('document_scan', 'warm_index', 'streaming')}
        expected_results = []
        for i in offsets:
            expected, duration = sample_time(document_scan, catalog, vectors[i])
            expected_results.append(expected)
            timings['document_scan'].append(duration)
            actual, duration = sample_time(catalog._vector_results, vectors[i], 'global', TOP)
            timings['warm_index'].append(duration)
            ensure_equal(actual, expected)
            actual, duration = sample_time(streaming._vector_results, vectors[i], 'global', TOP)
            timings['streaming'].append(duration)
            ensure_equal(actual, expected)
        with ThreadPoolExecutor(max_workers=4) as pool:
            parallel = list(pool.map(lambda i: sample_time(catalog._vector_results, vectors[i], 'global', TOP), offsets))
        for (actual, _), expected in zip(parallel, expected_results, strict=True):
            ensure_equal(actual, expected)
        limited = Catalog(db, catalog.encoder, cache_mib=1)
        ensure_equal(limited._vector_results(vectors[offsets[0]], 'global', TOP), expected_results[0])
        index_mib = sum(block.resident_bytes for block in catalog.image_search.blocks('global', MODEL)) / 1024**2
        print(json.dumps({'database': db.name, 'records': size, 'equivalent_top10': samples, 'cold_ms': round(cold, 3),
                          'warm_4_concurrent': stats([duration for _, duration in parallel]),
                          'estimated_index_mib': round(index_mib, 2),
                          **{name: stats(values) for name, values in timings.items()}}, indent=2), flush=True)


def matrix_benchmark(size, samples):
    vectors = make_vectors(size)
    blocks = [VectorBlock(tuple(range(start, min(start + BLOCK_ROWS, size))), vectors[start:start + BLOCK_ROWS])
              for start in range(0, size, BLOCK_ROWS)]

    def search(query):
        return nsmallest(TOP, (hit for block in blocks for hit in block.vector_hits(query, TOP)),
                         key=lambda hit: (-hit[0], hit[1]))

    timings = []
    for i in np.linspace(0, size - 1, samples, dtype=int):
        scores = vectors @ vectors[i]
        expected = np.argsort(-scores, kind='stable')[:TOP].tolist()
        hits, duration = sample_time(search, vectors[i])
        assert [hit[1] for hit in hits] == expected
        timings.append(duration)
    return {'vectors': size, 'vector_mib': round(vectors.nbytes / 1024**2, 2),
            'equivalent_top10': samples, **stats(timings)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mongo-uri')
    parser.add_argument('--mongo-records', type=int, default=10_000)
    parser.add_argument('--matrix-records', type=int, default=100_000)
    parser.add_argument('--queries', type=int, default=20)
    args = parser.parse_args()
    if min(args.mongo_records, args.matrix_records) < TOP or args.queries < 1:
        parser.error('Need at least 10 records and one query.')
    if args.mongo_uri:
        mongo_benchmark(args.mongo_uri, args.mongo_records, args.queries)
    print(json.dumps({'memory_only': matrix_benchmark(args.matrix_records, args.queries),
                      'benchmark_process_peak_mib': peak_memory_mib()}, indent=2), flush=True)


if __name__ == '__main__':
    main()

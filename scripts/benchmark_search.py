"""Compare fixed CPU region paths with annotated synthetic marks."""

import argparse
import ctypes
import json
import os
from pathlib import Path
import platform
from statistics import median
import time

import numpy as np

from ml.datasets.fixtures import SHAPES, example
from ml.retrieval.vision import DIMENSION, DinoEncoder, MODEL_REVISION, propose_regions


def sample_time(function, *args):
    start = time.perf_counter()
    result = function(*args)
    return result, (time.perf_counter() - start) * 1000


def stats(samples):
    return {'n': len(samples), 'p50_ms': round(median(samples), 3),
            'p95_ms': round(float(np.percentile(samples, 95)), 3)}


def peak_memory_mib():
    if os.name != 'nt':
        import resource
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return round(peak / (1024 ** 2 if platform.system() == 'Darwin' else 1024), 1)

    from ctypes import wintypes

    class Counters(ctypes.Structure):
        _fields_ = [('cb', wintypes.DWORD), ('PageFaultCount', wintypes.DWORD)] + [
            (name, ctypes.c_size_t) for name in ('PeakWorkingSetSize', 'WorkingSetSize',
                'QuotaPeakPagedPoolUsage', 'QuotaPagedPoolUsage', 'QuotaPeakNonPagedPoolUsage',
                'QuotaNonPagedPoolUsage', 'PagefileUsage', 'PeakPagefileUsage')]

    kernel = ctypes.WinDLL('kernel32', use_last_error=True)
    kernel.GetCurrentProcess.restype = wintypes.HANDLE
    get_info = ctypes.WinDLL('psapi', use_last_error=True).GetProcessMemoryInfo
    get_info.argtypes = (wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD)
    get_info.restype = wintypes.BOOL
    counters = Counters()
    counters.cb = ctypes.sizeof(counters)
    if not get_info(kernel.GetCurrentProcess(), ctypes.byref(counters), counters.cb):
        return None
    return round(counters.PeakWorkingSetSize / 1024**2, 1)


def iou(a, b):
    x0, y0, x1, y1 = a
    u0, v0, u1, v1 = b
    intersection = max(0, min(x1, u1) - max(x0, u0)) * max(0, min(y1, v1) - max(y0, v0))
    return intersection / ((x1-x0)*(y1-y0) + (u1-u0)*(v1-v0) - intersection)


def origin_rank(query, gallery, source):
    if query is None:
        return None
    # Each code contributes only its best region, even when multiple regions receive top scores.
    scores = [(max(float(vector @ query) for vector in vectors if vector is not None), code)
              for code, vectors in enumerate(gallery) if any(vector is not None for vector in vectors)]
    order = [code for _, code in sorted(scores, key=lambda pair: (-pair[0], pair[1]))]
    return order.index(source) + 1 if source in order else None


def region_benchmark(encoder):
    def serial(image, boxes):
        return [encoder.embed([image.crop(box)])[0] for box in boxes]

    def batch(image, boxes):
        return encoder.embed([image.crop(box) for box in boxes])

    methods = {'serial_crop': (serial, 3, 3), 'batch_crop': (batch, 1, 3),
               'shared_patch': (encoder.shared_regions, 1, 1)}
    _, cold = sample_time(encoder.embed, [example(0)[0]])
    result = {'first_cpu_forward_including_load_ms': round(cold, 3), 'methods': {}}
    queries = [(kind, version, *example(kind, version)) for version in (1, 2) for kind in range(len(SHAPES))]
    serial_outputs = []
    for name, (method, calls, images) in methods.items():
        gallery = [method(*example(kind)) for kind in range(len(SHAPES))]
        latencies = []
        ranks = [[], [], []]
        shared_missing = 0
        drift = 0.0
        for index, (source, version, image, boxes) in enumerate(queries):
            features, latency = sample_time(method, image, boxes)
            latencies.append(latency)
            if name == 'serial_crop':
                serial_outputs.append(np.asarray(features))
            if name == 'batch_crop':
                drift = max(drift, float(np.max(np.abs(features - serial_outputs[index]))))
            for region, vector in enumerate(features):
                shared_missing += vector is None
                ranks[region].append(origin_rank(vector, gallery, source))
        flattened = [rank for group in ranks for rank in group]
        entry = {**stats(latencies), 'forwards_per_three_regions': calls, 'images_per_query': images,
                 'region_queries': len(flattened), 'unrepresented_queries': shared_missing,
                 'origin_hit_at_1': sum(rank == 1 for rank in flattened),
                 'origin_hit_at_3': sum(rank is not None and rank <= 3 for rank in flattened),
                 'small_region_hit_at_1': sum(rank == 1 for rank in ranks[2]), 'small_region_queries': len(ranks[2])}
        if name == 'batch_crop':
            entry['max_abs_difference_vs_serial'] = drift
        result['methods'][name] = entry

    coverage = []
    for source, version, image, boxes in queries:
        proposed, latency = sample_time(propose_regions, image)
        coverage.append((latency, [max((iou(box, proposal) for proposal in proposed), default=0) for box in boxes]))
    overlaps = [value for _, scores in coverage for value in scores]
    result['connected_components'] = {**stats([latency for latency, _ in coverage]), 'regions': len(overlaps),
                                      'regions_iou_at_least_0_5': sum(value >= .5 for value in overlaps)}
    return result


def vector_benchmark():
    rng = np.random.default_rng(20261203)
    result = {}
    for rows in (10_000, 100_000):
        matrix = rng.standard_normal((rows, DIMENSION), dtype=np.float32)
        matrix /= np.linalg.norm(matrix, axis=1, keepdims=True)
        query = matrix[rows // 2].copy()

        def exact():
            score = matrix @ query
            top = np.argpartition(score, -10)[-10:]
            return int(top[np.argmax(score[top])])

        exact()
        timings = []
        for _ in range(20):
            index, latency = sample_time(exact)
            if index != rows // 2:
                raise AssertionError('Exact search did not find the matching vector.')
            timings.append(latency)
        result[str(rows)] = {**stats(timings), 'matrix_mib': round(matrix.nbytes / 1024**2, 2)}
        del matrix
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model', type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    encoder = DinoEncoder(args.model)
    timings = region_benchmark(encoder)
    result = {'input': 'six original geometric marks, 224x224; shifted or overlapping query variants',
              'platform': platform.platform(), 'cpu': platform.processor(), 'torch': encoder._torch.__version__,
              'model_revision': MODEL_REVISION, 'sha_version': encoder.version, 'region_experiment': timings}
    result['region_process_peak_mib_before_scale_test'] = peak_memory_mib()
    result['exact_synthetic_vectors'] = vector_benchmark()
    result['whole_process_peak_mib'] = peak_memory_mib()
    text = json.dumps(result, indent=2) + '\n'
    if args.output:
        args.output.write_text(text, encoding='utf-8')
    print(text, end='')


if __name__ == '__main__':
    main()

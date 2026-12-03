"""Optional whole-HTTP-path measurement of API process-tree memory and worker lifetime."""

from base64 import b64encode
import json
import os
from pathlib import Path
from time import monotonic, perf_counter, sleep

import numpy as np
import psutil


def profile(directory, sign_in, request):
    root = psutil.Process(int(os.environ['LAB_QA_API_PID']))
    def snapshot():
        procs = [root, *root.children(recursive=True)]
        return {'pids': sorted(p.pid for p in procs),
                'rss_mib': round(sum(p.memory_info().rss for p in procs) / 2**20, 2)}

    client, csrf = sign_in()
    before = snapshot()
    request(client, '/search/name?q=Orbit')
    request(client, '/search/image', method='POST', token=csrf, payload={'code': 'SYN-01', 'mode': 'hash'})
    if os.environ.get('LAB_MODEL_DIR'):
        cached = request(client, '/search/image', method='POST', token=csrf, payload={'code': 'SYN-01', 'mode': 'global'})
        assert cached['query_inferences'] == 0
    basic = snapshot()
    assert basic['pids'] == before['pids']
    report = {'scope': 'API process tree RSS; excludes database, PHP, Nginx and browser',
              'configured_idle_seconds': int(os.environ['LAB_AI_IDLE_SECONDS']), 'startup': before, 'basic_and_cached': basic,
              'cpu_thread_limit': int(os.environ['LAB_CPU_THREADS']), 'cycles': []}
    if os.environ.get('LAB_PHOTO_DETECTOR_DIR'):
        image = b64encode((Path(__file__).resolve().parents[1] / 'public' / 'bikepolo.jpg').read_bytes()).decode()
        reference = None
        for cycle in range(2):
            times = []
            for _ in range(7):
                start = perf_counter()
                result = request(client, '/objects', method='POST', payload={'image': image}, token=csrf)
                times.append(round((perf_counter() - start) * 1000, 2))
                if reference is None:
                    reference = result['objects']
                assert result['objects'] == reference
            warm = snapshot()
            assert set(warm['pids']) > set(before['pids'])
            deadline = monotonic() + report['configured_idle_seconds'] + 15
            while monotonic() < deadline:
                sleep(.5)
                idle = snapshot()
                if idle['pids'] == before['pids']:
                    break
            assert idle['pids'] == before['pids']
            report['cycles'].append({'cold_http_ms': times[0], 'warm_http_ms': times[1:],
                                     'warm_http_p95_ms': round(float(np.percentile(times[1:], 95)), 2),
                                     'active': warm, 'after_idle': idle})
        assert set(report['cycles'][0]['active']['pids']) != set(report['cycles'][1]['active']['pids'])
    (directory / 'local-ai-profile.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print('PASS: process tree verified for lightweight reads and configured inference lifecycle.', flush=True)

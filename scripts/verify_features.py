"""End-to-end checks using the real gateway, PHP sessions, MongoDB and a local browser."""

import argparse
from base64 import b64encode
from datetime import datetime, timezone
from http.cookiejar import CookieJar
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from types import SimpleNamespace
from urllib.error import HTTPError
from urllib.parse import urlencode
from urllib.request import HTTPCookieProcessor, ProxyHandler, Request, build_opener
from unittest.mock import patch as mock_patch

import numpy as np
from PIL import Image, ImageDraw
from pymongo import MongoClient

from read_api.catalog import Catalog
from read_api.fixtures import example, write_fixtures
from read_api.image_index import load_wordmark
from read_api.jobs import Jobs, load_manifest
from read_api.names import latin_fold, match_name, normalize_name, word_key
from read_api.vision import DinoEncoder, png_bytes
from read_api.wordmarks import EMBLEM_REVISION, compare_wordmarks
from scripts.lab import Client, expect, form_token
from scripts.verify_workspace import verify_workspace


ORIGIN = os.environ.get('LAB_ORIGIN', '')
MODEL_DIR = os.environ.get('LAB_MODEL_DIR', '')


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def sign_in():
    client = Client()
    port = int(ORIGIN.rsplit(':', 1)[1])
    token = form_token(expect(client.request(port, '/'), 200, 'source'))
    expect(client.request(port, '/login', {'csrf': token, 'password': os.environ['LAB_ADMIN_PASSWORD']}), 303)
    return client.opener, form_token(expect(client.request(port, '/'), 200))


def request(client, path, expected=200, *, method='GET', payload=None, token=None):
    headers = {'Connection': 'close'}
    if token is not None:
        headers['X-Lab-CSRF'] = token
    data = None
    if payload is not None:
        data = json.dumps(payload).encode('ascii')
        headers['Content-Type'] = 'application/json'
    try:
        response = client.open(Request(ORIGIN + '/api/lab' + path, data=data, headers=headers, method=method),
                               timeout=85)
    except HTTPError as error:
        response = error
    with response:
        raw = response.read()
        require(response.code == expected, f'{method} {path}: HTTP {response.code}, expected {expected}: {raw[:450]!r}')
        if response.headers.get_content_type() == 'application/json':
            return json.loads(raw)
        return raw


def run_jobs(*args):
    command = [sys.executable, '-B', '-X', 'utf8', '-m', 'read_api.jobs']
    if MODEL_DIR:
        command.extend(['--model-dir', MODEL_DIR])
    done = subprocess.run(command + [str(arg) for arg in args], capture_output=True, check=True,
                          text=True, encoding='utf-8', timeout=170)
    return json.loads(done.stdout)


def abandon_after_first_write(manifest):
    encoder = DinoEncoder(Path(MODEL_DIR)) if MODEL_DIR else None
    with MongoClient(os.environ['LAB_MONGODB_URI'], timeoutMS=5000) as mongo:
        db = mongo[os.environ['LAB_DB_NAME']]
        jobs = Jobs(db, Catalog(db, encoder), lease_seconds=1)
        job = jobs.claim()
        require(job is not None, 'No job was available to claim.')
        _, records = load_manifest(manifest)
        jobs.index_record(records[0], job)
        os._exit(17)


def verify_imports(directory):
    manifest = write_fixtures(directory / 'fixtures')
    body = json.loads(manifest.read_text(encoding='utf-8'))
    body['trademarks'][0]['aliases'] = ['Đăng Quang', 'ดาวสมุทร', '별빛 도형', 'Orbit Ring', 'đăng quang']
    manifest.write_text(json.dumps(body, ensure_ascii=False), encoding='utf-8')
    run_jobs('watch', 'orbit')
    run_jobs('watch', 'ดาวสมุทร')
    first = run_jobs('enqueue', manifest)
    require(run_jobs('enqueue', manifest) == first, 'Repeated enqueue created a new job.')
    crashed = subprocess.run([sys.executable, '-B', '-m', 'scripts.verify_features', str(directory),
                              '--abandon', str(manifest)], timeout=95, capture_output=True)
    require(crashed.returncode == 17, f'Could not simulate data written before the checkpoint: {crashed.stderr!r}')
    require(len(run_jobs('alerts')) == 2, 'Expected a name alert and an alias alert before the restart.')
    time.sleep(1.2)
    done = run_jobs('worker')
    require(len(done) == 1 and done[0]['status'] == 'completed' and done[0]['indexed'] == 6, f'Unexpected jobs: {done}')
    require(run_jobs('worker') == [], 'The completed job ran twice.')
    state = run_jobs('status')[0]
    require(state['attempts'] == 2 and state['next'] == 6, 'The abandoned lease was not reclaimed.')
    alerts = run_jobs('alerts')
    require(len(alerts) == 7 and [(a['code'], a['term']) for a in alerts if a['term'] == 'ดาวสมุทร'] ==
            [('SYN-01', 'ดาวสมุทร')], 'Retry created a duplicate or lost an alias alert.')
    with MongoClient(os.environ['LAB_MONGODB_URI'], timeoutMS=5000) as mongo:
        catalog = Catalog(mongo[os.environ['LAB_DB_NAME']])
        saved = catalog.images.find_one({'_id': 'SYN-01'}, {'raw': 1, 'regions': 1})
        cached = catalog.index_image('SYN-01', saved['raw'], [], replace=False)
        require(cached['cached'], 'Upgrade changed existing same-file regions during an import retry.')
        require(catalog.images.find_one({'_id': 'SYN-01'})['regions'] == saved['regions'], 'Prior regions were lost.')
        aliases = catalog.trademarks.find_one({'_id': 'SYN-01'})['aliases']
        require(aliases == body['trademarks'][0]['aliases'][:-1], 'Alternate names were lost or duplicated on retry.')
        worker = Jobs(catalog.trademarks.database, catalog)
        old_job = {'_id': 'old', 'created': datetime(2020, 1, 1, tzinfo=timezone.utc)}
        worker.index_record(('SYN-01', 'Orbit Triangle', saved['raw'], [], None, None, None), old_job)
        worker.index_record(('SYN-01', 'Orbit Triangle', saved['raw'], [], None, ['Old Alias'], None), old_job)
        require(catalog.trademarks.find_one({'_id': 'SYN-01'})['aliases'] == aliases,
                'An older manifest removed current alternate names.')
    print('PASS: manifest enqueue was idempotent; a stopped worker resumed and produced 7 unique name and alias alerts.',
          flush=True)
    return manifest


def verify_image_watches(directory, executable):
    with MongoClient(os.environ['LAB_MONGODB_URI'], timeoutMS=5000) as mongo:
        db = mongo[os.environ['LAB_DB_NAME']]
        same = db.lab_images.find_one({'_id': 'SYN-01'}, {'raw': 1})['raw']
        other = db.lab_images.find_one({'_id': 'SYN-02'}, {'raw': 1})['raw']
        (directory / 'watch-same.png').write_bytes(same)
        (directory / 'watch-different.png').write_bytes(other)
        manifest = directory / 'watch-manifest.json'
        records = [
            {'name': 'Imported figure', 'image': 'watch-same.png', 'source': {
                'office': office, 'application': '0007', 'publication': 'TEST-01',
                'url': 'https://example.test/publications/01',
            }} for office in ('VN', 'TH')
        ]
        records.append({'name': 'Different imported figure', 'code': 'WATCH-OTHER', 'image': 'watch-different.png'})
        manifest.write_text(json.dumps({'trademarks': records}), encoding='utf-8')
        watch = run_jobs('watch-image', 'SYN-01', '--min-score', '.999')
        queued = run_jobs('enqueue', manifest)['job']
        crashed = subprocess.run([sys.executable, '-B', '-m', 'scripts.verify_features', str(directory),
                                  '--abandon', str(manifest)], timeout=95, capture_output=True)
        require(crashed.returncode == 17, f'Image-watch crash simulation failed: {crashed.stderr!r}')
        require(db.lab_alerts.count_documents({'kind': 'image'}) == 1, 'First watch alert was not persisted.')
        time.sleep(1.2)
        require(run_jobs('worker')[0]['status'] == 'completed', 'Failed to resume a sourced image-watch import.')
        require(db.lab_jobs.find_one({'_id': queued})['image_checks'] ==
                {'compared': 3, 'matches': 2, 'unavailable': 0}, 'Image comparison counts are incorrect.')
        client, _ = sign_in()
        alerts = [a for a in request(client, '/alerts')['alerts'] if a.get('kind') == 'image']
        require(len(alerts) == 2 and {a['source']['office'] for a in alerts} == {'VN', 'TH'} and
                len({a['code'] for a in alerts}) == 2 and all(a['reference_code'] == 'SYN-01' and
                a['model'] == watch['model'] and a['score'] >= .999 for a in alerts),
                'Alerts lost provenance, matched a different image or duplicated a retry.')

        db.lab_image_watches.update_one({'_id': 'SYN-01'}, {'$set': {'model': 'retired-model-for-test'}})
        # A later issue can repeat the same application without changing its identity.
        records[0]['source']['publication'] = 'TEST-02'
        manifest.write_text(json.dumps({'trademarks': records[:1]}), encoding='utf-8')
        repeated = run_jobs('enqueue', manifest)['job']
        require(queued != repeated and run_jobs('worker')[0]['status'] == 'completed', 'Later issue failed to import.')
        require(db.lab_jobs.find_one({'_id': repeated})['image_checks'] ==
                {'compared': 0, 'matches': 0, 'unavailable': 1}, 'A retired watch model was compared or hidden.')
        require(db.lab_alerts.count_documents({'kind': 'image'}) == 2, 'A repeated application duplicated an alert.')
        require(db.trademarks.count_documents({'source.application': '0007'}) == 2,
                'Same application identifier from two offices was merged or duplicated.')
        if os.environ.get('LAB_WORDMARK_MODEL_DIR'):
            watch = run_jobs('watch-image', 'SYN-01', '--mode', 'whole-symbol', '--min-score', '.999')
            records[0]['source']['publication'] = 'TEST-03'
            manifest.write_text(json.dumps({'trademarks': records[:1]}), encoding='utf-8')
            queued = run_jobs('enqueue', manifest)['job']
            require(run_jobs('worker')[0]['status'] == 'completed', 'Whole-symbol watch import failed.')
            require(db.lab_jobs.find_one({'_id': queued})['image_checks'] ==
                    {'compared': 1, 'matches': 1, 'unavailable': 0}, 'Whole-symbol watch did not compare its descriptors.')
            alert = db.lab_alerts.find_one({'kind': 'image', 'mode': 'whole-symbol'})
            require(alert and alert['model'] == watch['model'] and alert['score'] >= .999 and
                    db.lab_alerts.count_documents({'kind': 'image'}) == 3, 'Whole-symbol alert mixed score versions.')
    from playwright.sync_api import expect as browser_expect, sync_playwright

    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(executable_path=executable, headless=True,
                                             args=['--disable-background-networking', '--disable-component-update'])
        page = browser.new_page()
        page.goto(ORIGIN + '/')
        page.get_by_label('로컬 비밀번호').fill(os.environ['LAB_ADMIN_PASSWORD'])
        page.get_by_role('button', name='로그인').click()
        page.goto(ORIGIN + '/lab#review')
        page.locator('#activity-refresh').click()
        activity = page.locator('#activity')
        browser_expect(activity).to_contain_text('TH 0007')
        browser_expect(activity).to_contain_text('이미지 비교 불가 1건')
        if os.environ.get('LAB_WORDMARK_MODEL_DIR'):
            browser_expect(activity).to_contain_text('전체·심벌 유사도 1.000')
        browser.close()
    print('PASS: cross-office identities, image watch matches, retry deduplication and unavailable watch versions.', flush=True)


def verify_image_index(database, model):
    catalog = Catalog(database, SimpleNamespace(version=model), refresh_seconds=1)
    rows = list(catalog.images.find({'wordmark_version': catalog.wordmark_version}).sort('_id', 1))
    codes = [row['_id'] for row in rows]
    metadata = {row['_id']: row for row in catalog.trademarks.find({'_id': {'$in': codes}})}
    assert len(rows) == 6
    for content in ([], [{'text': 'Đăng Quang', 'confidence': .96}]):
        whole, symbol, _ = load_wordmark(rows[-1])
        expected = sorted(((compare_wordmarks((whole, symbol, content), load_wordmark(row),
                                              metadata[code]['name'], metadata[code].get('aliases', ())), code)
                           for code, row in zip(codes, rows, strict=True)), key=lambda hit: (-hit[0], hit[1]))[:3]
        blocks = catalog.image_search.blocks('wordmark', catalog.wordmark_version)
        actual = [hit for block in blocks for hit in catalog._wordmark_hits(block, whole, symbol, content, 3)]
        assert [hit['code'] for hit in actual] == [code for _, code in expected]
        np.testing.assert_allclose([hit['score'] for hit in actual], [score for score, _ in expected], atol=1e-6)

    first = rows[0]
    vector = first['region_vectors'][0]
    labels = first['region_labels']
    with mock_patch('read_api.image_index.monotonic', return_value=100) as clock:
        original = catalog._vector_results(vector, 'region', 6)
        assert next(hit for hit in original if hit['code'] == first['_id'])['component'] == labels[0]
        update = {'_id': first['_id']}
        catalog.images.update_one(update, {'$set': {'region_labels': ['Externally edited', *labels[1:]]}})
        try:
            assert catalog._vector_results(vector, 'region', 6) == original
            clock.return_value = 102
            catalog.image_search.discard_expired()
            refreshed = catalog._vector_results(vector, 'region', 6)
            assert next(hit for hit in refreshed if hit['code'] == first['_id'])['component'] == 'Externally edited'
        finally:
            catalog.images.update_one(update, {'$set': {'region_labels': labels}})
    print('PASS: cached wordmark scores matched the reference and an unmarked edit appeared after expiry.', flush=True)


def verify_http(manifest):
    request(build_opener(ProxyHandler({}), HTTPCookieProcessor(CookieJar())), '/capabilities', 401)
    client, csrf = sign_in()
    available = request(client, '/capabilities')
    require(bool(available['model']) == bool(MODEL_DIR), 'The advertised model does not match the mode.')
    require(bool(available['photo_detector']) == bool(os.environ.get('LAB_PHOTO_DETECTOR_DIR')), 'Unexpected photo detection mode.')
    match = request(client, '/search/name?q=ORBIT%20Triangle')['results'][0]
    require((match['code'], match['match']) == ('SYN-01', 'exact'), 'Name normalization or ordering failed.')
    require(request(client, '/search/name?q=orbitt%20triangle')['results'][0]['match'] == 'fuzzy',
            'Misspelling was not treated as a fuzzy result.')
    require(request(client, '/search/name?q=tri')['results'][0]['match'] == 'contains', 'Name substring was not found.')
    require(not request(client, '/search/name?q=zzzzqqqq')['results'], 'Irrelevant names filled the result list.')
    for query, kind in [('Đăng Quang', 'alias'), ('Dang Quang', 'alias-latin-fold'),
                        ('ดาวสมุทร', 'alias'), ('별빛 도형', 'alias')]:
        first = request(client, '/search/name?' + urlencode({'q': query}))['results'][0]
        require((first['code'], first['name'], first['match']) == ('SYN-01', 'Orbit Triangle', kind)
                and first['matched_alias'], f'Incorrect multilingual match for {query}.')
    matches = request(client, '/search/name?q=Orbit%20Ring')['results']
    require([(r['code'], r['match']) for r in matches[:2]] == [('SYN-02', 'exact'), ('SYN-01', 'alias')],
            'An alias displaced the original spelling of another trademark.')
    thai = 'ก่า'
    require(latin_fold(thai) == thai and word_key(thai) != word_key('กา'), 'Thai tone marks were lost.')
    query = normalize_name('Dang Quang')
    require(match_name(query, latin_fold(query), 'Đặng Quang') == ('latin-fold', 0.98, None),
            'The native Vietnamese name was missed without accents.')
    query = (np.array([0.0]), None, [{'text': 'Đăng Quang', 'confidence': 0.98}])
    indexed = (np.array([1.0]), None, [])
    require(compare_wordmarks(query, indexed, 'Orbit Triangle', ['Đăng Quang']) >
            compare_wordmarks(query, indexed, 'Orbit Triangle'), 'Exact alias was ignored by wordmark ranking.')
    print('PASS: original names, Vietnamese folding, Thai and Korean aliases, alias evidence and ordering.', flush=True)
    raw = (manifest.parent / 'triangle.png').read_bytes()
    data = b64encode(raw).decode()
    metadata_path = '/images/SYN-01/metadata'
    metadata = request(client, metadata_path)
    pair_path = '/search/components?'
    for query, other, relation, instances in [
        ('삼각형', 'cross', 'left', (1, 2)), ('cross', '삼각형', 'right', (2, 1)),
        ('triangle', 'cross', 'above', (1, 2)), ('cross', 'triangle', 'below', (2, 1)),
        ('triangle', 'bars', 'overlap', (1, 3)),
    ]:
        params = urlencode({'q': query, 'with_component': other, 'relation': relation})
        pairs = [row for row in request(client, pair_path + params)['results'] if row['code'] == 'SYN-01']
        assert [(row['instance'], row['related']['instance']) for row in pairs] == [instances]
        assert pairs[0]['roi'] == metadata['regions'][instances[0] - 1]
        assert pairs[0]['related']['roi'] == metadata['regions'][instances[1] - 1]
    assert not any(row['code'] == 'SYN-01' for row in
                   request(client, pair_path + 'q=triangle&with_component=cross&relation=overlap')['results'])
    request(client, pair_path + 'q=triangle&relation=left', 422)
    request(client, '/shapes', 403, method='POST', payload={'code': 'SYN-01'})
    request(client, '/shapes', 422, method='POST', token=csrf, payload={})
    request(client, '/shapes', 409, method='POST', token=csrf,
            payload={'code': 'SYN-01', 'expected_pixels': '0' * 64})
    by_code = request(client, '/shapes', method='POST', token=csrf,
                      payload={'code': 'SYN-01', 'expected_pixels': metadata['pixel_sha']})
    assert by_code == request(client, '/shapes', method='POST', token=csrf, payload={'image': data})
    ring = Image.new('RGB', (256, 224), '#25303d')
    bounds = (88, 74, 158, 144)
    ImageDraw.Draw(ring).ellipse(bounds, outline='#d9b375', width=4)
    proposal = request(client, '/shapes', method='POST', token=csrf,
                       payload={'image': b64encode(png_bytes(ring)).decode('ascii')})['objects']
    require(len(proposal) == 1 and proposal[0]['label'] == 'ring' and proposal[0]['mask_png'] and
            max(abs(found - actual) for found, actual in zip(proposal[0]['box'], bounds)) <= 4,
            'The thin standalone ring lost its label, position or mask.')
    labels = ['Crown'] * len(metadata['regions'])
    patch = '/images/SYN-01/regions'
    named = request(client, patch, method='PATCH', token=csrf, payload={
        'version': metadata['version'], 'regions': metadata['regions'], 'region_labels': labels})
    assert named['cached'] and named['version'] != metadata['version'] and named['pixel_sha'] == metadata['pixel_sha']
    hits = request(client, '/search/components?q=cRoWn')['results']
    assert [row['roi'] for row in hits] == metadata['regions']
    pairs = request(client, pair_path + 'q=crown&with_component=crown')['results']
    assert [(row['instance'], row['related']['instance']) for row in pairs] == [(1, 2), (1, 3), (2, 3)]
    print('PASS: paired components preserved both coordinates, direction, overlap and distinct instances.', flush=True)
    request(client, patch, 409, method='PATCH', token=csrf, payload={'version': metadata['version'], 'regions': []})
    request(client, patch, 422, method='PATCH', token=csrf, payload={
        'version': named['version'], 'regions': metadata['regions'], 'region_labels': []})
    request(client, patch, method='PATCH', token=csrf, payload={
        'version': named['version'], 'regions': metadata['regions'], 'region_labels': metadata['region_labels']})
    assert not request(client, '/search/components?q=crown')['results']
    request(client, '/images/SYN-01?version=' + hits[0]['version'], 409)
    # Simulate a record written before region names existed. GET must keep its old edit token without a DB write.
    with MongoClient(os.environ['LAB_MONGODB_URI'], timeoutMS=5000) as mongo:
        offline = Catalog(mongo[os.environ['LAB_DB_NAME']])
        offline.images.update_one({'_id': 'SYN-01'}, {'$unset': {'region_labels': ''}})
        legacy = request(client, metadata_path)
        assert legacy['region_labels'] == [''] * len(metadata['regions'])
        assert 'region_labels' not in offline.images.find_one({'_id': 'SYN-01'}, {'region_labels': 1})
        request(client, patch, method='PATCH', token=csrf, payload={'version': legacy['version'],
                'regions': metadata['regions'], 'region_labels': metadata['region_labels']})
        if MODEL_DIR:
            expanded = [*metadata['regions'], [4, 5, 24, 25]]
            previous = offline.images.find_one({'_id': 'SYN-01'})
            offline.index_image('SYN-01', raw, expanded, auto_regions=False, expected=metadata['version'])
            waiting = offline.images.find_one({'_id': 'SYN-01'})
            assert waiting['global_vector'] == previous['global_vector'] and waiting['region_vectors'][-1] is None
            ready = request(client, patch, method='PATCH', token=csrf, payload={
                'version': request(client, metadata_path)['version'], 'regions': expanded})
            assert not ready['cached']
            restored = request(client, patch, method='PATCH', token=csrf, payload={
                'version': ready['version'], 'regions': metadata['regions']})
            assert restored['version'] == metadata['version']
    if available['photo_detector']:
        request(client, '/objects', 409, method='POST', token=csrf,
                payload={'code': 'SYN-01', 'expected_pixels': '0' * 64})
        response = request(client, '/objects', method='POST', token=csrf,
                           payload={'code': 'SYN-01', 'expected_pixels': metadata['pixel_sha']})
        assert response['size'] == metadata['size']
    saved = request(client, '/images/SYN-01/regions', method='PATCH', token=csrf,
                    payload={'version': metadata['version'], 'regions': metadata['regions'] + [[1, 2, 11, 12]]})
    request(client, '/images/SYN-01/regions', 409, method='PATCH', token=csrf,
            payload={'version': metadata['version'], 'regions': []})
    request(client, '/images/SYN-01/regions', method='PATCH', token=csrf,
            payload={'version': saved['version'], 'regions': metadata['regions']})
    assert request(client, metadata_path)['version'] == metadata['version']

    def image(payload, status=200):
        return request(client, '/search/image', status, method='POST', payload=payload, token=csrf)

    if 'wordmark' in available['image_modes']:
        image({'mode': 'wordmark', 'code': 'SYN-01', 'expected_pixels': '0'*64}, 409)
        image({'mode': 'wordmark', 'code': 'SYN-01', 'roi': [1, 1, 3, 3]}, 422)
        wordmark = image({'mode': 'wordmark', 'code': 'SYN-01'})
        assert wordmark['results'][0]['code'] == 'SYN-01' and wordmark['cached_query']
        with MongoClient(os.environ['LAB_MONGODB_URI'], timeoutMS=5000) as client_db:
            records = client_db[os.environ['LAB_DB_NAME']]['lab_images']
            old = records.find_one({'_id': 'SYN-02'}, {'wordmark_vector': 1})
            records.update_one({'_id': 'SYN-02'}, {'$unset': {'wordmark_emblem_revision': ''}})
            assert image({'mode': 'wordmark', 'code': 'SYN-02'})['cached_query']
            records.update_one({'_id': 'SYN-01'}, {'$unset': {'wordmark_version': '', 'wordmark_vector': ''}})
            image({'mode': 'wordmark', 'code': 'SYN-01'}, 503)
            assert not records.find_one({'_id': 'SYN-01'}, {'wordmark_vector': 1}).get('wordmark_vector')
        assert run_jobs('backfill-wordmarks') == {'updated': 2, 'pending': 0}
        assert run_jobs('backfill-wordmarks')['updated'] == 0
        assert wordmark['results'] == image({'mode': 'wordmark', 'image': data})['results']
        with MongoClient(os.environ['LAB_MONGODB_URI'], timeoutMS=5000) as client_db:
            upgraded = client_db[os.environ['LAB_DB_NAME']]['lab_images'].find_one({'_id': 'SYN-02'})
            assert upgraded['wordmark_emblem_revision'] == EMBLEM_REVISION
            assert upgraded['wordmark_vector'] == old['wordmark_vector']
            verify_image_index(client_db[os.environ['LAB_DB_NAME']], available['model'])
        print('PASS: wordmark code/upload equivalence, stale version, read-only search and retryable index upgrade.', flush=True)
    else:
        image({'mode': 'wordmark', 'code': 'SYN-01'}, 503)

    require(image({'mode': 'hash', 'image': data})['results'][0]['match'] == 'exact-file', 'SHA-256 check failed.')
    image({'mode': 'hash', 'image': data, 'roi_context': 'car'}, 422)
    from io import BytesIO
    original, boxes = example(0)
    stream = BytesIO()
    original.save(stream, 'PNG', compress_level=0)
    similar = image({'mode': 'hash', 'image': b64encode(stream.getvalue()).decode()})['results'][0]
    require(similar['match'] == 'same-pixels' and similar['distance'] == 0, 'Canonical hash check failed.')
    image({'mode': 'hash', 'image': b64encode(b'invalid').decode()}, 422)
    too_wide = Image.new('RGB', (4097, 1), 'white')
    image({'mode': 'hash', 'image': b64encode(png_bytes(too_wide)).decode()}, 422)
    request(client, '/regions', 403, method='POST', payload={'image': data})
    proposed = request(client, '/regions', method='POST', payload={'image': data}, token=csrf)
    require(proposed['regions'], 'Expected contour proposals for the synthetic mark.')
    if not available['photo_detector']:
        request(client, '/regions', 503, method='POST', payload={'image': data, 'strategy': 'objects'}, token=csrf)
    dark = Image.new('RGB', (160, 160), '#1f2b35')
    blank_encoded = b64encode(png_bytes(dark)).decode()
    require(not request(client, '/regions', method='POST', payload={'image': blank_encoded}, token=csrf)['regions'],
            'A blank dark canvas produced a false region.')
    ImageDraw.Draw(dark).ellipse((32, 49, 106, 125), fill='#a3dfbe')
    shape_encoded = b64encode(png_bytes(dark)).decode()
    boxes_on_dark = request(client, '/regions', method='POST', payload={'image': shape_encoded}, token=csrf)['regions']
    require(len(boxes_on_dark) == 1 and 28 <= boxes_on_dark[0][0] <= 36 and 104 <= boxes_on_dark[0][2] <= 110,
            'The light object on the dark canvas was not localized.')
    request(client, '/images/SYN-01', method='PUT', payload={'image': data, 'regions': boxes}, token=csrf)
    with client.open(Request(ORIGIN + '/api/lab/images/SYN-01'), timeout=5) as response:
        tag = response.headers['ETag'].strip('"')
        require(response.headers['Cache-Control'] == 'private, no-store', 'A protected image is cacheable.')
    updated, updated_boxes = example(0, 1)
    request(client, '/images/SYN-01', method='PUT', payload={'image': b64encode(png_bytes(updated)).decode(),
            'regions': updated_boxes}, token=csrf)
    stale = image({'mode': 'hash', 'code': 'SYN-01', 'expected_pixels': tag}, 409)
    require('Load it again' in stale['detail'], 'A stale indexed image could be searched with old coordinates.')
    request(client, '/images/SYN-01', method='PUT', payload={'image': data, 'regions': boxes,
            'region_labels': metadata['region_labels']}, token=csrf)
    image({'mode': 'hash', 'code': 'SYN-01', 'expected_pixels': tag})
    if MODEL_DIR:
        whole = image({'mode': 'global', 'code': 'SYN-01'})
        require(whole['query_inferences'] == 0 and whole['results'][0]['code'] == 'SYN-01',
                'Global ID search did not reuse the indexed CPU vector.')
        part = image({'mode': 'region', 'code': 'SYN-01', 'roi': boxes[0]})
        assert next(row for row in part['results'] if row['code'] == 'SYN-01')['component'] == 'triangle'
        codes = {row['code'] for row in part['results']}
        require(part['query_inferences'] == 0 and len(codes) == len(part['results']) and 'SYN-01' in codes,
                'Part search did not deduplicate trademarks or reuse the region vector.')
        with MongoClient(os.environ['LAB_MONGODB_URI'], timeoutMS=5000) as mongo:
            offline = Catalog(mongo[os.environ['LAB_DB_NAME']])
            labels = metadata['region_labels']
            offline.index_image('SYN-01', raw, boxes, region_labels=['Revised triangle', *labels[1:]])
            revised = image({'mode': 'region', 'code': 'SYN-01', 'roi': boxes[0]})
            assert next(row for row in revised['results'] if row['code'] == 'SYN-01')['component'] == 'Revised triangle'
            offline.index_image('SYN-01', raw, boxes, region_labels=labels)
        assert image({'mode': 'region', 'code': 'SYN-01', 'roi': boxes[0]})['results'] == part['results']
        print('PASS: a warm region index observed changes from a separate MongoDB writer without restarting.', flush=True)
        custom_box = [boxes[0][0] + 1, *boxes[0][1:]]
        custom = image({'mode': 'region', 'code': 'SYN-01', 'roi': custom_box})
        assert 'search_roi' not in custom
        clipped = image({'mode': 'region', 'code': 'SYN-01', 'roi': [0, 50, 30, 110], 'roi_context': 'car'})
        assert clipped['search_roi'] in ([0, 50, 30, 110], [0, 35, 90, 125])
        assert 1 <= clipped['query_inferences'] <= 2
        manual = image({'mode': 'region', 'image': data, 'roi': clipped['search_roi']})
        assert clipped['results'] == manual['results']
        require(custom['query_inferences'] == 1, 'A new ROI should use an actual model call.')
        narrow = image({'mode': 'region', 'code': 'SYN-01', 'roi': [80, 2, 81, 223]})
        require(narrow['query_inferences'] == 1 and narrow['results'], 'A narrow ROI failed bounded preprocessing.')
        image({'mode': 'region', 'code': 'SYN-01', 'roi': [0, 0, 999, 999]}, 422)
        variant, _ = example(0, 1)
        fresh = image({'mode': 'global', 'image': b64encode(png_bytes(variant)).decode()})
        require(fresh['query_inferences'] == 1 and len(fresh['results']) == 6, 'New input did not use the CPU model.')
        print('PASS: DINOv2 CPU inferred for a new upload and reused indexed whole and region vectors for ID queries.', flush=True)
    else:
        image({'mode': 'global', 'code': 'SYN-01'}, 503)
        print('PASS: model-free search stayed available and vector search returned HTTP 503.', flush=True)
    print('PASS: authenticated name, SHA-256, canonical hash and region proposal endpoints behaved as expected.', flush=True)
    print('PASS: live image replacement rejected the stale preview version and accepted the restored version.', flush=True)


def verify_browser(executable, directory):
    from playwright.sync_api import expect as browser_expect, sync_playwright
    from websockets.exceptions import InvalidStatus
    from websockets.sync.client import connect

    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(executable_path=executable, headless=True,
                                             args=['--disable-background-networking', '--disable-component-update'])
        contexts = [browser.new_context(viewport={'width': 1240, 'height': 900}) for _ in range(2)]
        pages = [context.new_page() for context in contexts]
        for page in pages:
            page.goto(ORIGIN + '/')
            page.get_by_label('로컬 비밀번호').fill(os.environ['LAB_ADMIN_PASSWORD'])
            page.get_by_role('button', name='로그인').click()
            browser_expect(page.locator('#home-view')).to_be_visible()
            page.get_by_role('link', name='공동 검토', exact=True).click()
            browser_expect(page.locator('#room-status')).to_contain_text('명 접속', timeout=12000)

        first, second = pages
        browser_expect(first.locator('#room-status')).to_have_text('2명 접속 · general')
        browser_expect(second.locator('#room-status')).to_have_text('2명 접속 · general')
        first.locator('#review-surface').hover(position={'x': 150, 'y': 65})
        browser_expect(second.locator('[data-peer]')).to_be_visible()
        second.locator('#review-note').fill('This is a concurrent draft.')
        first.locator('#review-note').fill('Shape shortlist confirmed.')
        first.get_by_role('button', name='검토 저장').click()
        browser_expect(first.locator('#review-status')).to_have_text('버전 1')
        browser_expect(second.locator('#review-status')).to_contain_text('다른 참여자가 내용을 수정')
        second.get_by_role('button', name='검토 저장').click()
        browser_expect(second.locator('#review-status')).to_contain_text('Review changed')
        second.get_by_role('button', name='다시 불러오기').click()
        second.get_by_role('button', name='초안 버리고 불러오기').click()
        browser_expect(second.locator('#review-note')).to_have_value('Shape shortlist confirmed.')
        second.locator('#room-name').fill('different-room')
        second.get_by_role('button', name='방 참여').click()
        browser_expect(first.locator('#room-status')).to_have_text('1명 접속 · general')
        browser_expect(second.locator('#room-status')).to_have_text('1명 접속 · different-room')
        browser_expect(second.locator('#review-note')).to_have_value('')
        second.reload()
        browser_expect(second.locator('#room-status')).to_have_text('2명 접속 · general')
        browser_expect(second.locator('#review-note')).to_have_value('Shape shortlist confirmed.')

        first.get_by_role('link', name='상표 검색', exact=True).click()
        first.locator('#name-query').fill('orbit triangle')
        first.locator('#name-search').get_by_role('button', name='찾기').click()
        browser_expect(first.locator('#matches li').first).to_contain_text('SYN-01')
        if MODEL_DIR and os.environ.get('LAB_WORDMARK_MODEL_DIR'):
            first.locator('#tab-image').click()
            first.locator('#image-mode').select_option('wordmark')
            first.locator('#image-file').set_input_files(directory/'fixtures/triangle.png')
            first.locator('#image-submit').click()
            browser_expect(first.locator('#search-status')).to_contain_text('판독 문자', timeout=80000)
            browser_expect(first.locator('#matches li').first).to_contain_text('SYN-01')
            browser_expect(first.locator('#matches li').first).to_contain_text('문자·도형 유사도')
        cookie = '; '.join(f"{entry['name']}={entry['value']}" for entry in contexts[0].cookies())
        try:
            with connect(ORIGIN.replace('http:', 'ws:') + '/api/lab/ws/general',
                         origin='http://127.0.0.1:1', additional_headers={'Cookie': cookie}, open_timeout=5):
                raise AssertionError('A foreign WebSocket origin was allowed.')
        except InvalidStatus as error:
            require(error.response.status_code == 403, 'Expected 403 for the foreign WebSocket origin.')
        first.screenshot(path=directory / 'workspace-preview.png', full_page=True)
        browser.close()
    print('PASS: two independent browser sessions verified cursor, presence, revision conflict, room isolation, reconnect, and name search.', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('--browser')
    parser.add_argument('--abandon', type=Path)
    args = parser.parse_args()
    if args.abandon:
        abandon_after_first_write(args.abandon)
    manifest = verify_imports(args.directory)
    if os.environ.get('LAB_PROFILE_RESOURCES') == '1':
        from scripts.profile_local_ai import profile
        profile(args.directory, sign_in, request)
    verify_http(manifest)
    verify_browser(args.browser, args.directory)
    verify_workspace(args.browser, args.directory, manifest, ORIGIN, os.environ['LAB_ADMIN_PASSWORD'], bool(MODEL_DIR))
    if os.environ.get('LAB_WORDMARK_QA_DATA'):
        from urllib.parse import urlencode
        source = Path(os.environ['LAB_WORDMARK_QA_DATA'])
        client, token = sign_in()
        for code, name in [('CI-KITOPS', 'kitops'), ('CI-BFE', 'bfe')]:
            form = urlencode({'csrf': token, 'code': code, 'name': name}).encode()
            try:
                client.open(Request(ORIGIN + '/trademarks', data=form)).close()
            except HTTPError as error:
                if error.code != 303:
                    raise
            raw = (source / (name + '-horizontal.png')).read_bytes()
            request(client, '/images/' + code, method='PUT', token=token,
                    payload={'image': b64encode(raw).decode(), 'regions': [], 'auto_regions': False})
        result = request(client, '/search/image', method='POST', token=token, payload={'mode':'wordmark',
            'image':b64encode((source/'kitops-icon.png').read_bytes()).decode()})
        assert result['results'][0]['code'] == 'CI-KITOPS' and not result['cached_query']
        assert abs(result['results'][0]['score'] - .96) < .015
        print('PASS: PHP registration and FastAPI search recovered the correct real project from its icon.',flush=True)
    if MODEL_DIR:
        verify_image_watches(args.directory, args.browser)
    photo_manifest = os.environ.get('LAB_REAL_PHOTO_MANIFEST')
    if photo_manifest:
        from scripts.verify_photo_browser import verify_photo_browser

        photo_report = Path(os.environ['LAB_REAL_PHOTO_REPORT'])
        verify_photo_browser(Path(photo_manifest), photo_report, os.environ, args.directory, args.browser)


if __name__ == '__main__':
    main()

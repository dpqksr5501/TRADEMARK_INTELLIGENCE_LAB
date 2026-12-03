"""Enqueue approved local manifests, resume abandoned work, and record in-app alerts."""

import argparse
from datetime import datetime, timedelta, timezone
from hashlib import sha256
from itertools import islice
import json
import os
from pathlib import Path
import re
from secrets import token_hex
from urllib.parse import urlsplit

import numpy as np
from pymongo import MongoClient, ReturnDocument
from pymongo.errors import DuplicateKeyError

from .catalog import CODE, Catalog, component_names
from .names import name_aliases, normalize_name
from .vision import DIMENSION, DinoEncoder, MAX_IMAGE_BYTES, decode_image, validate_regions
from .wordmarks import EMBLEM_REVISION, compare_wordmark_visual

IMAGE_CHECKS = ('compared', 'matches', 'unavailable')
IMAGE_MODES = ('whole', 'whole-symbol')
WATCH_BATCH_SIZE = 64
SOURCE_OFFICE = re.compile(r'[A-Z]{2}\Z')


def utc_now():
    return datetime.now(timezone.utc)


def bounded_bytes(path, maximum):
    with path.open('rb') as stream:
        content = stream.read(maximum + 1)
    if len(content) > maximum:
        raise ValueError(f'{path.name} exceeds the allowed size.')
    return content


def source_details(value):
    if not isinstance(value, dict):
        raise ValueError('Source must contain office, application, publication and URL.')
    fields = {}
    for key, limit in (('office', 2), ('application', 120), ('publication', 120), ('url', 1000)):
        field = value.get(key)
        if not isinstance(field, str) or not 0 < len(field.strip()) <= limit or not field.isprintable():
            raise ValueError(f'Invalid source field: {key}.')
        fields[key] = field.strip()
    url = urlsplit(fields['url'])
    office = fields['office'].upper()
    if (not SOURCE_OFFICE.fullmatch(office) or url.scheme != 'https' or not url.hostname or
            url.username is not None or any(char.isspace() for char in fields['url'])):
        raise ValueError('Source needs a two-letter office and an HTTPS provenance URL.')
    fields['office'] = office
    digest = sha256(fields['application'].encode('utf-8')).hexdigest()[:28].upper()
    return f'{office}-{digest}', fields


def load_manifest(path: Path):
    payload = bounded_bytes(path, 64 * 1024)
    body = json.loads(payload)
    entries = body.get('trademarks') if isinstance(body, dict) else None
    if not isinstance(entries, list) or not 0 < len(entries) <= 12:
        raise ValueError('A manifest needs between 1 and 12 trademarks.')
    digest = sha256(payload)
    records = []
    for entry in entries:
        if not isinstance(entry, dict) or not all(isinstance(entry.get(field), str) for field in ('name', 'image')):
            raise ValueError('Each trademark needs a name and a relative image path.')
        source = None
        if 'source' in entry:
            if 'code' in entry:
                raise ValueError('A sourced trademark uses its office and application as its identity.')
            code, source = source_details(entry['source'])
        else:
            code = entry.get('code')
            if not isinstance(code, str):
                raise ValueError('A trademark without source details needs a code.')
        image_path = Path(entry['image'])
        resolved = (path.parent / image_path).resolve(strict=True)
        if image_path.is_absolute() or image_path.drive or not resolved.is_relative_to(path.parent):
            raise ValueError('Manifest images must be inside its own directory.')
        raw = bounded_bytes(resolved, MAX_IMAGE_BYTES)
        regions = entry.get('regions', [])
        if not isinstance(regions, list) or any(not isinstance(box, list) for box in regions):
            raise ValueError('Regions must be a list of pixel coordinate lists.')
        boxes = validate_regions(regions, decode_image(raw).size)
        names = entry.get('region_labels')
        if names is not None:
            if len(regions) != len(boxes):
                raise ValueError('Named components require distinct regions.')
            names = component_names(names, len(boxes))
        aliases = name_aliases(entry['aliases'], entry['name']) if 'aliases' in entry else None
        digest.update(sha256(raw).digest())
        records.append((code, entry['name'], raw, regions, names, aliases, source))
    return digest.hexdigest(), records


class Jobs:
    def __init__(self, db, catalog, lease_seconds=120):
        self.jobs = db['lab_jobs']
        self.watches = db['lab_watches']
        self.image_watches = db['lab_image_watches']
        self.alerts = db['lab_alerts']
        self.catalog = catalog
        self.lease = timedelta(seconds=lease_seconds)

    def enqueue(self, path):
        path = path.resolve(strict=True)
        digest, entries = load_manifest(path)
        version = self.catalog.encoder.version if self.catalog.encoder else 'hash-only'
        job_id = sha256(f'{digest}:{version}'.encode('ascii')).hexdigest()
        try:
            self.jobs.update_one({'_id': job_id}, {'$setOnInsert': {
                'status': 'queued', 'digest': digest, 'manifest': str(path), 'version': version,
                'next': 0, 'total': len(entries), 'attempts': 0, 'created': utc_now(),
            }}, upsert=True)
        except DuplicateKeyError:
            pass
        return job_id

    def watch(self, term):
        term = normalize_name(term)
        if not 0 < len(term) <= 100:
            raise ValueError('Enter a non-empty watch term of at most 100 characters.')
        self.watches.update_one({'_id': term}, {'$setOnInsert': {'created': utc_now()}}, upsert=True)

    def watch_image(self, code, min_score, mode='whole'):
        code = code.strip().upper()
        if not CODE.fullmatch(code) or not 0 < min_score <= 1 or mode not in IMAGE_MODES:
            raise ValueError('Provide a registered code and an image score between 0 and 1.')
        version = self._watch_version(mode)
        if version is None or code not in self._image_descriptors([code], mode):
            raise ValueError('Index the watch image with the requested search mode before adding a watch.')
        self.image_watches.update_one({'_id': code}, {'$set': {
            'model': version, 'min_score': min_score, 'mode': mode,
        }, '$setOnInsert': {'created': utc_now()}}, upsert=True)
        return {'code': code, 'model': version, 'min_score': min_score, 'mode': mode}

    def _watch_version(self, mode):
        encoder = self.catalog.encoder
        if encoder is None or mode not in IMAGE_MODES:
            return None
        return encoder.version if mode == 'whole' else f'{self.catalog.wordmark_version}:{EMBLEM_REVISION}'

    def _image_descriptors(self, codes, mode, pixel_sha=None):
        match = {'_id': {'$in': codes}}
        if pixel_sha is not None:
            match['pixel_sha'] = pixel_sha
        if mode == 'whole':
            match['embedding_model'] = self.catalog.encoder.version
            fields = {'pixel_sha': 1, 'global_vector': 1}
        else:
            match.update(wordmark_version=self.catalog.wordmark_version, wordmark_emblem_revision=EMBLEM_REVISION)
            fields = {'pixel_sha': 1, 'wordmark_vector': 1, 'wordmark_symbol': 1}
        with self.catalog.images.find(match, fields) as rows:
            return {row['_id']: descriptor for row in rows if (descriptor := self._descriptor(row, mode)) is not None}

    @staticmethod
    def _descriptor(row, mode):
        if not row.get('pixel_sha'):
            return None
        try:
            if mode == 'whole':
                whole, symbol = np.asarray(row.get('global_vector'), dtype=np.float32), None
            else:
                whole = np.frombuffer(row['wordmark_vector'], '<f4')
                symbol = np.frombuffer(row['wordmark_symbol'], '<f4') if row.get('wordmark_symbol') else None
        except (KeyError, TypeError, ValueError):
            return None
        if whole.shape != (DIMENSION,) or not np.isfinite(whole).all():
            return None
        if symbol is not None and (symbol.shape != (DIMENSION,) or not np.isfinite(symbol).all()):
            return None
        return row['pixel_sha'], whole, symbol

    def image_matches(self, code, name, pixel_sha, source=None):
        counts = dict.fromkeys(IMAGE_CHECKS, 0)
        queries = {}
        versions = {mode: self._watch_version(mode) for mode in IMAGE_MODES}
        with self.image_watches.find({'_id': {'$ne': code}}).sort('_id', 1) as watches:
            while batch := tuple(islice(watches, WATCH_BATCH_SIZE)):
                for mode, version in versions.items():
                    selected = {watch['_id']: watch for watch in batch
                                if version is not None and watch['model'] == version and
                                watch.get('mode', 'whole') == mode}
                    if not selected:
                        continue
                    if mode not in queries:
                        queries[mode] = self._image_descriptors([code], mode, pixel_sha).get(code)
                    if queries[mode] is None:
                        continue
                    _, whole, symbol = queries[mode]
                    references = self._image_descriptors(list(selected), mode)
                    counts['compared'] += len(references)
                    for reference_code, (reference_sha, reference_whole, reference_symbol) in references.items():
                        score = compare_wordmark_visual(whole, reference_whole, symbol, reference_symbol)
                        watch = selected[reference_code]
                        if score >= watch['min_score']:
                            counts['matches'] += 1
                            self._image_alert(code, name, pixel_sha, source, watch, reference_sha, score)
                counts['unavailable'] += len(batch)
        counts['unavailable'] -= counts['compared']
        return counts

    def _image_alert(self, code, name, pixel_sha, source, watch, reference_sha, score):
        reference_code, version = watch['_id'], watch['model']
        mode = watch.get('mode', 'whole')
        fingerprint = (reference_code, reference_sha, code, pixel_sha, mode, version)
        alert_id = sha256('\x00'.join(fingerprint).encode('utf-8')).hexdigest()
        try:
            self.alerts.update_one({'_id': alert_id}, {'$setOnInsert': {
                'kind': 'image', 'reference_code': reference_code, 'code': code, 'name': name.strip(),
                'score': score, 'model': version, 'mode': mode, 'min_score': watch['min_score'],
                'reference_pixel_sha': reference_sha, 'pixel_sha': pixel_sha, 'created': utc_now(),
                **({'source': source} if source is not None else {}),
            }}, upsert=True)
        except DuplicateKeyError:
            pass

    def claim(self):
        version = self.catalog.encoder.version if self.catalog.encoder else 'hash-only'
        now = utc_now()
        return self.jobs.find_one_and_update(
            {'version': version, '$or': [{'status': 'queued'}, {'status': 'working', 'lease_until': {'$lte': now}}]},
            {'$set': {'status': 'working', 'owner': token_hex(16), 'lease_until': now + self.lease},
             '$inc': {'attempts': 1}}, sort=[('created', 1), ('_id', 1)], return_document=ReturnDocument.AFTER,
        )

    def _report(self, job, fields):
        result = self.jobs.update_one({'_id': job['_id'], 'owner': job['owner'], 'status': 'working'},
                                      {'$set': fields})
        if result.matched_count != 1:
            raise RuntimeError('The job lease moved to a different worker.')

    def index_record(self, record, job):
        code, name, raw, regions, names, aliases, source = record
        code = self.catalog.register(code, name, source=source)
        indexed = self.catalog.index_image(code, raw, regions, replace=False, region_labels=names)
        if aliases is not None:
            revision = f"{job['created']:%Y%m%d%H%M%S%f}:{job['_id']}"
            # A resumed older manifest must not replace a newer alias list.
            self.catalog.trademarks.update_one(
                {'_id': code, '$or': [{'aliases_revision': {'$exists': False}},
                                     {'aliases_revision': {'$lt': revision}}]},
                {'$set': {'aliases': aliases, 'aliases_revision': revision}},
            )
        saved = self.catalog.trademarks.find_one({'_id': code}, {'aliases': 1})
        watch_names = [normalize_name(value) for value in (name, *saved.get('aliases', ()))]
        for rule in self.watches.find({}, {'_id': 1}).limit(100):
            term = rule['_id']
            if any(term in value for value in watch_names):
                alert_id = sha256(f'{term}\x00{code}'.encode('utf-8')).hexdigest()
                try:
                    self.alerts.update_one({'_id': alert_id}, {'$setOnInsert': {
                        'code': code, 'name': name.strip(), 'term': term, 'created': utc_now(),
                    }}, upsert=True)
                except DuplicateKeyError:
                    pass
        return self.image_matches(code, name, indexed['pixel_sha'], source)

    def run_one(self):
        job = self.claim()
        if job is None:
            return None
        try:
            digest, records = load_manifest(Path(job['manifest']))
            if digest != job['digest']:
                raise ValueError('Manifest contents changed after this job was queued.')
            checks = job.get('image_checks', dict.fromkeys(IMAGE_CHECKS, 0))
            for offset, record in enumerate(records[job['next']:], start=job['next']):
                self._report(job, {'lease_until': utc_now() + self.lease})
                result = self.index_record(record, job)
                checks = {key: checks[key] + result[key] for key in IMAGE_CHECKS}
                self._report(job, {'next': offset + 1, 'image_checks': checks, 'lease_until': utc_now() + self.lease})
        except (OSError, ValueError) as error:
            self._report(job, {'status': 'failed', 'error': str(error), 'finished': utc_now()})
            return {'id': job['_id'], 'status': 'failed', 'error': str(error)}
        self._report(job, {'status': 'completed', 'finished': utc_now()})
        return {'id': job['_id'], 'status': 'completed', 'indexed': len(records)}

    def status(self):
        return list(self.jobs.find({}, {'digest': 0, 'manifest': 0, 'owner': 0}).sort('created', -1).limit(50))

    def notifications(self):
        return list(self.alerts.find().sort('created', -1).limit(50))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--uri', default=os.environ.get('LAB_MONGODB_URI', 'mongodb://127.0.0.1:18083'))
    parser.add_argument('--db', default=os.environ.get('LAB_DB_NAME', 'trademark_lab'))
    parser.add_argument('--model-dir', type=Path)
    parser.add_argument('--wordmark-model-dir', type=Path, default=os.environ.get('LAB_WORDMARK_MODEL_DIR') or None)
    actions = parser.add_subparsers(dest='action', required=True)
    actions.add_parser('enqueue').add_argument('manifest', type=Path)
    actions.add_parser('watch').add_argument('term')
    image_watch = actions.add_parser('watch-image')
    image_watch.add_argument('code')
    image_watch.add_argument('--mode', choices=IMAGE_MODES, default='whole')
    image_watch.add_argument('--min-score', required=True, type=float)
    actions.add_parser('status')
    actions.add_parser('alerts')
    actions.add_parser('worker')
    actions.add_parser('backfill-wordmarks')
    args = parser.parse_args()
    encoder = DinoEncoder(args.model_dir) if args.model_dir else None
    reader = None
    if args.wordmark_model_dir and encoder and args.action in ('worker', 'backfill-wordmarks'):
        from .wordmarks import WordmarkReader, check_weights
        check_weights(args.wordmark_model_dir)
        reader = WordmarkReader(args.wordmark_model_dir)
    with MongoClient(args.uri, serverSelectionTimeoutMS=1500, timeoutMS=5000) as client:
        db = client[args.db]
        jobs = Jobs(db, Catalog(db, encoder, reader))
        if args.action == 'backfill-wordmarks':
            result = jobs.catalog.backfill_wordmarks()
        elif args.action == 'enqueue':
            result = {'job': jobs.enqueue(args.manifest)}
        elif args.action == 'watch':
            jobs.watch(args.term)
            result = {'watch': normalize_name(args.term)}
        elif args.action == 'watch-image':
            result = jobs.watch_image(args.code, args.min_score, args.mode)
        elif args.action == 'worker':
            result = []
            while (job := jobs.run_one()) is not None:
                result.append(job)
        elif args.action == 'status':
            result = jobs.status()
        else:
            result = jobs.notifications()
        print(json.dumps(result, ensure_ascii=False, default=str))


if __name__ == '__main__':
    main()

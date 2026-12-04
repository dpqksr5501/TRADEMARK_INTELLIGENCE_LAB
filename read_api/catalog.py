"""MongoDB-backed text, hash, and exact image search for the lab."""

from hashlib import sha256
from heapq import nsmallest
import json
import re
import unicodedata

import numpy as np
from pymongo.errors import DuplicateKeyError

from .image_index import ImageSearchIndex, WORDMARK_FIELDS, WordmarkIndexPending, load_wordmark, top_indices
from .labels import CANONICAL_NAMES
from .names import NAME_MATCH_ORDER, latin_fold, match_name, normalize_name
from .wordmarks import EMBLEM_REVISION, describe_wordmark, score_wordmark

from .vision import (
    CAR_CONTEXT_GAIN, CAR_RETRY_SCORE, DIMENSION, car_search_box, decode_image, perceptual_hash, pixel_hash, png_bytes, propose_regions,
    thumbnail_bytes, validate_regions,
)


BACKFILL_BATCH_SIZE = 2_000
CODE = re.compile(r'[A-Z0-9][A-Z0-9-]{0,31}\Z')


class MissingRecord(ValueError):
    pass


class ModelUnavailable(ValueError):
    pass


class ImageChanged(ValueError):
    pass


def edit_version(row):
    data = [row['raw_sha'], row['regions'], row.get('embedding_model')]
    if any(row.get('region_labels', [])):
        data.append(row['region_labels'])
    if row.get('needs_region_vectors'):
        data.append('pending region vectors')
    return sha256(json.dumps(data, separators=(',', ':')).encode()).hexdigest()


def component_names(names, count):
    if not isinstance(names, list) or len(names) != count or any(not isinstance(item, str) for item in names):
        raise ValueError('Provide one component name per distinct region.')
    normalized = [unicodedata.normalize('NFKC', item).strip() for item in names]
    if any(len(name) > 64 or any(unicodedata.category(c).startswith('C') for c in name) for name in normalized):
        raise ValueError('Component names must contain up to 64 printable characters.')
    return normalized


def component_key(name):
    value = normalize_name(name)
    return CANONICAL_NAMES.get(value, value)


def component_position(first, second, relation):
    if relation == 'any':
        return True
    if relation == 'overlap':
        return all(max(first[axis], second[axis]) < min(first[axis + 2], second[axis + 2]) for axis in (0, 1))
    axis = 0 if relation in ('left', 'right') else 1
    difference = (first[axis] + first[axis + 2]) - (second[axis] + second[axis + 2])
    return difference < 0 if relation in ('left', 'above') else difference > 0


class Catalog:
    def __init__(self, db, encoder=None, reader=None, *, cache_mib=256, refresh_seconds=60):
        self.trademarks = db['trademarks']
        self.images = db['lab_images']
        self.encoder = encoder
        self.reader = reader
        self.image_search = ImageSearchIndex(self.images, db['lab_search_revisions'],
                                             cache_mib * 1024 * 1024, refresh_seconds)

    @property
    def wordmark_version(self):
        return self.encoder.version + ':whole220-emblem-ppocrv5-ko-v2'

    def _wordmark_current(self, row):
        return (row.get('wordmark_version') == self.wordmark_version
                and row.get('wordmark_emblem_revision') == EMBLEM_REVISION)

    def backfill_wordmarks(self):
        if self.encoder is None or self.reader is None:
            raise ModelUnavailable('Wordmark indexing requires both DINOv2-S and the local OCR models.')
        query = {'$or': [{'wordmark_version': {'$ne': self.wordmark_version}},
                         {'wordmark_emblem_revision': {'$ne': EMBLEM_REVISION}}]}
        updated = 0
        try:
            with self.images.find(query, {'raw_sha': 1}).sort('_id', 1).limit(BACKFILL_BATCH_SIZE) as references:
                for reference in references:
                    guard = {**query, '_id': reference['_id'], 'raw_sha': reference['raw_sha']}
                    original = self.images.find_one(guard, {'raw': 1})
                    if original:
                        fields = self._wordmark_fields(decode_image(original['raw']))
                        changed = self.images.update_one(guard, {'$set': fields}).modified_count
                        if changed and not updated:
                            self.image_search.changed()
                        updated += changed
        finally:
            if updated:
                self.image_search.changed()
        return {'updated': updated, 'pending': self.images.count_documents(query)}

    def _wordmark_fields(self, image):
        vector, symbol, words = describe_wordmark(image, self.encoder, self.reader)
        return {'wordmark_version': self.wordmark_version,
                'wordmark_vector': np.asarray(vector, dtype='<f4').tobytes(),
                'wordmark_symbol': np.asarray(symbol, dtype='<f4').tobytes() if symbol is not None else None,
                'wordmark_text': words, 'wordmark_emblem_revision': EMBLEM_REVISION}

    def register(self, code, name, *, source=None):
        code, name = code.strip().upper(), name.strip()
        if not CODE.fullmatch(code) or not 0 < len(name) <= 100 or any(
                unicodedata.category(char).startswith('C') for char in name):
            raise ValueError('Invalid trademark code or name.')
        fields = {'name': name, **({'source': source} if source is not None else {})}
        try:
            self.trademarks.update_one({'_id': code}, {'$setOnInsert': fields}, upsert=True)
        except DuplicateKeyError:
            pass
        existing = self.trademarks.find_one({'_id': code})
        current_source = existing.get('source')
        if any((current_source or {}).get(field) != (source or {}).get(field)
               for field in ('office', 'application')):
            raise ValueError(f'Trademark {code} already belongs to a different source.')
        if existing['name'] != name:
            raise ValueError(f'Trademark {code} already has a different name.')
        return code

    def index_image(self, code, raw, regions, *, replace=True, expected=None, auto_regions=True, region_labels=None):
        if not self.trademarks.find_one({'_id': code}, {'_id': 1}):
            raise MissingRecord('Register the trademark before indexing its image.')
        image = decode_image(raw)
        boxes = validate_regions(regions, image.size)
        raw_sha = sha256(raw).hexdigest()
        version = self.encoder.version if self.encoder else None
        existing = self.images.find_one({'_id': code}, {'raw_sha': 1, 'pixel_sha': 1, 'regions': 1, 'region_labels': 1,
                                                       'embedding_model': 1, 'needs_region_vectors': 1,
                                                       'wordmark_version': 1, 'wordmark_emblem_revision': 1})
        if expected is not None and expected != (edit_version(existing) if existing else 'new'):
            raise ImageChanged('The indexed data changed. Load its current version before saving.')
        if not boxes and auto_regions:
            # A resumed import keeps earlier inferred boxes for the same file across upgrades.
            if not replace and existing and existing['raw_sha'] == raw_sha:
                boxes = validate_regions(existing['regions'], image.size)
            else:
                boxes = propose_regions(image)
        same_file = existing and existing['raw_sha'] == raw_sha
        coordinates = [list(box) for box in boxes]
        same_boxes = same_file and existing['regions'] == coordinates
        if not replace and existing and not same_boxes:
            raise ValueError(f'{code} already has a different image or regions.')
        previous_labels = (existing or {}).get('region_labels', [])
        if region_labels is None or (same_file and not replace and 'region_labels' in existing):
            previous = {tuple(b): name for b, name in zip(existing['regions'], previous_labels)} if same_file else {}
            labels = [previous.get(box, '') for box in boxes]
        else:
            if len(regions) != len(boxes):
                raise ValueError('Provide one component name per distinct region.')
            labels = component_names(region_labels, len(boxes))
        guard = {'_id': code}
        if existing:
            guard.update({field: existing.get(field) for field in
                          ('raw_sha', 'regions', 'embedding_model', 'region_labels', 'needs_region_vectors',
                           'wordmark_version', 'wordmark_emblem_revision')})
        if same_boxes and (not self.encoder or
                           (existing.get('embedding_model') == version and not existing.get('needs_region_vectors'))):
            updates = {}
            upgraded = self.reader and self.encoder and not self._wordmark_current(existing)
            if upgraded:
                updates.update(self._wordmark_fields(image))
            if labels != (previous_labels or [''] * len(boxes)):
                updates['region_labels'] = labels
            if updates:
                if not self.images.update_one(guard, {'$set': updates}).matched_count:
                    raise ImageChanged('The indexed data changed while saving. Load it again.')
                self.image_search.changed()
                existing.update(updates)
            return {'code': code, 'indexed_regions': len(boxes), 'cached': not upgraded, 'version': edit_version(existing),
                    'pixel_sha': existing['pixel_sha']}

        # Explicit replacement of an image removes vectors from the old representation atomically.
        document = {'_id': code, 'image': png_bytes(image), 'raw': raw, 'raw_sha': raw_sha,
                    'pixel_sha': pixel_hash(image), 'phash': perceptual_hash(image),
                    'regions': coordinates, 'region_labels': labels, 'size': list(image.size),
                    'thumbnail': thumbnail_bytes(image)}
        if self.encoder:
            # Keep the number of full-resolution crops and intermediate tensors bounded.
            whole, *crops = self.encoder.embed([image, *(image.crop(box) for box in boxes[:2])])
            for index in range(2, len(boxes), 3):
                crops.extend(self.encoder.embed([image.crop(box) for box in boxes[index:index + 3]]))
            document.update(embedding_model=version, global_vector=whole.tolist(),
                            region_vectors=[vector.tolist() for vector in crops])
        elif same_file and existing.get('embedding_model'):
            cached = self.images.find_one(guard, {'global_vector': 1, 'region_vectors': 1})
            if not cached:
                raise ImageChanged('The indexed data changed while saving. Load it again.')
            old_crops = {tuple(b): vector for b, vector in zip(existing['regions'], cached['region_vectors'], strict=True)}
            document.update(embedding_model=existing['embedding_model'], global_vector=cached['global_vector'],
                            region_vectors=[old_crops.get(box) for box in boxes])
            if any(vector is None for vector in document['region_vectors']):
                document['needs_region_vectors'] = True
        if self.encoder and self.reader and (not same_file or not self._wordmark_current(existing)):
            document.update(self._wordmark_fields(image))
        elif same_file:
            saved = self.images.find_one(guard, {**WORDMARK_FIELDS, '_id': 0})
            if saved is None:
                raise ImageChanged('The indexed data changed while saving. Load it again.')
            document.update(saved)
        try:
            if not existing:
                self.images.insert_one(document)
            elif not self.images.replace_one(guard, document).matched_count:
                raise ImageChanged('The indexed data changed while saving. Load it again.')
        except DuplicateKeyError as error:
            if expected is not None:
                raise ImageChanged('An image now exists for this code. Load it before saving.') from error
            if not replace:
                winner = self.images.find_one({'_id': code, 'raw_sha': raw_sha, 'regions': coordinates},
                                              {'raw_sha': 1, 'regions': 1, 'region_labels': 1, 'embedding_model': 1,
                                               'needs_region_vectors': 1, 'wordmark_version': 1,
                                               'wordmark_emblem_revision': 1})
                if winner and (not self.encoder or (winner.get('embedding_model') == version
                                                    and not winner.get('needs_region_vectors'))):
                    if self.reader and self.encoder and not self._wordmark_current(winner):
                        raise ImageChanged('Another worker indexed this image. Retry its wordmark indexing.')
                    return {'code': code, 'indexed_regions': len(boxes), 'cached': True, 'version': edit_version(winner)}
            raise ValueError(f'{code} already has a different image or regions.') from error
        self.image_search.changed()
        return {'code': code, 'indexed_regions': len(boxes), 'cached': False, 'version': edit_version(document),
                'pixel_sha': document['pixel_sha']}

    def _names(self, codes):
        return {doc['_id']: doc['name'] for doc in self.trademarks.find({'_id': {'$in': codes}})}

    def search_names(self, query, k):
        query = normalize_name(query)
        if not query:
            raise ValueError('Enter a trademark name.')
        folded = latin_fold(query) if sum(char.isalnum() for char in query) >= 3 else ''
        def matches(records):
            for record in records:
                match = match_name(query, folded, record['name'], record.get('aliases', ()))
                if match:
                    kind, score, alias = match
                    result = {'code': record['_id'], 'name': record['name'], 'score': score, 'match': kind}
                    if alias is not None:
                        result['matched_alias'] = alias
                    yield result

        with self.trademarks.find({}, {'name': 1, 'aliases': 1}) as rows:
            return nsmallest(k, matches(rows), key=lambda item: (NAME_MATCH_ORDER[item['match']], -item['score'], item['code']))

    def search_components(self, query, k, with_component=None, relation='any'):
        query = component_key(query)
        if not query:
            raise ValueError('Enter a component name.')
        partner = component_key(with_component) if with_component is not None else ''
        if not partner and (with_component is not None or relation != 'any'):
            raise ValueError('Enter the second component name.')
        matches = []
        fields = {'region_labels': 1, 'regions': 1, 'raw_sha': 1, 'embedding_model': 1, 'needs_region_vectors': 1}
        with self.images.find({'region_labels': {'$exists': True}}, fields).sort('_id', 1) as cursor:
            for row in cursor:
                regions = [(component_key(label), {'label': label, 'instance': i, 'roi': box})
                           for i, (label, box) in enumerate(zip(row['region_labels'], row['regions'], strict=True), 1)]
                anchors = [region for key, region in regions if key == query]
                if not anchors:
                    continue
                prefix = {'code': row['_id'], 'version': edit_version(row)}
                related = [region for key, region in regions if key == partner] if partner else []
                for anchor in anchors:
                    if not partner:
                        matches.append({**prefix, **anchor})
                    else:
                        for other in related:
                            if anchor['instance'] == other['instance']:
                                continue
                            if query == partner and relation in ('any', 'overlap') and anchor['instance'] > other['instance']:
                                continue
                            if component_position(anchor['roi'], other['roi'], relation):
                                matches.append({**prefix, **anchor, 'related': other})
                            if len(matches) >= k:
                                break
                    if len(matches) >= k:
                        return self._attach_names(matches)
        return self._attach_names(matches)

    def search_image(self, mode, k, code=None, raw=None, roi=None, expected_pixels=None, roi_context=None, nice_classes=None):
        if roi_context is not None and (mode != 'region' or roi_context not in ('car', 'context')):
            raise ValueError('Context expansion requires a region search.')
        selected = None
        metadata = {'raw_sha': 1, 'pixel_sha': 1, 'phash': 1} if mode == 'hash' else {
            'raw_sha': 1, 'pixel_sha': 1, 'embedding_model': 1, 'size': 1,
            **({'regions': 1, 'region_vectors': 1} if mode == 'region' else {'global_vector': 1})}
        if mode == 'wordmark':
            metadata = {'pixel_sha': 1, **WORDMARK_FIELDS}
        if code:
            selected = self.images.find_one({'_id': code}, metadata)
            if not selected:
                raise MissingRecord('No indexed image exists for that trademark.')
            if expected_pixels and selected['pixel_sha'] != expected_pixels:
                raise ImageChanged('The indexed image changed. Load it again before searching.')
        image = decode_image(raw) if raw is not None else None
        if mode == 'hash':
            return self._hash_results(selected, image, raw, k)
        if mode == 'wordmark':
            if roi is not None:
                raise ValueError('문자·도형 검색은 전체 도안을 사용합니다.')
            return self._search_wordmarks(selected, image, k)
        if not self.encoder:
            raise ModelUnavailable('Load the CPU model to use vector search.')
        if selected is not None and selected.get('embedding_model') != self.encoder.version:
            raise ModelUnavailable('Re-index this image with the active CPU model.')

        if image is not None:
            selected = self.images.find_one({'pixel_sha': pixel_hash(image),
                                             'embedding_model': self.encoder.version}, metadata)
        if mode == 'region':
            if roi is None:
                raise ValueError('Provide an ROI for part search.')
            size = image.size if image is not None else selected['size']
            box, = validate_regions([roi], size)
            regions = selected['regions'] if selected else []
            boxes = [box]
            context = car_search_box(box, size) if roi_context else box
            if tuple(box) != tuple(context):
                boxes.append(context)
            calls = 0
            results, chosen_box = [], box
            for candidate in boxes:
                cached = (selected['region_vectors'][regions.index(list(candidate))]
                          if list(candidate) in regions else None)
                if cached is None:
                    if image is None:
                        original = self.images.find_one({'_id': code, 'raw_sha': selected['raw_sha']}, {'raw': 1})
                        if original is None:
                            raise ImageChanged('The indexed image changed during the query. Load it again before searching.')
                        image = decode_image(original['raw'])
                    cached = self.encoder.embed([image.crop(candidate)])[0]
                    calls += 1
                ranking = self._vector_results(cached, mode, k, nice_classes=nice_classes)
                if not ranking:
                    break
                if not results or ranking[0]['score'] >= results[0]['score'] + CAR_CONTEXT_GAIN:
                    results, chosen_box = ranking, candidate
                if results[0]['score'] >= CAR_RETRY_SCORE:
                    break
            return {'mode': mode, 'model': self.encoder.version, 'query_inferences': calls, 'results': results,
                    **({'search_roi': list(chosen_box)} if roi_context else {})}
        elif selected:
            query, calls = selected['global_vector'], 0
        else:
            query, calls = self.encoder.embed([image])[0], 1
        return {'mode': mode, 'model': self.encoder.version, 'query_inferences': calls,
                'results': self._vector_results(query, mode, k, nice_classes=nice_classes)}

    def _search_wordmarks(self, selected, image, k):
        if self.reader is None or self.encoder is None:
            raise ModelUnavailable('문자·도형 검색 모델을 사용할 수 없습니다.')
        version = self.wordmark_version
        if selected and selected.get('wordmark_version') != version:
            raise ModelUnavailable('문자·도형 색인 준비 중입니다. 기존 이미지 색인 상태를 확인하세요.')
        cached = selected or self.images.find_one({'pixel_sha': pixel_hash(image), 'wordmark_version': version},
                                                 WORDMARK_FIELDS)
        whole, symbol, words = load_wordmark(cached) if cached else describe_wordmark(image, self.encoder, self.reader)
        try:
            blocks = self.image_search.blocks('wordmark', version)
            hits = nsmallest(k, (hit for block in blocks for hit in self._wordmark_hits(block, whole, symbol, words, k)),
                             key=lambda hit: (-hit['score'], hit['code']))
        except WordmarkIndexPending as error:
            raise ModelUnavailable(str(error)) from error
        if selected and not self.images.find_one({'_id': selected['_id'], 'pixel_sha': selected['pixel_sha']}, {'_id': 1}):
            raise ImageChanged('검색하는 동안 도안이 변경되었습니다. 다시 불러오세요.')
        return {'mode': 'wordmark', 'model': version, 'words': words, 'cached_query': cached is not None,
                'results': self._attach_names(hits)}

    def _wordmark_hits(self, block, whole, symbol, words, k):
        visual = np.clip(block.vectors @ whole, -1, 1).astype(np.float64)
        if symbol is not None and block.symbols is not None:
            emblem = np.clip(block.symbols @ symbol, -1, 1).astype(np.float64) - .03
            visual[block.symbol_rows] = np.maximum(visual[block.symbol_rows], emblem)
        best_visual = top_indices(visual, k)
        confidence = max((word['confidence'] for word in words), default=0.)
        bound = confidence * block.max_ocr_confidence
        if bound >= .65:
            # Lexical evidence can only increase the clipped visual score.
            # Fetch names only where the best possible boost can reach the current cutoff.
            upper = visual + .70 * bound * (1 - visual)
            contenders = np.flatnonzero(upper >= visual[best_visual[-1]] - 1e-12)
            metadata = {r['_id']: r for r in self.trademarks.find(
                {'_id': {'$in': [block.codes[i] for i in contenders]}}, {'name': 1, 'aliases': 1})}
            for i in contenders:
                code = block.codes[i]
                record = metadata.get(code, {})
                visual[i] = score_wordmark(float(visual[i]), words, block.texts[i], record.get('name', code),
                                           record.get('aliases', ()))
            best_visual = top_indices(visual, k)
        return [{'code': block.codes[i], 'score': float(visual[i])} for i in best_visual]

    def _hash_results(self, selected, image, raw, k):
        if image is not None:
            exact, canonical, phash = sha256(raw).hexdigest(), pixel_hash(image), perceptual_hash(image)
        else:
            exact, canonical, phash = (selected[field] for field in ('raw_sha', 'pixel_sha', 'phash'))
        columns = {'raw_sha': 1, 'pixel_sha': 1, 'phash': 1}
        query_hash = int(phash, 16)

        def ranking(rows):
            for row in rows:
                distance = (int(row['phash'], 16) ^ query_hash).bit_count()
                order = 0 if row['raw_sha'] == exact else 1 if row['pixel_sha'] == canonical else 2
                yield order, distance, row['_id']

        matches = ('exact-file', 'same-pixels', 'perceptual-hash')
        with self.images.find({}, columns) as rows:
            output = [{'code': code, 'distance': distance, 'match': matches[order]}
                      for order, distance, code in nsmallest(k, ranking(rows))]
        return {'mode': 'hash', 'query_inferences': 0, 'results': self._attach_names(output)}

    def _vector_results(self, query, mode, k, nice_classes=None):
        query = np.asarray(query, dtype=np.float32)
        expected_dim = getattr(self.encoder, 'embed_dim', DIMENSION)
        if query.ndim != 1 or query.shape[0] != expected_dim or not np.isfinite(query).all():
            raise ValueError('Invalid image query vector.')
        fetch_k = k * 5 if nice_classes else k
        ann_hits = self.image_search.search_global(query, self.encoder.version, fetch_k) if mode == 'global' else None
        if ann_hits is not None:
            ordered = ann_hits
        else:
            blocks = self.image_search.blocks(mode, self.encoder.version)
            ordered = nsmallest(fetch_k, (hit for block in blocks for hit in block.vector_hits(query, fetch_k)),
                                key=lambda hit: (-hit[0], hit[1]))
        calibrator = getattr(self.encoder, 'calibrator', None)
        rows = []
        for score, code, box, label in ordered:
            clipped = max(-1., min(1., score))
            item = {'code': code, 'score': clipped, 'roi': list(box) if box else None,
                    **({'component': label} if label else {})}
            if calibrator is not None:
                item['match_probability'] = round(float(calibrator.predict_proba(clipped)), 4)
            rows.append(item)
        attached = self._attach_names(rows)
        if nice_classes:
            wanted = set(nice_classes)
            nice_map = {
                doc['_id']: set(doc.get('nice_classes', []))
                for doc in self.trademarks.find({'_id': {'$in': [r['code'] for r in attached]}}, {'nice_classes': 1})
            }
            attached = [r for r in attached if not nice_map.get(r['code']) or (nice_map[r['code']] & wanted)]
        return attached[:k]

    def _attach_names(self, records):
        names = self._names([row['code'] for row in records])
        for row in records:
            row['name'] = names.get(row['code'], row['code'])
        return records

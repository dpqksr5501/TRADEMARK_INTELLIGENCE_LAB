"""Authenticated optional endpoints for search, ingestion status and review rooms."""

from base64 import b64decode, b64encode
from io import BytesIO
from threading import BoundedSemaphore
from binascii import Error as Base64Error
from secrets import compare_digest
import re
from typing import Annotated, Literal

from fastapi import APIRouter, Depends, HTTPException, Query, Request, Response, WebSocket
from fastapi.encoders import jsonable_encoder
from pydantic import BaseModel, Field, StrictInt
from starlette.concurrency import run_in_threadpool
from starlette.responses import JSONResponse

from .catalog import CODE, ImageChanged, MissingRecord, ModelUnavailable, edit_version
from .photo_detection import DETECTOR_SCORE, REVIEW_SCORE, SCENE_LIMIT
from .reviews import ROOM, read_review, write_review
from .mono_shapes import fit_shapes
from .labels import KOREAN_NAMES
from .vision import MAX_IMAGE_BYTES, MAX_REGIONS, decode_image, propose_regions, thumbnail_bytes


ACTOR = re.compile(r'[0-9a-f]{24}\Z')
ImageData = Annotated[str, Field(min_length=1, max_length=MAX_IMAGE_BYTES * 4 // 3)]
Box = tuple[StrictInt, StrictInt, StrictInt, StrictInt]


def identify(headers, expected):
    token = headers.get('x-lab-gateway-token', '').encode('utf-8')
    actor = headers.get('x-lab-actor', '')
    return actor if compare_digest(token, expected) and ACTOR.fullmatch(actor) else None


def authorize(request: Request):
    actor = identify(request.headers, request.app.state.gateway_token)
    if actor is None:
        raise HTTPException(401, 'Sign in first.')
    if request.method not in ('GET', 'HEAD', 'OPTIONS'):
        proof = request.headers.get('x-lab-csrf', '').encode('utf-8')
        expected = request.headers.get('x-lab-session-csrf', '').encode('utf-8')
        if not expected or not compare_digest(proof, expected):
            raise HTTPException(403, 'Invalid form token.')
    return actor


router = APIRouter(prefix='/api/lab')
Actor = Annotated[str, Depends(authorize)]
Limit = Annotated[int, Query(ge=1, le=30)]


class ImageInput(BaseModel):
    image: ImageData
    regions: list[Box] = Field(default_factory=list, max_length=MAX_REGIONS)


class IndexInput(ImageInput):
    region_labels: list[Annotated[str, Field(max_length=64)]] | None = Field(default=None, max_length=MAX_REGIONS)
    version: str | None = Field(default=None, pattern=r'^(new|[0-9a-f]{64})$')
    auto_regions: bool = True


class RegionEdit(BaseModel):
    region_labels: list[Annotated[str, Field(max_length=64)]] | None = Field(default=None, max_length=MAX_REGIONS)
    version: str = Field(pattern=r'^[0-9a-f]{64}$')
    regions: list[Box] = Field(max_length=MAX_REGIONS)


class RegionInput(ImageInput):
    strategy: Literal['contrast', 'objects'] = 'contrast'


class SceneInput(BaseModel):
    image: ImageData | None = None
    code: str | None = Field(default=None, max_length=32)
    expected_pixels: str | None = Field(default=None, pattern=r'^[0-9a-f]{64}$')
    review_candidates: bool = False
    high_detail: bool = False


shape_slot = BoundedSemaphore(1)


class ImageQuery(BaseModel):
    mode: Literal['hash', 'global', 'region', 'wordmark']
    image: ImageData | None = None
    code: str | None = Field(default=None, max_length=32)
    expected_pixels: str | None = Field(default=None, pattern=r'^[0-9a-f]{64}$')
    roi: Box | None = None
    roi_context: Literal['car', 'context'] | None = None
    nice_classes: list[StrictInt] | None = Field(default=None, max_length=15)
    limit: int = Field(default=10, ge=1, le=30)


class ReviewUpdate(BaseModel):
    revision: int = Field(ge=0, le=2_000_000_000, strict=True)
    status: Literal['open', 'in-review', 'done']
    note: str = Field(max_length=600)


def image_bytes(value):
    try:
        raw = b64decode(value, validate=True)
    except (Base64Error, ValueError) as error:
        raise HTTPException(422, 'The image must be base64 encoded.') from error
    if not 0 < len(raw) <= MAX_IMAGE_BYTES:
        raise HTTPException(422, 'Image must be at most 3 MiB.')
    return raw


def checked_code(value):
    value = value.strip().upper()
    if not CODE.fullmatch(value):
        raise HTTPException(422, 'Invalid trademark code.')
    return value


def checked_room(room):
    if not ROOM.fullmatch(room):
        raise HTTPException(422, 'Use a room slug of up to 32 characters.')


@router.get('/capabilities')
def capabilities(request: Request, actor: Actor):
    encoder = request.app.state.catalog.encoder
    detector = request.app.state.photo_detector
    modes = ['hash', 'global', 'region'] if encoder else ['hash']
    if encoder and request.app.state.catalog.reader:
        modes.append('wordmark')
    return {'model': encoder.version if encoder else None, 'image_modes': modes,
            'photo_detector': detector.version if detector else None, 'labels_ko': KOREAN_NAMES,
            'photo_high_detail': bool(detector and detector.supports_high_detail)}


@router.get('/search/name')
def name_search(request: Request, actor: Actor, q: Annotated[str, Query(min_length=1, max_length=100)],
                limit: Limit = 10):
    try:
        return {'results': request.app.state.catalog.search_names(q, limit)}
    except ValueError as error:
        raise HTTPException(422, str(error)) from error


@router.put('/images/{code}')
def register_image(request: Request, code: str, payload: IndexInput, actor: Actor):
    try:
        return request.app.state.catalog.index_image(checked_code(code), image_bytes(payload.image), payload.regions,
                                                      expected=payload.version, auto_regions=payload.auto_regions,
                                                      region_labels=payload.region_labels)
    except MissingRecord as error:
        raise HTTPException(404, str(error)) from error
    except ImageChanged as error:
        raise HTTPException(409, str(error)) from error
    except ValueError as error:
        raise HTTPException(422, str(error)) from error


@router.get('/library')
def library(request: Request, actor: Actor):
    catalog = request.app.state.catalog
    records = [{'code': doc['_id']} for doc in catalog.images.find({}, {'_id': 1}).sort('_id', 1).limit(6)]
    return {'items': catalog._attach_names(records)}


@router.get('/search/components')
def component_search(request: Request, actor: Actor, q: Annotated[str, Query(min_length=1, max_length=64)],
                     limit: Limit = 10, with_component: Annotated[str | None, Query(min_length=1, max_length=64)] = None,
                     relation: Literal['any', 'left', 'right', 'above', 'below', 'overlap'] = 'any'):
    try:
        return {'mode': 'component',
                'results': request.app.state.catalog.search_components(q, limit, with_component, relation)}
    except ValueError as error:
        raise HTTPException(422, str(error)) from error


@router.get('/thumbnails/{code}')
def thumbnail(request: Request, code: str, actor: Actor):
    images = request.app.state.catalog.images
    key = checked_code(code)
    row = images.find_one({'_id': key}, {'thumbnail': 1})
    if row is not None and 'thumbnail' not in row:
        # Pre-thumbnail documents stay readable without persistent writes on a GET.
        row = images.find_one({'_id': key}, {'raw': 1})
        if row:
            row['thumbnail'] = thumbnail_bytes(decode_image(row['raw']))
    if row is None:
        raise HTTPException(404, 'No indexed image exists for that trademark.')
    return Response(row['thumbnail'], media_type='image/webp', headers={'Cache-Control': 'private, no-store'})


@router.get('/images/{code}/metadata')
def image_metadata(request: Request, code: str, actor: Actor):
    catalog = request.app.state.catalog
    key = checked_code(code)
    row = catalog.images.find_one({'_id': key}, {'size': 1, 'regions': 1, 'region_labels': 1, 'pixel_sha': 1,
                                                'raw_sha': 1, 'embedding_model': 1, 'needs_region_vectors': 1})
    if not row:
        if catalog.trademarks.find_one({'_id': key}, {'_id': 1}):
            return {'version': 'new', 'regions': []}
        raise HTTPException(404, 'Register the trademark code first.')
    return {'size': row['size'], 'regions': row['regions'], 'pixel_sha': row['pixel_sha'], 'version': edit_version(row),
            'region_labels': row.get('region_labels', [''] * len(row['regions']))}


@router.patch('/images/{code}/regions')
def edit_regions(request: Request, code: str, payload: RegionEdit, actor: Actor):
    catalog = request.app.state.catalog
    key = checked_code(code)
    row = catalog.images.find_one({'_id': key}, {'raw': 1, 'raw_sha': 1, 'regions': 1, 'region_labels': 1,
                                                'embedding_model': 1, 'needs_region_vectors': 1})
    if not row or edit_version(row) != payload.version:
        raise HTTPException(409, 'The indexed data changed. Load it before saving.')
    try:
        return catalog.index_image(key, row['raw'], payload.regions, expected=payload.version, auto_regions=False,
                                   region_labels=payload.region_labels)
    except ImageChanged as error:
        raise HTTPException(409, str(error)) from error
    except ValueError as error:
        raise HTTPException(422, str(error)) from error


@router.get('/images/{code}')
def fetch_image(request: Request, code: str, actor: Actor,
                version: Annotated[str | None, Query(pattern=r'^[0-9a-f]{64}$')] = None):
    fields = {'image': 1, 'pixel_sha': 1}
    if version:
        fields.update(raw_sha=1, regions=1, region_labels=1, embedding_model=1, needs_region_vectors=1)
    row = request.app.state.catalog.images.find_one({'_id': checked_code(code)}, fields)
    if row is None:
        raise HTTPException(404, 'No indexed image exists for that trademark.')
    if version and edit_version(row) != version:
        raise HTTPException(409, 'The component changed. Search again to load its current position.')
    return Response(row['image'], media_type='image/png', headers={
        'X-Content-Type-Options': 'nosniff', 'Cache-Control': 'private, no-store', 'ETag': f'"{row["pixel_sha"]}"',
    })


@router.post('/regions')
def regions(request: Request, payload: RegionInput, actor: Actor):
    try:
        image = decode_image(image_bytes(payload.image))
    except ValueError as error:
        raise HTTPException(422, str(error)) from error
    if payload.strategy == 'contrast':
        return {'size': image.size, 'regions': propose_regions(image)}
    detector = request.app.state.photo_detector
    if detector is None:
        raise HTTPException(503, 'Photo object detection is unavailable. Start the lab with its detector model.')
    detections = detector.boxes(image)
    return {'size': image.size, 'regions': [box for box, _, _ in detections],
            'objects': [{'box': box, 'label': name, 'score': score} for box, name, score in detections]}


def scene_image(request, payload):
    if (payload.image is None) == (payload.code is None) or (payload.expected_pixels and payload.code is None):
        raise HTTPException(422, 'Provide one image or indexed code.')
    if payload.code is not None:
        row = request.app.state.catalog.images.find_one({'_id': checked_code(payload.code)}, {'raw': 1, 'pixel_sha': 1})
        if not row:
            raise HTTPException(404, 'No indexed image exists for that code.')
        if payload.expected_pixels and row['pixel_sha'] != payload.expected_pixels:
            raise HTTPException(409, 'The indexed image changed. Open the record again.')
        raw = row['raw']
    else:
        raw = image_bytes(payload.image)
    try:
        return decode_image(raw)
    except ValueError as error:
        raise HTTPException(422, str(error)) from error


@router.post('/shapes')
def inspect_shapes(request: Request, payload: SceneInput, actor: Actor):
    if not shape_slot.acquire(blocking=False):
        raise HTTPException(429, '다른 도안을 분석하고 있습니다. 잠시 뒤 다시 시도해 주세요.')
    try:
        image = scene_image(request, payload)
        objects = []
        for index, item in enumerate(fit_shapes(image), 1):
            layer = item['silhouette'].convert('L').point(lambda value: int(value > 0))
            layer.putpalette([0, 0, 0, 112, 76, 235])
            stream = BytesIO()
            layer.save(stream, format='PNG', bits=1, transparency=0)
            objects.append({'id': index, 'label': item['label'], 'box': item['box'], 'fit': item['fit'],
                            'mask_png': b64encode(stream.getvalue()).decode('ascii')})
        return {'size': image.size, 'objects': objects}
    finally:
        shape_slot.release()


@router.post('/objects')
def inspect_objects(request: Request, payload: SceneInput, actor: Actor):
    detector = request.app.state.photo_detector
    if detector is None:
        raise HTTPException(503, 'Photo detection is unavailable. Start the lab with a local photo detector.')
    image = scene_image(request, payload)
    threshold = REVIEW_SCORE if payload.review_candidates else DETECTOR_SCORE
    if payload.high_detail and not detector.supports_high_detail:
        raise HTTPException(422, 'The active detector does not support the crowded scene profile.')
    return {'model': detector.version, 'size': image.size, 'limit': SCENE_LIMIT, 'min_score': threshold,
            'default_score': DETECTOR_SCORE, 'high_detail': payload.high_detail,
            'objects': detector.objects(image, threshold, payload.high_detail)}


@router.post('/search/image')
def image_search(request: Request, payload: ImageQuery, actor: Actor):
    if (payload.image is None) == (payload.code is None):
        raise HTTPException(422, 'Provide exactly one image or trademark code.')
    if payload.expected_pixels and payload.code is None:
        raise HTTPException(422, 'A loaded image version requires an indexed code.')
    try:
        return request.app.state.catalog.search_image(
            payload.mode, payload.limit, code=checked_code(payload.code) if payload.code else None,
            raw=image_bytes(payload.image) if payload.image is not None else None, roi=payload.roi,
            expected_pixels=payload.expected_pixels, roi_context=payload.roi_context,
            nice_classes=payload.nice_classes,
        )
    except ImageChanged as error:
        raise HTTPException(409, str(error)) from error
    except MissingRecord as error:
        raise HTTPException(404, str(error)) from error
    except ModelUnavailable as error:
        raise HTTPException(503, str(error)) from error
    except ValueError as error:
        raise HTTPException(422, str(error)) from error


@router.get('/jobs')
def job_status(request: Request, actor: Actor):
    return {'jobs': request.app.state.jobs.status()}


@router.get('/alerts')
def alerts(request: Request, actor: Actor):
    return {'alerts': request.app.state.jobs.notifications()}


@router.get('/reviews/{room}')
def get_review(request: Request, room: str, actor: Actor):
    checked_room(room)
    return read_review(request.app.state.lab_db, room)


@router.patch('/reviews/{room}')
async def update_review(request: Request, room: str, payload: ReviewUpdate, actor: Actor):
    checked_room(room)
    db = request.app.state.lab_db
    review = await run_in_threadpool(write_review, db, room, payload.revision, payload.status,
                                    payload.note.strip(), actor)
    if review is None:
        current = await run_in_threadpool(read_review, db, room)
        return JSONResponse({'detail': 'Review changed on another client.', 'review': jsonable_encoder(current)},
                            status_code=409)
    request.app.state.rooms.publish(room, {'type': 'review', 'review': review})
    return review


@router.websocket('/ws/{room}')
async def live_room(socket: WebSocket, room: str):
    state = socket.app.state
    actor = identify(socket.headers, state.gateway_token)
    if not actor or not ROOM.fullmatch(room) or socket.headers.get('origin') != state.lab_origin:
        await socket.close(code=1008)
        return
    await state.rooms.serve(socket, room, actor)

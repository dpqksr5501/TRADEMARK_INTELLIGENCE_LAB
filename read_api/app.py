"""Read the legacy trademark collection after PHP authorizes the request."""

import asyncio
from contextlib import asynccontextmanager, suppress
import json
import logging
import os
from pathlib import Path
from secrets import compare_digest

from fastapi import FastAPI, Request, Response
from pymongo import MongoClient
from pymongo.errors import PyMongoError
from starlette.responses import JSONResponse


RESPONSE_HEADERS = {
    'Cache-Control': 'no-store, no-cache, must-revalidate',
    'Expires': 'Thu, 19 Nov 1981 08:52:00 GMT',
    'Pragma': 'no-cache',
    'Content-Security-Policy': "default-src 'none'; style-src 'self'; form-action 'self'; frame-ancestors 'none'",
    'X-Content-Type-Options': 'nosniff',
    'X-Lab-Backend': 'fastapi',
}
FEATURES_ENABLED = os.environ.get('LAB_EXTENDED') == '1'


async def trim_image_cache(index):
    while True:
        await asyncio.sleep(15)
        index.discard_expired()


@asynccontextmanager
async def lifespan(app: FastAPI):
    token = os.environ['LAB_GATEWAY_TOKEN'].encode('ascii')
    if not token:
        raise ValueError('The gateway token must be configured.')
    app.state.gateway_token = token
    with MongoClient(os.environ['LAB_MONGODB_URI'], serverSelectionTimeoutMS=1500,
                     connectTimeoutMS=1000, timeoutMS=3500) as mongo:
        database = mongo[os.environ['LAB_DB_NAME']]
        app.state.trademarks = database['trademarks']
        runtime = None
        maintenance = None
        if FEATURES_ENABLED:
            from .catalog import Catalog
            from .inference import LocalInference, WebDetector, WebEncoder, WebWordmarkReader
            from .jobs import Jobs
            from .reviews import Rooms

            model_dir = os.environ.get('LAB_MODEL_DIR')
            detector_dir = os.environ.get('LAB_PHOTO_DETECTOR_DIR')
            wordmark_dir = os.environ.get('LAB_WORDMARK_MODEL_DIR')
            app.state.lab_db = database
            app.state.lab_origin = os.environ['LAB_ORIGIN']
            runtime = LocalInference(int(os.environ.get('LAB_CPU_THREADS', 4)), int(os.environ.get('LAB_AI_IDLE_SECONDS', 60)))
            app.state.catalog = Catalog(database, WebEncoder(Path(model_dir), runtime) if model_dir else None,
                                        WebWordmarkReader(wordmark_dir, runtime) if model_dir and wordmark_dir else None,
                                        cache_mib=int(os.environ.get('LAB_SEARCH_CACHE_MIB', 256)),
                                        refresh_seconds=int(os.environ.get('LAB_SEARCH_REFRESH_SECONDS', 60)))
            if model_dir:
                app.state.catalog.images.create_index('pixel_sha')
            app.state.photo_detector = WebDetector(Path(detector_dir), runtime) if detector_dir else None
            app.state.jobs = Jobs(database, app.state.catalog)
            app.state.rooms = Rooms()
            if model_dir and app.state.catalog.image_search.capacity_bytes:
                maintenance = asyncio.create_task(trim_image_cache(app.state.catalog.image_search))
        try:
            yield
        finally:
            if maintenance:
                maintenance.cancel()
                with suppress(asyncio.CancelledError):
                    await maintenance
            if runtime:
                runtime.close()


app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None,
              redirect_slashes=False)

if FEATURES_ENABLED:
    os.environ.setdefault('OPENBLAS_NUM_THREADS', '2')
    os.environ.setdefault('MKL_NUM_THREADS', '2')
    from .features import router
    from .inference import InferenceBusy

    app.include_router(router)

    @app.exception_handler(InferenceBusy)
    async def busy(request, error):
        return JSONResponse({'detail': str(error)}, status_code=503, headers={'Retry-After': '2'})


@app.exception_handler(PyMongoError)
async def mongo_error(request: Request, error: PyMongoError):
    logging.getLogger('uvicorn.error').warning('MongoDB request failed: %s', type(error).__name__)
    return JSONResponse({'detail': 'Database unavailable.'}, status_code=503)


def legacy_json(body, status=200):
    # Match PHP json_encode(JSON_UNESCAPED_UNICODE), including its slash escaping.
    payload = json.dumps(body, ensure_ascii=False, separators=(',', ':'))
    payload = payload.replace('/', r'\/').replace('\u2028', r'\u2028').replace('\u2029', r'\u2029')
    return Response(payload, status_code=status, media_type='application/json; charset=utf-8',
                    headers=RESPONSE_HEADERS)


@app.get('/api/trademarks')
def list_trademarks(request: Request):
    proof = request.headers.get('X-Lab-Gateway-Token', '').encode('utf-8')
    state = request.app.state
    if not compare_digest(proof, state.gateway_token):
        return legacy_json({'error': 'Sign in first.'}, 401)

    try:
        records = [
            {'code': document['_id'], 'name': document['name']}
            for document in state.trademarks.find({}, {'_id': 1, 'name': 1}).sort('_id', 1)
        ]
    except PyMongoError as error:
        logging.getLogger('uvicorn.error').warning('MongoDB read failed: %s', type(error).__name__)
        return legacy_json({'error': 'Database unavailable.'}, 503)
    return legacy_json({'trademarks': records})

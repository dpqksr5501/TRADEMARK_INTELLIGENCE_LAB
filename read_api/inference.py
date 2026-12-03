"""Run occasional web inference in one CPU process and release it after inactivity."""

from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from functools import lru_cache
import multiprocessing
import os
from pathlib import Path
from threading import BoundedSemaphore, Lock, Timer

from .photo_detection import MAX_BOXES, PhotoDetector
from .vision import DinoEncoder
from .wordmarks import WordmarkReader


class InferenceBusy(RuntimeError):
    pass


@lru_cache(maxsize=2)
def _model(kind, directory):
    constructors = {'embed': DinoEncoder, 'detector': PhotoDetector, 'words': WordmarkReader}
    return constructors[kind](Path(directory))


def _infer(kind, directory, threads, inputs, limit):
    os.environ['LAB_CPU_THREADS'] = str(threads)
    if kind == 'words':
        return _model('words', directory).read(inputs)
    if kind == 'wordmark_vector':
        return _model('embed', directory).wordmark_vector(inputs)
    model = _model('embed' if kind == 'embed' else 'detector', directory)
    if kind == 'objects':
        return model.objects(inputs, include_masks=True, **limit)
    return model.embed(inputs) if kind == 'embed' else model.boxes(inputs, limit)


class LocalInference:
    def __init__(self, threads=4, idle_seconds=60):
        self.threads = threads
        self.idle_seconds = idle_seconds
        self._slots = BoundedSemaphore(2)
        self._lock = Lock()
        self._pool = None
        self._timer = None
        self._generation = 0

    def call(self, kind, path, inputs, limit=None):
        if not self._slots.acquire(blocking=False):
            raise InferenceBusy('Both local AI slots are in use. Try again in a moment.')
        try:
            with self._lock:
                self._generation += 1
                if self._timer:
                    self._timer.cancel()
                if self._pool is None:
                    self._pool = ProcessPoolExecutor(max_workers=1, mp_context=multiprocessing.get_context('spawn'))
                try:
                    return self._pool.submit(_infer, kind, str(path), self.threads, inputs, limit).result()
                except BrokenProcessPool as error:
                    self._stop()
                    raise InferenceBusy('The local AI worker stopped. Retry to start a fresh worker.') from error
                finally:
                    if self._pool:
                        self._timer = Timer(self.idle_seconds, self._expire, args=(self._generation,))
                        self._timer.daemon = True
                        self._timer.start()
        finally:
            self._slots.release()

    def _stop(self):
        if self._timer:
            self._timer.cancel()
            self._timer = None
        if self._pool:
            self._pool.shutdown(wait=True)
            self._pool = None

    def _expire(self, generation):
        with self._lock:
            if generation == self._generation:
                self._stop()

    def close(self):
        with self._lock:
            self._generation += 1
            self._stop()


class WebEncoder:
    def __init__(self, path, runtime):
        self.path, self.runtime = path, runtime
        self.version = DinoEncoder(path).version

    def embed(self, images):
        return self.runtime.call('embed', self.path, images)

    def wordmark_vector(self, image):
        return self.runtime.call('wordmark_vector', self.path, image)


class WebWordmarkReader:
    def __init__(self, directory, runtime):
        from .wordmarks import check_weights
        check_weights(directory)
        self.directory, self.runtime = directory, runtime

    def read(self, image):
        return self.runtime.call('words', self.directory, image)


class WebDetector:
    def __init__(self, path, runtime):
        self.path, self.runtime = path, runtime
        detector = PhotoDetector(path)
        self.version = detector.version
        self.supports_high_detail = detector.supports_high_detail

    def boxes(self, image, limit=MAX_BOXES):
        return self.runtime.call('boxes', self.path, image, limit)

    def objects(self, image, threshold, high_detail=False):
        return self.runtime.call('objects', self.path, image, {'threshold': threshold, 'high_detail': high_detail})

"""Bounded live presence and cursors, with durable revisioned reviews."""

import asyncio
from dataclasses import dataclass
import json
import math
import re
from secrets import token_hex
import time

from fastapi import WebSocket, WebSocketDisconnect
from pymongo import ReturnDocument
from pymongo.errors import DuplicateKeyError
from starlette.concurrency import run_in_threadpool


ROOM = re.compile(r'[a-z0-9][a-z0-9-]{0,31}\Z')


def read_review(database, room):
    row = database['lab_reviews'].find_one({'_id': room}, {'_id': 0})
    return row or {'revision': 0, 'status': 'open', 'note': '', 'updated_by': None}


def write_review(database, room, expected, status, note, actor):
    reviews = database['lab_reviews']
    fields = {'status': status, 'note': note, 'updated_by': actor}
    if expected == 0:
        row = {**fields, 'revision': 1}
        try:
            reviews.insert_one({'_id': room, **row})
        except DuplicateKeyError:
            return None
        return row
    return reviews.find_one_and_update(
        {'_id': room, 'revision': expected}, {'$set': fields, '$inc': {'revision': 1}},
        projection={'_id': 0}, return_document=ReturnDocument.AFTER,
    )


@dataclass
class Peer:
    actor: str
    outbox: asyncio.Queue
    last_cursor: float = 0


class Rooms:
    def __init__(self):
        self.connected = {}

    def join(self, room, actor):
        if room not in self.connected and len(self.connected) >= 32:
            return None
        peers = self.connected.setdefault(room, {})
        if len(peers) >= 16:
            return None
        identifier = token_hex(5)
        peer = peers[identifier] = Peer(actor, asyncio.Queue(maxsize=32))
        return identifier, peer

    def leave(self, room, identifier):
        peers = self.connected[room]
        peers.pop(identifier, None)
        if not peers:
            self.connected.pop(room)
        self.presence(room)

    def publish(self, room, message, *, skip=None):
        for identifier, peer in self.connected.get(room, {}).items():
            if identifier != skip:
                if peer.outbox.full():
                    peer.outbox.get_nowait()
                peer.outbox.put_nowait(message)

    def presence(self, room):
        users = [{'id': identifier, 'actor': peer.actor}
                 for identifier, peer in self.connected.get(room, {}).items()]
        self.publish(room, {'type': 'presence', 'members': users})

    async def serve(self, socket: WebSocket, room, actor):
        connection = self.join(room, actor)
        if connection is None:
            await socket.close(code=1013)
            return
        identifier, peer = connection
        tasks = []
        try:
            await socket.accept()
            review = await run_in_threadpool(read_review, socket.app.state.lab_db, room)
            await socket.send_json({'type': 'snapshot', 'self': identifier, 'review': review})
            self.presence(room)
            tasks = [asyncio.create_task(self.receive(socket, room, identifier, peer)),
                     asyncio.create_task(self.send(socket, peer))]
            await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
        finally:
            for task in tasks:
                task.cancel()
            if tasks:
                await asyncio.gather(*tasks, return_exceptions=True)
            self.leave(room, identifier)

    async def send(self, socket, peer):
        while True:
            await asyncio.wait_for(socket.send_json(await peer.outbox.get()), timeout=5)

    async def receive(self, socket, room, identifier, peer):
        try:
            while True:
                raw = await socket.receive_text()
                if len(raw) > 512:
                    await socket.close(code=1009)
                    return
                try:
                    message = json.loads(raw)
                except ValueError:
                    await socket.close(code=1007)
                    return
                if not isinstance(message, dict) or message.get('type') != 'cursor':
                    continue
                x, y = message.get('x'), message.get('y')
                if not all(type(value) in (int, float) and 0 <= value <= 1 and math.isfinite(value)
                           for value in (x, y)):
                    continue
                now = time.monotonic()
                if now - peer.last_cursor >= 0.05:
                    peer.last_cursor = now
                    self.publish(room, {'type': 'cursor', 'id': identifier, 'x': x, 'y': y}, skip=identifier)
        except WebSocketDisconnect:
            pass

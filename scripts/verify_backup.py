"""Rehearse backup and restore of synthetic data using two isolated MongoDB instances."""

import argparse
from contextlib import contextmanager
from hashlib import file_digest
import json
from pathlib import Path
import subprocess
import tempfile

from pymongo import MongoClient
from pymongo.errors import AutoReconnect

from read_api.catalog import Catalog
from read_api.fixtures import write_fixtures
from read_api.jobs import Jobs
from read_api.reviews import read_review, write_review
from read_api.vision import DinoEncoder
from scripts.lab import HIDDEN, HOST, executable, port_open, require_free, stop_owned, wait_for


SOURCE_DB = 'trademark_backup_source'
RESTORED_DB = 'trademark_backup_restored'
EXPECTED_COUNTS = {'trademarks': 6, 'lab_images': 6, 'lab_jobs': 1, 'lab_alerts': 6,
                   'lab_watches': 1, 'lab_reviews': 1}


@contextmanager
def mongo_instance(mongod, port, directory):
    directory.mkdir()
    uri = f'mongodb://{HOST}:{port}/?directConnection=true'
    with (directory / 'mongod.log').open('wb') as log:
        process = subprocess.Popen([mongod, '--bind_ip', HOST, '--port', str(port), '--dbpath', str(directory),
                                    '--wiredTigerCacheSizeGB', '0.25'], stdout=log, stderr=subprocess.STDOUT,
                                   stdin=subprocess.DEVNULL, creationflags=HIDDEN)
        with MongoClient(uri, serverSelectionTimeoutMS=800) as client:
            try:
                wait_for(f'MongoDB {port}', lambda: port_open(port), process)
                client.admin.command('ping')
                yield client, uri
            finally:
                if process.poll() is None:
                    try:
                        client.admin.command('shutdown', timeoutSecs=5)
                    except AutoReconnect:
                        pass
                    finally:
                        try:
                            process.wait(timeout=12)
                        except subprocess.TimeoutExpired:
                            stop_owned(process)


def snapshot(database):
    return {name: {'documents': list(database[name].find().sort('_id')),
                   'indexes': database[name].index_information()}
            for name in sorted(database.list_collection_names())}


def run_tool(command, log):
    with log.open('wb') as stream:
        subprocess.run(command, check=True, stdin=subprocess.DEVNULL, stdout=stream,
                       stderr=subprocess.STDOUT, timeout=45, creationflags=HIDDEN)


def verify(args, directory):
    mongod = executable(args.mongod, 'mongod')
    dump = executable(args.mongodump, 'mongodump')
    restore = executable(args.mongorestore, 'mongorestore')
    require_free([args.port, args.port + 1])
    encoder = DinoEncoder(args.model_dir) if args.model_dir else None
    with (mongo_instance(mongod, args.port, directory / 'source') as (source, source_uri),
          mongo_instance(mongod, args.port + 1, directory / 'destination') as (destination, destination_uri)):
        original = source[SOURCE_DB]
        jobs = Jobs(original, Catalog(original, encoder))
        jobs.watch('orbit')
        jobs.enqueue(write_fixtures(directory / 'fixtures'))
        result = jobs.run_one()
        if result['status'] != 'completed' or result['indexed'] != 6:
            raise RuntimeError(f'Could not create synthetic source data: {result}')
        write_review(original, 'local-review', 0, 'in-review', 'Backup rehearsal', 'synthetic')
        expected = snapshot(original)
        counts = {name: len(record['documents']) for name, record in expected.items()}
        if counts != EXPECTED_COUNTS:
            raise AssertionError(f'Source collections differ from the synthetic fixture: {counts}')

        archive = directory / 'sample.archive.gz'
        run_tool([dump, '--uri', source_uri, '--db', SOURCE_DB, '--archive=' + str(archive), '--gzip'],
                 directory / 'dump.log')
        for name in (RESTORED_DB, RESTORED_DB + '_repeat'):
            if destination[name].list_collection_names():
                raise RuntimeError(f'Target namespace {name} is not empty.')
            run_tool([restore, '--uri', destination_uri, '--nsInclude', f'{SOURCE_DB}.*',
                      '--nsFrom', f'{SOURCE_DB}.*', '--nsTo', f'{name}.*', '--stopOnError',
                      '--archive=' + str(archive), '--gzip'], directory / f'{name}.log')
            restored = destination[name]
            if snapshot(restored) != expected:
                raise AssertionError(f'Restored documents or indexes differ in {name}.')
            restored_catalog = Catalog(restored, encoder)
            match = restored_catalog.search_names('Orbit Triangle', 1)[0]
            if match['code'] != 'SYN-01' or read_review(restored, 'local-review')['revision'] != 1:
                raise AssertionError('A stored trademark or review cannot be read after restore.')
            if encoder:
                query = restored_catalog.search_image('region', 3, code='SYN-01', roi=(35, 42, 112, 122))
                if query['query_inferences'] != 0 or query['results'][0]['code'] != 'SYN-01':
                    raise AssertionError('Stored vectors could not be reused after restore.')
        if snapshot(original) != expected:
            raise AssertionError('The source changed during rehearsal.')
    with archive.open('rb') as stream:
        checksum = file_digest(stream, 'sha256').hexdigest()
    return {'collections': counts, 'restores': 2, 'archive_bytes': archive.stat().st_size,
            'sha256': checksum, 'source_unchanged': True, 'restored_vectors_checked': encoder is not None}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mongod')
    parser.add_argument('--mongodump')
    parser.add_argument('--mongorestore')
    parser.add_argument('--port', type=int, default=18144)
    parser.add_argument('--state-dir', type=Path, default=Path('.lab/backup'))
    parser.add_argument('--model-dir', type=Path)
    args = parser.parse_args()
    if not 1024 <= args.port <= 65534:
        parser.error('--port must be between 1024 and 65534; the destination uses the next port.')
    args.state_dir.mkdir(parents=True, exist_ok=True)
    directory = Path(tempfile.mkdtemp(prefix='backup-', dir=args.state_dir.resolve()))
    print(f'Backup rehearsal files: {directory}', flush=True)
    report = verify(args, directory)
    (directory / 'result.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()

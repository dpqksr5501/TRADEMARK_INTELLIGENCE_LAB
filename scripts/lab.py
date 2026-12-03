"""Run or verify the local PHP migration and optional FastAPI read route."""

import argparse
from contextlib import ExitStack
from dataclasses import dataclass
from http.cookiejar import CookieJar
import json
import os
from pathlib import Path
import re
import secrets
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import (
    HTTPCookieProcessor,
    HTTPRedirectHandler,
    ProxyHandler,
    Request,
    build_opener,
)


ROOT = Path(__file__).resolve().parents[1]
HOST = '127.0.0.1'
HIDDEN = getattr(subprocess, 'CREATE_NO_WINDOW', 0)


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, request, response, code, message, headers, url):
        return None


@dataclass(frozen=True)
class Response:
    status: int
    headers: dict
    body: str


class Client:
    def __init__(self):
        self.opener = build_opener(ProxyHandler({}), HTTPCookieProcessor(CookieJar()), NoRedirect())

    def request(self, port, path, fields=None, *, method=None, headers=None):
        data = None if fields is None else urlencode(fields).encode('ascii')
        request = Request(f'http://{HOST}:{port}{path}', data, method=method,
                          headers={'Connection': 'close', **(headers or {})})
        try:
            response = self.opener.open(request, timeout=6)
        except HTTPError as error:
            response = error
        with response:
            headers = {name.lower(): value for name, value in response.headers.items()}
            return Response(response.code, headers, response.read().decode('utf-8'))


def wait_for(description, test, process=None):
    last = 'no response'
    deadline = time.monotonic() + 12
    while time.monotonic() < deadline:
        if process is not None and process.poll() is not None:
            raise RuntimeError(f'{description}: process exited with {process.returncode}')
        try:
            if test():
                return
        except (OSError, URLError) as error:
            last = str(error)
        time.sleep(0.15)
    raise RuntimeError(f'{description}: timed out ({last})')


def port_open(port):
    with socket.create_connection((HOST, port), timeout=0.4):
        return True


def require_free(ports):
    with ExitStack() as sockets:
        for port in ports:
            listener = sockets.enter_context(socket.socket())
            listener.bind((HOST, port))


def executable(value, name):
    candidate = value if value is not None else shutil.which(name)
    if candidate is None or not Path(candidate).is_file():
        raise ValueError(f'Provide --{name} with a path to the {name} executable.')
    return str(Path(candidate).resolve())


def stop_owned(process):
    if process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=5)


class Lab:
    def __init__(self, args):
        self.php = [executable(args.php, 'php'), '-d', 'display_errors=0', '-d', 'log_errors=1',
                    '-d', 'expose_php=0', '-d', 'post_max_size=16K']
        if args.php_extension:
            self.php += ['-d', f'extension={Path(args.php_extension).resolve(strict=True)}']
        self.mongo = executable(args.mongod, 'mongod')
        self.nginx = executable(args.nginx, 'nginx')
        self.gateway, source, target, self.mongo_port = range(args.port, args.port + 4)
        self.backends = {'source': source, 'target': target}
        self.extended = args.with_lab or args.action == 'verify-lab'
        self.fastapi_port = args.port + 4 if self.extended or args.with_read_api or args.action == 'verify-read' else None
        self.browser = args.browser
        self.read_backend = 'php'
        self.processes = {}
        self.active = None
        self.client = Client()
        self.password = secrets.token_urlsafe(24)
        self.gateway_token = secrets.token_hex(32)

        base = Path(args.state_dir or (ROOT / '.lab' / args.action)).resolve()
        base.mkdir(parents=True, exist_ok=True)
        self.data = base / 'mongo-data'
        self.data.mkdir(exist_ok=True)
        self.run = Path(tempfile.mkdtemp(prefix='run-', dir=base))
        self.proxy = self.run / 'nginx'
        for path in (self.proxy / 'conf', self.proxy / 'logs', self.proxy / 'temp', self.run / 'sessions'):
            path.mkdir(parents=True)
        self.conf = self.proxy / 'conf' / 'nginx.conf'
        self.template = (ROOT / 'nginx' / 'nginx.conf.template').read_text(encoding='utf-8')
        self.env = {
            **os.environ,
            'LAB_MONGODB_URI': f'mongodb://{HOST}:{self.mongo_port}/?directConnection=true',
            'LAB_DB_NAME': 'trademark_lab' if args.action == 'run' else f'lab_test_{secrets.token_hex(6)}',
            'LAB_SESSION_DIR': str(self.run / 'sessions'),
            'LAB_ADMIN_PASSWORD': self.password,
            'LAB_GATEWAY_TOKEN': self.gateway_token,
            'LAB_EXTENDED': '1' if self.extended else '0',
            'LAB_ORIGIN': f'http://{HOST}:{self.gateway}',
            'LAB_MODEL_DIR': str(args.model_dir.resolve(strict=True)) if args.model_dir else '',
            'LAB_PHOTO_DETECTOR_DIR': str(args.photo_detector_dir.resolve(strict=True)) if args.photo_detector_dir else '',
            'LAB_WORDMARK_MODEL_DIR': str(args.wordmark_model_dir.resolve(strict=True)) if args.wordmark_model_dir else '',
            'LAB_CPU_THREADS': str(args.cpu_threads),
            'LAB_AI_IDLE_SECONDS': str(args.ai_idle_seconds),
        }

    def start_process(self, name, command, cwd=None, env=None):
        with (self.run / f'{name}.log').open('ab') as log:
            process = subprocess.Popen(command, cwd=cwd, env=env, stdin=subprocess.DEVNULL,
                                       stdout=log, stderr=subprocess.STDOUT, creationflags=HIDDEN)
        self.processes[name] = process
        return process

    def nginx_command(self, *args):
        return [self.nginx, '-p', self.proxy.as_posix() + '/', *args]

    def nginx_control(self, *args):
        result = subprocess.run(self.nginx_command(*args), cwd=self.proxy,
                                capture_output=True, text=True, errors='replace', timeout=10,
                                creationflags=HIDDEN)
        if result.returncode:
            raise RuntimeError(f'nginx {args}: {(result.stderr or result.stdout).strip()}')

    def config_for(self, backend, read_backend):
        def route_template(name):
            return (ROOT / 'nginx' / f'{name}.conf.template').read_text(encoding='utf-8')

        read_route = route_template('fastapi-read') if read_backend == 'fastapi' else ''
        feature_route = route_template('features') if self.extended else ''
        auth_route = (route_template('session-check') if read_route or feature_route else
                      'location = /_lab/session-check { return 404; }')
        return (self.template.replace('@GATEWAY_PORT@', str(self.gateway))
                .replace('@READ_BACKEND@', read_backend)
                .replace('@READ_ROUTE@', read_route)
                .replace('@AUTH_ROUTE@', auth_route)
                .replace('@FEATURE_ROUTE@', feature_route)
                .replace('@FASTAPI_PORT@', str(self.fastapi_port))
                .replace('@GATEWAY_TOKEN@', self.gateway_token)
                .replace('@BACKEND_PORT@', str(self.backends[backend])))

    def healthy(self, port, backend, read_backend=None):
        response = self.client.request(port, '/health')
        return (response.status == 200 and response.headers.get('x-lab-backend') == backend
                and (read_backend is None or response.headers.get('x-lab-read-route') == read_backend))

    def read_api_healthy(self):
        response = self.client.request(self.fastapi_port, '/api/trademarks',
                                       headers={'X-Lab-Gateway-Token': self.gateway_token})
        return response.status == 200 and response.headers.get('x-lab-backend') == 'fastapi'

    def start(self):
        ports = [self.gateway, *self.backends.values(), self.mongo_port]
        if self.fastapi_port is not None:
            ports.append(self.fastapi_port)
        require_free(ports)
        subprocess.run(self.php + ['-r', 'exit(extension_loaded("mongodb") ? 0 : 1);'],
                       check=True, timeout=10, creationflags=HIDDEN)
        mongo = self.start_process('mongod', [self.mongo, '--dbpath', str(self.data),
                                   '--bind_ip', HOST, '--port', str(self.mongo_port),
                                   '--wiredTigerCacheSizeGB', '0.25'], cwd=self.run)
        wait_for('MongoDB port', lambda: port_open(self.mongo_port), mongo)
        self.deploy('source')
        self.conf.write_text(self.config_for('source', 'php'), encoding='utf-8')
        self.nginx_control('-t')
        proxy = self.start_process('nginx', self.nginx_command('-g', 'daemon off;'), cwd=self.proxy)
        wait_for('Gateway on source', lambda: self.healthy(self.gateway, 'source'), proxy)
        self.active = 'source'
        if self.fastapi_port is not None:
            self.start_read_api()

    def deploy(self, backend):
        if backend in self.processes:
            raise RuntimeError(f'{backend} already has a deployment in this run.')
        release = self.run / 'deployments' / backend
        for directory in ('public', 'src'):
            shutil.copytree(ROOT / directory, release / directory)
        command = self.php + ['-S', f'{HOST}:{self.backends[backend]}', '-t', 'public', 'public/index.php']
        process = self.start_process(backend, command, cwd=release,
                                     env={**self.env, 'LAB_BACKEND': backend})
        wait_for(f'{backend} PHP health', lambda: self.healthy(self.backends[backend], backend), process)

    def start_read_api(self):
        command = [sys.executable, '-B', '-m', 'uvicorn', 'read_api.app:app', '--host', HOST,
                   '--port', str(self.fastapi_port), '--no-server-header', '--no-proxy-headers',
                   '--ws', 'websockets-sansio' if self.extended else 'none']
        if self.extended:
            command += ['--ws-max-size', '1024']
        env = {**os.environ, **{name: self.env[name] for name in
                               ('LAB_MONGODB_URI', 'LAB_DB_NAME', 'LAB_GATEWAY_TOKEN', 'LAB_EXTENDED',
                                'LAB_ORIGIN', 'LAB_MODEL_DIR', 'LAB_PHOTO_DETECTOR_DIR', 'LAB_WORDMARK_MODEL_DIR',
                                'LAB_CPU_THREADS', 'LAB_AI_IDLE_SECONDS')}}
        process = self.start_process('fastapi', command, cwd=ROOT, env=env)
        wait_for('FastAPI read readiness', self.read_api_healthy, process)

    def route(self, backend):
        process = self.processes.get(backend)
        if process is None or process.poll() is not None:
            raise RuntimeError(f'Deploy and start {backend} before routing traffic.')
        if not self.healthy(self.backends[backend], backend):
            raise RuntimeError(f'{backend} is unhealthy. Current route is still {self.active}.')
        self.reload_routes(backend, self.read_backend)

    def route_read(self, backend):
        if backend == 'fastapi':
            process = self.processes.get('fastapi')
            if process is None or process.poll() is not None or not self.read_api_healthy():
                raise RuntimeError('FastAPI is unavailable. Start the lab with --with-read-api first.')
        self.reload_routes(self.active, backend)

    def reload_routes(self, backend, read_backend):
        previous, previous_read = self.active, self.read_backend
        candidate = self.conf.with_name('candidate.conf')
        candidate.write_text(self.config_for(backend, read_backend), encoding='utf-8')
        self.nginx_control('-t', '-c', 'conf/candidate.conf')
        candidate.replace(self.conf)
        try:
            self.nginx_control('-s', 'reload')
            wait_for(f'Gateway on PHP {backend}, reads {read_backend}',
                     lambda: self.healthy(self.gateway, backend, read_backend),
                     self.processes['nginx'])
        except (OSError, RuntimeError, subprocess.SubprocessError) as error:
            candidate.write_text(self.config_for(previous, previous_read), encoding='utf-8')
            candidate.replace(self.conf)
            self.nginx_control('-s', 'reload')
            wait_for(f'Gateway recovered on {previous}',
                     lambda: self.healthy(self.gateway, previous, previous_read),
                     self.processes['nginx'])
            raise RuntimeError(f'Route change failed and was reverted to PHP {previous}, reads {previous_read}.') from error
        self.active = backend
        self.read_backend = read_backend

    def close(self):
        proxy = self.processes.get('nginx')
        if proxy is not None and proxy.poll() is None:
            try:
                self.nginx_control('-s', 'quit')
                proxy.wait(timeout=8)
            except (OSError, RuntimeError, subprocess.SubprocessError) as error:
                print(f'Nginx graceful shutdown failed: {error}', file=sys.stderr)
                stop_owned(proxy)
        for backend in (*self.backends, 'fastapi'):
            if backend in self.processes:
                stop_owned(self.processes[backend])
        mongo = self.processes.get('mongod')
        if mongo is not None and mongo.poll() is None:
            shutdown = r'''
                $manager = new MongoDB\Driver\Manager(getenv('LAB_MONGODB_URI'));
                try { $manager->executeCommand('admin', new MongoDB\Driver\Command(['shutdown'=>1])); }
                catch (MongoDB\Driver\Exception\ConnectionException) { }
            '''
            try:
                subprocess.run(self.php + ['-r', shutdown], env=self.env, check=True,
                               timeout=8, creationflags=HIDDEN)
                mongo.wait(timeout=8)
            except (OSError, subprocess.SubprocessError) as error:
                print(f'Lab MongoDB graceful shutdown failed: {error}', file=sys.stderr)
                stop_owned(mongo)


def expect(response, status, backend=None, upstream=None):
    if response.status != status:
        raise AssertionError(f'Expected HTTP {status}, received {response.status}: {response.body[:350]}')
    if backend is not None and response.headers.get('x-lab-backend') != backend:
        raise AssertionError(f'Expected backend {backend}, headers were {response.headers}')
    if upstream is not None and response.headers.get('x-lab-upstream') != f'{HOST}:{upstream}':
        raise AssertionError(f'Expected Nginx upstream on port {upstream}, headers were {response.headers}')
    return response


def form_token(response):
    match = re.search(r'name="csrf" value="([a-f0-9]{64})"', response.body)
    if not match:
        raise AssertionError('Expected a CSRF token on the HTML form.')
    return match.group(1)


def sign_in(client, lab, backend):
    page = expect(client.request(lab.gateway, '/'), 200, backend, lab.backends[backend])
    expect(client.request(lab.gateway, '/login', {'csrf': form_token(page), 'password': lab.password}),
           303, backend, lab.backends[backend])
    return form_token(expect(client.request(lab.gateway, '/'), 200, backend, lab.backends[backend]))


def verify(lab):
    client = Client()
    url, source, target = lab.gateway, lab.backends['source'], lab.backends['target']
    expect(client.request(url, '/api/trademarks'), 401, 'source', source)
    expect(client.request(url, '/trademarks', {'code': 'DENIED', 'name': 'Anonymous'}), 401, 'source', source)
    expect(client.request(url, '/style.css'), 200, upstream=source)
    token = sign_in(client, lab, 'source')

    def register(code, name, status, backend, csrf=token):
        expect(client.request(url, '/trademarks', {'csrf': csrf, 'code': code, 'name': name}),
               status, backend, lab.backends[backend])

    def records(port, backend, upstream=None):
        return expect(client.request(port, '/api/trademarks'), 200, backend, upstream).body

    register('LAB-001', '별빛 우체국', 403, 'source', csrf='invalid')
    register('LAB-001', '', 422, 'source')
    register('LAB-001', '별빛 우체국', 303, 'source')
    register('LAB-001', 'Duplicate', 409, 'source')
    before = records(url, 'source', source)
    print('PASS: source accepted a sample through Nginx and enforced login, CSRF, input and uniqueness.')

    lab.deploy('target')
    if records(target, 'target') != before or records(url, 'source', source) != before:
        raise AssertionError('The direct target preview differs from the active source.')
    print('PASS: separately deployed target returned identical data before cutover.')

    lab.route('target')
    if records(url, 'target', target) != before:
        raise AssertionError('Cutover changed the existing response.')
    register('LAB-002', '초록 항구', 303, 'target')
    after = records(url, 'target', target)
    if json.loads(after) != {'trademarks': [{'code': 'LAB-001', 'name': '별빛 우체국'},
                                             {'code': 'LAB-002', 'name': '초록 항구'}]}:
        raise AssertionError('Target did not persist both samples in MongoDB.')
    lab.route('source')
    if records(url, 'source', source) != after:
        raise AssertionError('The target write was missing after rollback.')
    print('PASS: source -> target -> source at the same URL; session and both writes survived rollback.')

    lab.route('target')
    stop_owned(lab.processes['target'])
    failure = client.request(url, '/health')
    if failure.status not in (502, 504):
        raise AssertionError(f'Expected an upstream error after stopping target, received HTTP {failure.status}.')
    expect(failure, failure.status, upstream=target)
    lab.route('source')
    if records(url, 'source', source) != after:
        raise AssertionError('Data changed after rollback from a stopped target.')
    print(f'PASS: stopped target returned HTTP {failure.status}; rollback restored HTTP 200 and both records.')


def compare_contract(expected, actual):
    headers = ('content-type', 'cache-control', 'expires', 'pragma',
               'content-security-policy', 'x-content-type-options')
    if (expected.status, expected.body) != (actual.status, actual.body):
        raise AssertionError('HTTP status or response body differs from PHP.')
    for name in headers:
        if expected.headers.get(name) != actual.headers.get(name):
            raise AssertionError(f'{name}: expected {expected.headers.get(name)!r}, got {actual.headers.get(name)!r}.')


def verify_read(lab):
    client, anonymous = Client(), Client()
    gateway, php, fastapi = lab.gateway, lab.backends['source'], lab.fastapi_port
    path = '/api/trademarks'
    denied = expect(anonymous.request(gateway, path), 401, 'source', php)
    token = sign_in(client, lab, 'source')
    empty = expect(client.request(gateway, path), 200, 'source', php)
    lab.route_read('fastapi')
    compare_contract(empty, expect(client.request(gateway, path), 200, 'fastapi', fastapi))
    lab.route_read('php')
    for code, name in [('LAB-020', '별빛 / 우체국'), ('LAB-010', '초록 항구')]:
        expect(client.request(gateway, '/trademarks', {'csrf': token, 'code': code, 'name': name}),
               303, 'source', php)
    baseline = expect(client.request(gateway, path), 200, 'source', php)
    payload = json.loads(baseline.body)['trademarks']
    if [item['code'] for item in payload] != ['LAB-010', 'LAB-020']:
        raise AssertionError('PHP baseline did not return the two trademarks in code order.')
    post = expect(client.request(gateway, path, {'code': 'UNUSED'}), 404, 'source', php)
    head = expect(client.request(gateway, path, method='HEAD'), 404, 'source', php)
    encoded_path = '/api/%74rademarks'
    encoded = expect(client.request(gateway, encoded_path), 404, 'source', php)

    lab.route_read('fastapi')
    migrated = expect(client.request(gateway, path + '?check=contract'), 200, 'fastapi', fastapi)
    compare_contract(baseline, migrated)
    compare_contract(denied, expect(anonymous.request(gateway, path), 401, 'source', php))
    invalid = {'Cookie': 'TIL_LAB_SESSION=invalid-session-id', 'X-Lab-Gateway-Token': 'invalid'}
    compare_contract(denied, expect(anonymous.request(gateway, path, headers=invalid), 401, 'source', php))
    expect(client.request(gateway, '/_lab/session-check'), 404)
    expect(client.request(php, '/_lab/session-check'), 404, 'source')
    expect(client.request(fastapi, path), 401, 'fastapi')
    print('PASS: PHP session authorized FastAPI on the same URL; JSON bytes and response headers match PHP.')
    print('PASS: anonymous access, invalid session, direct FastAPI and private session-check access were denied.')

    compare_contract(post, expect(client.request(gateway, path, {'code': 'UNUSED'}), 404, 'source', php))
    compare_contract(head, expect(client.request(gateway, path, method='HEAD'), 404, 'source', php))
    compare_contract(encoded, expect(client.request(gateway, encoded_path), 404, 'source', php))
    fresh = Client()
    fresh_token = sign_in(fresh, lab, 'source')
    expect(fresh.request(gateway, '/trademarks', {'csrf': fresh_token, 'code': 'LAB-030', 'name': '달빛 도서관'}),
           303, 'source', php)
    with_new_write = expect(fresh.request(gateway, path), 200, 'fastapi', fastapi)
    if [item['code'] for item in json.loads(with_new_write.body)['trademarks']] != ['LAB-010', 'LAB-020', 'LAB-030']:
        raise AssertionError('FastAPI did not see a new record registered by PHP.')
    print('PASS: PHP still handled login, registration, POST and HEAD; the Python read saw the PHP write.')

    lab.route_read('php')
    compare_contract(with_new_write, expect(fresh.request(gateway, path), 200, 'source', php))
    compare_contract(denied, expect(anonymous.request(gateway, path), 401, 'source', php))
    print('PASS: normal read rollback to PHP kept both authorization and the new record.')

    lab.route_read('fastapi')
    stop_owned(lab.processes['fastapi'])
    failure = fresh.request(gateway, path)
    if failure.status not in (502, 504):
        raise AssertionError(f'Expected an upstream error after stopping FastAPI, got HTTP {failure.status}.')
    expect(failure, failure.status, upstream=fastapi)
    expect(fresh.request(gateway, '/'), 200, 'source', php)
    lab.route_read('php')
    compare_contract(with_new_write, expect(fresh.request(gateway, path), 200, 'source', php))
    print(f'PASS: stopped FastAPI returned HTTP {failure.status}; PHP rollback restored the authenticated read.')


def interactive(lab):
    password_path = lab.run / 'lab-password.txt'
    password_path.write_text(lab.password, encoding='utf-8')
    print(f'Open http://{HOST}:{lab.gateway}/ | Local password file: {password_path}')
    commands = 'deploy-target, switch, rollback, status, quit'
    if lab.fastapi_port is not None:
        commands += ', switch-read, rollback-read'
    print(f'Commands: {commands}')
    try:
        while (command := input('lab> ').strip()) != 'quit':
            try:
                if command == 'deploy-target':
                    lab.deploy('target')
                    print(f'Target preview: http://{HOST}:{lab.backends["target"]}/')
                elif command == 'switch':
                    lab.route('target')
                elif command == 'rollback':
                    lab.route('source')
                elif command == 'switch-read' and lab.fastapi_port is not None:
                    lab.route_read('fastapi')
                elif command == 'rollback-read' and lab.fastapi_port is not None:
                    lab.route_read('php')
                elif command != 'status':
                    print(f'Commands: {commands}')
                    continue
                print(f'Active backend: {lab.active}')
                if lab.fastapi_port is not None:
                    print(f'GET /api/trademarks: {lab.read_backend}')
            except (OSError, RuntimeError, subprocess.SubprocessError) as error:
                print(error, file=sys.stderr)
    except EOFError:
        pass


def verify_lab(lab):
    lab.env['LAB_QA_API_PID'] = str(lab.processes['fastapi'].pid)
    command = [sys.executable, '-B', '-X', 'utf8', '-m', 'scripts.verify_features', str(lab.run)]
    if lab.browser:
        command += ['--browser', str(lab.browser.resolve(strict=True))]
    result = subprocess.run(command, cwd=ROOT, env=lab.env, capture_output=True, text=True,
                            encoding='utf-8', errors='replace', timeout=420, creationflags=HIDDEN)
    (lab.run / 'feature-verification.log').write_text(result.stdout + result.stderr, encoding='utf-8')
    print(result.stdout, end='')
    if result.returncode:
        raise RuntimeError(result.stderr.strip() or f'Feature verification exited with {result.returncode}.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('run', 'verify', 'verify-read', 'verify-lab'))
    parser.add_argument('--php')
    parser.add_argument('--php-extension', help='Optional path to the matching MongoDB extension DLL.')
    parser.add_argument('--mongod')
    parser.add_argument('--nginx')
    parser.add_argument('--with-read-api', action='store_true', help='Prepare FastAPI when running interactively.')
    parser.add_argument('--with-lab', action='store_true', help='Enable authenticated search and review when running.')
    parser.add_argument('--model-dir', type=Path, help='Optional local DINOv2-S directory for the extended lab.')
    parser.add_argument('--photo-detector-dir', type=Path, help='Local RF-DETR Small, Seg Small, Nano or RT-DETR-R18 model.')
    parser.add_argument('--wordmark-model-dir', type=Path, help='Local PP-OCRv5 models in ocr/ and ocrdet/.')
    parser.add_argument('--cpu-threads', type=int, choices=range(1, 5), default=4, help='Maximum CPU inference threads.')
    parser.add_argument('--ai-idle-seconds', type=int, default=60, help='Release the web AI process after this idle interval.')
    parser.add_argument('--browser', type=Path, help='Installed Chromium browser for verify-lab.')
    parser.add_argument('--port', type=int, default=18080, help='Gateway port. Reserves three or four more ports.')
    parser.add_argument('--state-dir', help='Directory for local MongoDB files, deployments and logs.')
    args = parser.parse_args()
    if not 1 <= args.ai_idle_seconds <= 3600:
        parser.error('--ai-idle-seconds must be between 1 and 3600.')
    last_port = 65531 if args.with_read_api or args.with_lab or args.action in ('verify-read', 'verify-lab') else 65532
    if not 1024 <= args.port <= last_port:
        parser.error(f'--port must be in the range 1024 to {last_port}.')
    lab = Lab(args)
    print(f'Run files: {lab.run}', flush=True)
    try:
        lab.start()
        commands = {'run': interactive, 'verify': verify, 'verify-read': verify_read, 'verify-lab': verify_lab}
        commands[args.action](lab)
    finally:
        lab.close()


if __name__ == '__main__':
    try:
        main()
    except (ValueError, OSError, RuntimeError, AssertionError, subprocess.SubprocessError) as error:
        print(f'Failed: {error}', file=sys.stderr)
        sys.exit(1)
    except KeyboardInterrupt:
        sys.exit(130)

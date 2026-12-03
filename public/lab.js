import {startSearch} from './lab-search.js';
import {startShapes} from './lab-shapes.js';
import {startReview} from './lab-review.js';
import {startObjects} from './lab-objects.js';
import {startEditor} from './lab-editor.js';

const find = (id) => document.getElementById(id);
const csrf = document.querySelector('.workspace').dataset.csrf;
const imageLimit = 3 * 1024 * 1024;
let sessionExpired = false;
let onSessionExpired;

function setStatus(id, text, tone = '') {
    const status = find(id);
    status.textContent = text;
    status.dataset.tone = tone;
    status.hidden = !text;
}

async function api(path, {method = 'GET', data, signal, image = false} = {}) {
    const options = {method, signal, cache: 'no-store'};
    if (data !== undefined) {
        options.headers = {'Content-Type': 'application/json', 'X-Lab-CSRF': csrf};
        options.body = JSON.stringify(data);
    }

    let response;
    try {
        response = await fetch(`/api/lab${path}`, options);
    } catch (error) {
        if (error.name === 'AbortError') throw error;
        throw new Error('로컬 서버에 연결할 수 없습니다. 서버 실행 상태를 확인한 후 다시 시도해 주세요.');
    }
    if (image && response.ok) {
        const etag = response.headers.get('etag');
        return {blob: await response.blob(), pixels: etag?.match(/^"([0-9a-f]{64})"$/)?.[1]};
    }
    const body = await response.json().catch(() => ({}));
    if (response.ok) return body;
    if (response.status === 401 && !sessionExpired) {
        sessionExpired = true;
        find('session-warning').hidden = false;
        onSessionExpired?.();
    }

    const statusText = {
        401: '세션이 만료되었습니다. 다시 로그인이 필요합니다.',
        403: '세션이 변경되었습니다. 새로고침 후 다시 시도해 주세요.',
        413: '3 MiB 이하 이미지를 선택하세요.',
        422: '입력값을 확인한 후 다시 시도해 주세요.',
        502: '검색 서버에 연결할 수 없습니다. 잠시 후 다시 시도해 주세요.',
        504: '응답 시간이 초과되었습니다. 다시 시도해 주세요.',
    };
    const message = typeof body.detail === 'string' ? body.detail
        : statusText[response.status] || `요청을 처리하지 못했습니다(HTTP ${response.status}).`;
    const error = new Error(message);
    error.status = response.status;
    error.review = body.review;
    throw error;
}

function selectedFile(id) {
    const file = find(id).files[0];
    if (!file) throw new Error('PNG, JPEG 또는 WebP 파일을 선택하세요.');
    if (file.size > imageLimit) throw new Error('3 MiB 이하 이미지를 선택하세요.');
    return file;
}

function fileData(file) {
    return new Promise((resolve, reject) => {
        const reader = new FileReader();
        reader.onload = () => resolve(reader.result.split(',', 2)[1]);
        reader.onerror = () => reject(new Error('선택한 이미지를 읽지 못했습니다.'));
        reader.readAsDataURL(file);
    });
}

function bindForm(id, handler) {
    find(id).addEventListener('submit', (event) => {
        event.preventDefault();
        handler();
    });
}

async function refreshActivity() {
    const button = find('activity-refresh');
    if (button.disabled) return;
    button.disabled = true;
    setStatus('activity-status', '기록 불러오는 중…');
    const list = find('activity');
    try {
        const [imports, alerts] = await Promise.all([api('/jobs'), api('/alerts')]);
        const labels = [...imports.jobs.map((job) => {
            const checks = job.image_checks;
            const status = `가져오기 · ${job.status} · ${job.next}/${job.total}`;
            if (!checks || !(checks.compared || checks.unavailable)) return status;
            const unavailable = checks.unavailable ? ` · 이미지 비교 불가 ${checks.unavailable}건` : '';
            return `${status} · 이미지 비교 ${checks.compared}건${unavailable}`;
        }), ...alerts.alerts.map((alert) => {
            if (alert.kind !== 'image') return `${alert.name} · 검색어 ‘${alert.term}’ 일치`;
            const source = alert.source ? ` · ${alert.source.office} ${alert.source.application}` : '';
            const method = alert.mode === 'whole-symbol' ? '전체·심벌' : '전체 이미지';
            return `${alert.name}${source} · 감시 상표 ${alert.reference_code} · ${method} 유사도 ${alert.score.toFixed(3)}`;
        })];
        list.replaceChildren(...labels.map((text) => {
            const row = document.createElement('li');
            row.textContent = text;
            return row;
        }));
        list.hidden = !labels.length;
        setStatus('activity-status', labels.length ? '' : '가져오기 기록과 알림이 아직 없습니다.');
    } catch (error) {
        setStatus('activity-status', error.message, 'error');
    } finally {
        button.disabled = false;
    }
}

let names = {};
const capabilities = api('/capabilities').then(body => {
    names = body.labels_ko || {};
    return body;
});
const labelName = key => Object.hasOwn(names, key) ? names[key] : key;
const ui = {find, api, setStatus, bindForm, selectedFile, fileData, labelName};
const search = startSearch(ui, capabilities);
startShapes(ui, capabilities, search);
startObjects(ui, capabilities, search.useObject);
let review;
let libraryVersion = 0;
let libraryLoaded = -1;
startEditor(ui, () => { libraryVersion++; }, capabilities);
const screens = {
    home: ['상표 분석실', ''],
    shapes: ['상표 도형 분석', '지원 도형 6종 · 삼각형, 고리, 십자, 마름모, 세 줄, 별'],
    search: ['등록 상표 검색', '상표명, 이미지 또는 구성요소를 기준으로 등록 상표를 조회합니다.'],
    objects: ['사진 객체 분석', '사진 한 장에서 여러 객체의 분류와 위치를 확인합니다.'],
    editor: ['상표 이미지 편집', '등록 상표의 이미지와 검색용 영역을 관리합니다.'],
    review: ['공동 검토', '검토방별 메모와 진행 상태를 공유합니다.'],
};

function updateNav(event) {
    const [hash, params] = location.hash.slice(1).split('?');
    const view = Object.hasOwn(screens, hash) ? hash : 'home';
    const anchor = '#' + view;
    for (const name of Object.keys(screens)) find(name + '-view').hidden = name !== view;
    find('view-title').textContent = screens[view][0];
    find('view-description').textContent = screens[view][1];
    find('view-description').hidden = !screens[view][1];
    find('capabilities').hidden = view !== 'search';
    const skip = document.querySelector('.skip-link');
    skip.href = '#' + view + '-view';
    skip.textContent = '본문 바로가기';
    document.title = screens[view][0] + ' · Trademark Intelligence Lab';
    if (view === 'review' && !review && !sessionExpired) {
        review = startReview(ui);
        refreshActivity();
    } else review?.setActive(view === 'review');
    if (['home', 'search'].includes(view) && libraryVersion !== libraryLoaded) {
        libraryLoaded = libraryVersion;
        capabilities.then(search.loadLibrary).catch(() => {
            libraryLoaded = -1;
            setStatus('desk-library-status', '색인 목록을 불러오지 못했습니다. 전체 등록부에서 확인할 수 있습니다.', 'error');
        });
    }
    for (const link of document.querySelectorAll('.app-bar nav a')) {
        if (link.getAttribute('href') === anchor) link.setAttribute('aria-current', 'page');
        else link.removeAttribute('aria-current');
    }
    if (event) {
        window.scrollTo(0, 0);
        find('view-title').focus({preventScroll: true});
    }
    if (view === 'editor' && params) {
        const code = new URLSearchParams(params).get('code');
        if (code && /^[A-Z0-9][A-Z0-9-]{0,31}$/.test(code)) {
            find('index-code').value = code;
            find('editor-open').requestSubmit();
        }
    }
}

find('view-title').tabIndex = -1;
document.querySelector('.skip-link').addEventListener('click', (event) => {
    event.preventDefault();
    const visible = document.querySelector('main > [id$="-view"]:not([hidden])');
    visible.tabIndex = -1;
    visible.focus();
});
window.addEventListener('hashchange', updateNav);
updateNav();
find('activity-refresh').addEventListener('click', refreshActivity);
onSessionExpired = () => review?.signOut();

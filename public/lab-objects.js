import {setBox} from './lab-search.js';

export function startObjects({find, api, setStatus, selectedFile, fileData, labelName}, capabilities, useObject) {
    const input = find('scene-file');
    const image = find('scene-image');
    const run = find('scene-run');
    const boxes = find('scene-boxes');
    const list = find('scene-list');
    const search = find('scene-search');
    let file, url, controller, selected, canSearch = false;
    let objects = [];
    let lastScene, maskUrl;
    const mask = find('scene-mask');
    input.disabled = true;

    function resetResults() {
        lastScene = undefined;
        find('scene-review-control').hidden = true;
        find('scene-review').checked = false;
        showMask(null);
        objects = [];
        selected = undefined;
        boxes.replaceChildren();
        list.replaceChildren();
        search.hidden = true;
        find('scene-count').textContent = '';
        find('show-all-control').hidden = true;
    }

    function showMask(encoded) {
        if (maskUrl) URL.revokeObjectURL(maskUrl);
        maskUrl = undefined;
        mask.hidden = !encoded;
        if (!encoded) { mask.removeAttribute('src'); return; }
        const bytes = Uint8Array.from(atob(encoded), char => char.charCodeAt(0));
        maskUrl = URL.createObjectURL(new Blob([bytes], {type: 'image/png'}));
        mask.src = maskUrl;
    }

    function select(index) {
        selected = index;
        showMask(objects[index].mask_png);
        for (const [i, row] of Array.from(list.children).entries()) {
            row.firstChild.setAttribute('aria-pressed', String(i === index));
            boxes.children[i].classList.toggle('selected', i === index);
            boxes.children[i].firstChild.textContent = i === index ? `${i + 1} · ${labelName(objects[i].label)}` : i + 1;
        }
        search.hidden = !canSearch;
    }

    function draw(body) {
        const [width, height] = body.size;
        lastScene = body;
        boxes.replaceChildren();
        list.replaceChildren();
        selected = undefined;
        search.hidden = true;
        showMask(null);
        const standard = body.objects.filter(item => item.score > body.default_score);
        const extra = body.objects.length - standard.length;
        find('scene-review-control').hidden = !extra;
        find('scene-extra').textContent = `(+${extra})`;
        objects = find('scene-review').checked ? body.objects : standard;
        for (const [i, item] of objects.entries()) {
            const frame = document.createElement('span');
            frame.className = 'object-box';
            const badge = document.createElement('b');
            badge.textContent = item.id;
            frame.append(badge);
            setBox(frame, item.box, {width, height});
            boxes.append(frame);
            const entry = document.createElement('li');
            const button = document.createElement('button');
            button.type = 'button';
            button.className = 'object-row';
            const number = document.createElement('span');
            number.className = 'object-number';
            number.textContent = item.id;
            const label = document.createElement('strong');
            label.textContent = labelName(item.label);
            const confidence = document.createElement('small');
            confidence.textContent = Math.round(item.score * 100) + '%' + (item.score <= body.default_score ? ' · 검토' : '');
            button.setAttribute('aria-label', `객체 ${item.id}, ${labelName(item.label)}, 모델 점수 ${confidence.textContent}`);
            button.append(number, label, confidence);
            button.addEventListener('click', () => select(i));
            entry.append(button);
            list.append(entry);
        }
        if (objects.length) select(0);
        find('show-all-control').hidden = objects.length < 2;
        const classes = new Set(objects.map(item => item.label)).size;
        find('scene-count').textContent = `객체 ${objects.length}개 · ${classes}종류`;
        const cap = objects.length === body.limit ? ` 상위 ${body.limit}개까지 표시합니다.` : '';
        setStatus('scene-status', objects.length ? '목록이나 사진에서 객체를 선택하세요. 겹친 곳을 다시 누르면 다음 객체가 선택됩니다. 백분율은 모델 점수입니다.' + cap
            : '기준을 넘은 객체가 없습니다. 가까이 찍은 사진이나 낮은 점수 후보를 확인하세요.');
    }

    async function analyze(upload) {
        controller?.abort();
        const request = new AbortController();
        controller = request;
        run.disabled = true;
        resetResults();
        try {
            if (upload) {
                file = selectedFile('scene-file');
                if (url) URL.revokeObjectURL(url);
                url = URL.createObjectURL(file);
                image.src = url;
                image.alt = '분석할 사진';
                find('scene-credit').hidden = true;
                run.textContent = '다시 분석';
            }
            setStatus('scene-status', '이 컴퓨터에서 객체를 찾고 있습니다…');
            await image.decode();
            if (request.signal.aborted) return;
            const {naturalWidth: w, naturalHeight: h} = image;
            if (!w || Math.max(w, h) > 4096 || w * h > 3_000_000) throw new Error('Choose a still image up to 3 million pixels and 4096 pixels per side.');
            if (!file) {
                const response = await fetch('/bikepolo.jpg', {signal: request.signal});
                if (!response.ok) throw new Error('예제 사진을 불러오지 못했습니다.');
                file = new File([await response.blob()], 'bikepolo.jpg', {type: 'image/jpeg'});
            }
            const data = await fileData(file);
            if (request.signal.aborted) return;
            const body = await api('/objects', {method: 'POST', data: {image: data, review_candidates: true,
                high_detail: find('scene-detail').value === 'crowded'}, signal: request.signal});
            if (controller === request) draw(body);
        } catch (error) {
            if (controller === request) setStatus('scene-status', error.name === 'EncodingError' ?
                '이미지를 읽을 수 없습니다. PNG, JPEG 또는 WebP 파일을 선택해 주세요.' : error.message, 'error');
        } finally {
            if (controller === request) run.disabled = false;
        }
    }

    find('scene-review').addEventListener('change', () => { if (lastScene) draw(lastScene); });
    find('scene-detail').addEventListener('change', () => { if (file) analyze(false); });
    find('scene-show-all').addEventListener('change', event => {
        boxes.classList.toggle('selection-only', !event.target.checked);
    });
    image.addEventListener('click', event => {
        const bounds = image.getBoundingClientRect();
        const x = (event.clientX - bounds.left) * image.naturalWidth / bounds.width;
        const y = (event.clientY - bounds.top) * image.naturalHeight / bounds.height;
        const inside = objects.map((obj, index) => ({box: obj.box, index})).filter(({box}) =>
            box[0] <= x && x < box[2] && box[1] <= y && y < box[3]);
        if (!inside.length) return;
        const current = inside.findIndex(item => item.index === selected);
        const next = inside[(current + 1) % inside.length].index;
        select(next);
        list.children[next].scrollIntoView({block: 'nearest'});
    });
    input.addEventListener('change', () => { if (input.files.length) analyze(true); });
    run.addEventListener('click', () => analyze(Boolean(input.files.length)));
    search.addEventListener('click', () => {
        if (!file || selected === undefined) return;
        location.hash = 'search';
        useObject(file, objects[selected].box, objects[selected].label);
    });
    capabilities.then(body => {
        canSearch = body.image_modes.includes('region');
        find('scene-detail-control').hidden = !body.photo_high_detail;
        if (body.photo_detector) {
            input.disabled = false;
            run.disabled = false;
        } else setStatus('scene-status', '사진 분석 모델이 준비되지 않았습니다. 서버의 --photo-detector-dir 설정을 확인하세요.');
    }).catch(error => setStatus('scene-status', error.message, 'error'));
}

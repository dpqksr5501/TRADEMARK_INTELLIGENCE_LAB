export function parseBox(text, dimensions) {
        const values = text.split(',').map((part) => part.trim());
        if (values.length !== 4 || values.some((part) => !/^\d{1,4}$/.test(part))) {
            throw new Error('픽셀 좌표 네 개를 쉼표로 구분해 입력하세요.');
        }
        const [x0, y0, x1, y1] = values.map(Number);
        if (x0 >= x1 || y0 >= y1) throw new Error('두 번째 모서리는 첫 모서리보다 오른쪽 아래에 있어야 합니다.');
        if (x1 > (dimensions?.width ?? 4096) || y1 > (dimensions?.height ?? 4096)) {
            throw new Error('이미지 안에 있는 좌표를 입력하세요.');
        }
        return [x0, y0, x1, y1];
    }

export function setBox(element, box, {width, height}) {
        const [x0, y0, x1, y1] = box;
        element.style.left = `${x0 * 100 / width}%`;
        element.style.top = `${y0 * 100 / height}%`;
        element.style.width = `${(x1 - x0) * 100 / width}%`;
        element.style.height = `${(y1 - y0) * 100 / height}%`;
        element.hidden = false;
    }

export function startSearch({find, api, setStatus, bindForm, selectedFile, fileData, labelName}, capabilities) {
    function codePath(code) {
        return `/images/${encodeURIComponent(code)}`;
    }

    let searchController;
    let previewVersion = 0;
    let previewTrigger;
    let comparisonUrl;
    const matches = find('matches');

    function resetComparison() {
        find('comparison-query').hidden = true;
        find('comparison-image').removeAttribute('src');
        find('comparison-outline').hidden = true;
        find('preview-comparison').removeAttribute('data-comparing');
        if (comparisonUrl) URL.revokeObjectURL(comparisonUrl);
        comparisonUrl = undefined;
    }

    function hidePreview(restoreFocus = false) {
        previewVersion++;
        resetComparison();
        find('preview').hidden = true;
        find('preview-image').removeAttribute('src');
        find('preview-outline').hidden = true;
        find('preview-related').hidden = true;
        if (restoreFocus) previewTrigger?.focus();
        previewTrigger = undefined;
    }

    async function compareQuery(query, request) {
        if (!query) return;
        const image = find('comparison-image');
        const resolved = query.blob ? URL.createObjectURL(query.blob) : `/api/lab${codePath(query.code)}`;
        comparisonUrl = query.blob ? resolved : undefined;
        image.src = resolved;
        try {
            await image.decode();
            if (request !== previewVersion) return;
            setBox(find('comparison-outline'), query.roi, {width: image.naturalWidth, height: image.naturalHeight});
            find('comparison-query').hidden = false;
            find('preview-comparison').setAttribute('data-comparing', '');
        } catch {
            if (request === previewVersion) resetComparison();
        }
    }

    async function showPreview(result, trigger, query) {
        const request = ++previewVersion;
        resetComparison();
        previewTrigger = trigger;
        const preview = find('preview');
        const image = find('preview-image');
        const caption = find('preview-caption');
        const outline = find('preview-outline');
        const related = find('preview-related');
        const description = `${result.name} · ${result.code}`;
        find('preview-edit').href = '#editor?code=' + encodeURIComponent(result.code);
        caption.textContent = `${description} 불러오는 중…`;
        image.hidden = true;
        outline.hidden = true;
        related.hidden = true;
        preview.hidden = false;
        const version = result.version ? '?version=' + encodeURIComponent(result.version) : '';
        image.src = `/api/lab${codePath(result.code)}` + version;
        preview.focus();
        compareQuery(query, request);
        try {
            await image.decode();
            if (request !== previewVersion) return;
            image.hidden = false;
            caption.textContent = result.roi ? `${description} · 일치 영역 ${result.roi.join(', ')}` : description;
            const dimensions = {width: image.naturalWidth, height: image.naturalHeight};
            if (result.roi) setBox(outline, result.roi, dimensions);
            if (result.related) {
                setBox(related, result.related.roi, dimensions);
                caption.textContent += ` · 두 번째 영역 ${result.related.roi.join(', ')}`;
            }
        } catch {
            if (request === previewVersion) caption.textContent = `${description} 이미지를 불러올 수 없습니다. 다시 검색하면 최신 정보를 확인할 수 있습니다.`;
        }
    }

    function resultDetail(result, mode) {
        if (mode === 'component') {
            const first = `영역 ${result.instance} · ${labelName(result.label)}`;
            return result.related
                ? `${first} / 영역 ${result.related.instance} · ${labelName(result.related.label)}` : first;
        }
        if (mode === 'hash') {
            const labels = {'exact-file': '동일한 파일', 'same-pixels': '동일한 픽셀'};
            return `${labels[result.match] || 'Perceptual hash'} · distance ${result.distance}`;
        }
        if (!mode && result.match === 'exact') return '이름 일치';
        if (!mode && result.match === 'alias') return `등록된 다른 표기 일치 · ${result.matched_alias}`;
        if (!mode && result.match === 'alias-latin-fold') return `부호를 제외한 다른 표기 일치 · ${result.matched_alias}`;
        if (!mode && result.match === 'latin-fold') return '라틴 문자 부호를 제외하면 일치';
        if (!mode && result.match === 'contains') return '이름에 검색어 포함';
        if (mode === 'wordmark') return `문자·도형 유사도 · ${result.score.toFixed(3)}`;
        if (mode === 'region' && result.component) return `${result.component} · Visual similarity ${result.score.toFixed(3)}`;
        return `${mode ? '시각 유사도' : '이름 유사도'} · ${result.score.toFixed(3)}`;
    }

    function renderMatches(body, query) {
        const rows = body.results.map((result) => {
            const row = document.createElement('li');
            const content = document.createElement('div');
            content.className = 'match-content';
            const description = document.createElement('div');
            description.className = 'match-description';
            const title = document.createElement('p');
            title.className = 'match-name';
            title.textContent = result.name;
            const code = document.createElement('p');
            code.className = 'match-code';
            code.textContent = result.code;
            const score = document.createElement('p');
            score.className = 'match-score';
            score.textContent = resultDetail(result, body.mode);
            description.append(title, code, score);
            if (body.mode) {
                const thumbnail = document.createElement('img');
                thumbnail.src = `/api/lab/thumbnails/${encodeURIComponent(result.code)}`;
                thumbnail.alt = '';
                thumbnail.loading = 'lazy';
                thumbnail.addEventListener('error', () => { thumbnail.hidden = true; }, {once: true});
                content.append(thumbnail);
            }
            content.append(description);
            if (body.mode) {
                const button = document.createElement('button');
                button.type = 'button';
                button.className = 'secondary';
                button.textContent = '미리보기';
                const suffix = result.instance ? `, region ${result.instance}` : '';
                button.setAttribute('aria-label', `미리보기 ${result.name}${suffix}`);
                button.addEventListener('click', () => showPreview(result, button, query));
                content.append(button);
            }
            row.append(content);
            return row;
        });
        matches.replaceChildren(...rows);
        matches.hidden = rows.length === 0;
        if (!rows.length) {
            setStatus('search-status', '검색 결과가 없습니다. 이름을 줄이거나 다른 영역을 선택하세요.');
            return;
        }
        const count = `결과 ${rows.length}건`;
        if (body.mode === 'wordmark') {
            const words = body.words.map((word) => word.text).join(' · ');
            setStatus('search-status', `${count} · ${words ? '판독 문자 · ' + words : '판독 문자 없음 · 도형으로 정렬'}`);
            return;
        }
        const inference = {0: '저장된 벡터 사용', 1: 'CPU 추론 1회'}[body.query_inferences];
        setStatus('search-status', inference && body.mode !== 'hash' ? `${count} · ${inference}` : count);
    }

    function resetResults() {
        matches.replaceChildren();
        matches.hidden = true;
        hidePreview();
    }

    async function runSearch(label, execute) {
        searchController?.abort();
        const controller = new AbortController();
        searchController = controller;
        find('library').hidden = true;
        resetResults();
        find('result-context').textContent = label;
        setStatus('search-status', '검색 중…');
        try {
            const {body, query} = await execute(controller.signal);
            if (searchController === controller) renderMatches(body, query);
        } catch (error) {
            if (searchController === controller && error.name !== 'AbortError') {
                setStatus('search-status', error.message, 'error');
            }
        } finally {
            if (searchController === controller) searchController = undefined;
        }
    }

    function chooseSearch(mode) {
        if (find(`tab-${mode}`).getAttribute('aria-pressed') === 'true') return;
        searchController?.abort();
        searchController = undefined;
        for (const type of ['name', 'image', 'component']) {
            find(`tab-${type}`).setAttribute('aria-pressed', String(mode === type));
            find(`${type}-search`).hidden = mode !== type;
        }
        find('result-context').textContent = '';
        resetResults();
        const prompts = {name: '검색할 상표 이름을 입력하세요.', image: '이미지를 선택한 뒤 비교 방법을 고르세요.',
            component: '저장된 도형 이름을 입력하면 해당 위치를 찾습니다.'};
        setStatus('search-status', prompts[mode]);
        find('library').hidden = !find('library-items').childElementCount;
    }

    find('close-preview').addEventListener('click', () => hidePreview(true));
    for (const type of ['name', 'image', 'component']) {
        find(`tab-${type}`).addEventListener('click', () => chooseSearch(type));
        find(`tab-${type}`).disabled = false;
    }
    bindForm('component-search', () => {
        const query = find('component-query').value.trim();
        const paired = find('component-pair').open;
        const partner = paired ? find('component-with').value.trim() : '';
        const relation = paired ? find('component-relation').value : 'any';
        runSearch(partner ? `${query} · ${partner}` : query, async signal => {
            if (relation !== 'any' && !partner) throw new Error('두 번째 구성요소 이름을 입력하세요.');
            const params = new URLSearchParams({q: query});
            if (partner) {
                params.set('with_component', partner);
                params.set('relation', relation);
            }
            return {body: await api(`/search/components?${params}`, {signal})};
        });
    });
    bindForm('name-search', () => {
        const query = find('name-query').value.trim();
        runSearch(query, async (signal) => {
            if (!query) throw new Error('상표 이름을 입력하세요.');
            return {body: await api(`/search/name?q=${encodeURIComponent(query)}`, {signal})};
        });
    });

    const picker = {source: 'upload', version: 0, suggestion: 0};
    let imageModes = [];
    const queryImage = find('query-image');
    const coordinates = find('image-roi');

    function clearRegion() {
        picker.context = undefined;
        coordinates.value = '';
        coordinates.removeAttribute('aria-invalid');
        find('query-outline').hidden = true;
        find('query-point').hidden = true;
        picker.first = undefined;
    }

    function resetSource() {
        picker.version++;
        picker.suggestion++;
        if (picker.url) URL.revokeObjectURL(picker.url);
        picker.url = undefined;
        picker.blob = undefined;
        picker.pixels = undefined;
        picker.dimensions = undefined;
        queryImage.removeAttribute('src');
        find('query-stage').hidden = true;
        find('load-image').disabled = false;
        find('suggest-regions').disabled = false;
        find('detect-objects').disabled = false;
        find('suggested').replaceChildren();
        find('suggested').hidden = true;
        setStatus('image-source-status', '');
        setStatus('region-status', '');
        clearRegion();
        return picker.version;
    }

    function renderBox() {
        find('query-outline').hidden = true;
        coordinates.removeAttribute('aria-invalid');
        if (!coordinates.value) return;
        try {
            const box = parseBox(coordinates.value, picker.dimensions);
            if (picker.dimensions) setBox(find('query-outline'), box, picker.dimensions);
        } catch {
            coordinates.setAttribute('aria-invalid', 'true');
        }
    }

    async function showQueryImage(blob, version) {
        if (version !== picker.version) return;
        const url = URL.createObjectURL(blob);
        try {
            const loaded = new Image();
            loaded.src = url;
            await loaded.decode();
            if (version !== picker.version) return;
            const width = loaded.naturalWidth;
            const height = loaded.naturalHeight;
            if (Math.max(width, height) > 4096 || width * height > 3_000_000) {
                throw new Error('한 변 4096픽셀, 총 300만 픽셀 이하인 이미지를 사용할 수 있습니다.');
            }
            picker.url = url;
            picker.blob = blob;
            picker.dimensions = {width, height};
            queryImage.src = url;
            find('query-stage').hidden = false;
            setStatus('image-source-status', `${width} × ${height} px`);
            renderBox();
        } catch (error) {
            if (error.name === 'EncodingError') throw new Error('이미지를 열 수 없습니다. PNG, JPEG 또는 WebP 파일을 선택해 주세요.');
            throw error;
        } finally {
            if (picker.url !== url) URL.revokeObjectURL(url);
        }
    }

    function updateImageMode() {
        const region = find('image-mode').value === 'region';
        coordinates.disabled = !region;
        find('region-controls').hidden = !region;
        queryImage.toggleAttribute('data-selecting', region);
        find('query-outline').hidden = true;
        find('query-point').hidden = true;
        picker.first = undefined;
        if (region) renderBox();
    }

    document.querySelectorAll('input[name="image-source"]').forEach((input) => input.addEventListener('change', () => {
        if (!input.checked) return;
        picker.source = input.value;
        resetSource();
        const upload = picker.source === 'upload';
        find('upload-source').hidden = !upload;
        find('indexed-source').hidden = upload;
        find('image-file').disabled = !upload;
        find('image-code').disabled = upload;
        if (upload && find('image-file').files.length) showUpload();
    }));

    async function showUpload() {
        const version = resetSource();
        if (!find('image-file').files.length) return;
        try {
            await showQueryImage(selectedFile('image-file'), version);
        } catch (error) {
            if (picker.version === version) setStatus('image-source-status', error.message, 'error');
        }
    }

    find('image-file').addEventListener('change', showUpload);
    find('image-code').addEventListener('input', resetSource);
    find('load-image').addEventListener('click', async () => {
        if (!find('image-code').reportValidity()) return;
        const code = find('image-code').value.trim();
        const version = resetSource();
        find('load-image').disabled = true;
        setStatus('image-source-status', '이미지 불러오는 중…');
        try {
            const loaded = await api(codePath(code), {image: true});
            await showQueryImage(loaded.blob, version);
            if (version === picker.version) picker.pixels = loaded.pixels;
        } catch (error) {
            if (picker.version === version) setStatus('image-source-status', error.message, 'error');
        } finally {
            if (picker.version === version) find('load-image').disabled = false;
        }
    });
    find('image-mode').addEventListener('change', updateImageMode);
    coordinates.addEventListener('input', () => {
        picker.context = undefined;
        find('query-point').hidden = true;
        picker.first = undefined;
        setStatus('region-status', '');
        renderBox();
    });

    find('clear-region').addEventListener('click', () => {
        clearRegion();
        setStatus('region-status', '');
        coordinates.focus();
    });

    function acceptRegion(box, label) {
        picker.context = label === 'car' ? 'car' : undefined;
        picker.first = undefined;
        find('query-point').hidden = true;
        coordinates.value = box.join(', ');
        renderBox();
        const context = picker.context ? ' · 유사도가 낮으면 주변까지 검색' : '';
        setStatus('region-status', `선택 영역 · ${box[2] - box[0]} × ${box[3] - box[1]} px${context}`);
    }

    queryImage.addEventListener('click', (event) => {
        if (coordinates.disabled || !picker.dimensions) return;
        const {width, height} = picker.dimensions;
        const bounds = queryImage.getBoundingClientRect();
        const x = Math.max(0, Math.min(width, Math.round((event.clientX - bounds.left) * width / bounds.width)));
        const y = Math.max(0, Math.min(height, Math.round((event.clientY - bounds.top) * height / bounds.height)));
        if (!picker.first) {
            clearRegion();
            picker.first = {x, y};
            const point = find('query-point');
            point.style.left = `${x * 100 / width}%`;
            point.style.top = `${y * 100 / height}%`;
            point.hidden = false;
            setStatus('region-status', '반대쪽 모서리를 선택하세요.');
            return;
        }
        const first = picker.first;
        if (first.x === x || first.y === y) {
            setStatus('region-status', '영역의 가로와 세로 길이가 모두 1픽셀 이상이어야 합니다.', 'error');
            return;
        }
        acceptRegion([Math.min(first.x, x), Math.min(first.y, y), Math.max(first.x, x), Math.max(first.y, y)]);
    });

    async function suggest(strategy) {
        const version = picker.version;
        const suggestion = ++picker.suggestion;
        const current = () => picker.version === version && picker.suggestion === suggestion;
        const controls = [find('suggest-regions'), find('detect-objects')];
        const list = find('suggested');
        controls.forEach((button) => { button.disabled = true; });
        list.hidden = true;
        const detect = strategy === 'objects';
        setStatus('region-status', detect ? '이 컴퓨터에서 객체를 찾고 있습니다…' : '영역을 찾고 있습니다…');
        try {
            const file = picker.blob || (picker.source === 'upload' ? selectedFile('image-file') : null);
            if (!file) throw new Error('등록 이미지를 불러온 후 영역을 추천받을 수 있습니다.');
            const body = await api('/regions', {method: 'POST', data: {image: await fileData(file), strategy}});
            if (!current()) return;
            list.replaceChildren();
            if (!body.regions.length) {
                setStatus('region-status', detect ? '인식된 객체가 없습니다. 영역을 직접 지정할 수 있습니다.'
                    : '추천 영역이 없습니다. 영역을 직접 지정할 수 있습니다.');
                return;
            }
            body.regions.forEach((box, index) => {
                const option = document.createElement('button');
                option.type = 'button';
                option.className = 'secondary';
                const object = body.objects?.[index];
                const name = object ? `${labelName(object.label)} · ${index + 1}` : `영역 ${index + 1}`;
                option.textContent = name;
                option.setAttribute('aria-label', `${name}, 가로 ${box[2] - box[0]}픽셀, 세로 ${box[3] - box[1]}픽셀`);
                option.addEventListener('click', () => acceptRegion(box, object?.label));
                list.append(option);
            });
            list.hidden = false;
            setStatus('region-status', `${detect ? '객체' : '추천 영역'} ${body.regions.length}개`);
        } catch (error) {
            if (current()) setStatus('region-status', error.message, 'error');
        } finally {
            if (current()) controls.forEach((button) => { button.disabled = false; });
        }
    }

    find('suggest-regions').addEventListener('click', () => suggest('contrast'));
    find('detect-objects').addEventListener('click', () => suggest('objects'));

    bindForm('image-search', () => {
        const mode = find('image-mode').value;
        if (!imageModes.includes(mode)) return;
        const useCode = picker.source === 'code';
        const code = find('image-code').value.trim();
        const fileName = find('image-file').files[0]?.name ?? '';
        runSearch(useCode ? code.toUpperCase() : fileName, async (signal) => {
            let roi;
            if (mode === 'region') {
                try {
                    roi = parseBox(coordinates.value, picker.dimensions);
                    setStatus('region-status', '');
                } catch (error) {
                    coordinates.setAttribute('aria-invalid', 'true');
                    setStatus('region-status', error.message, 'error');
                    coordinates.focus();
                    throw error;
                }
            }
            const file = useCode ? undefined : selectedFile('image-file');
            const query = roi ? {roi, code, blob: file ?? picker.blob} : undefined;
            const context = roi && picker.context;
            const source = useCode ? {code, expected_pixels: picker.pixels} : {image: await fileData(file)};
            const body = await api('/search/image', {method: 'POST', data: {mode, ...source, roi, roi_context: context}, signal});
            if (query && body.search_roi) query.roi = body.search_roi;
            return {body, query};
        });
    });

    capabilities.then((body) => {
        imageModes = body.image_modes;
        setStatus('capabilities', body.model ? 'DINOv2-S · CPU' : '이름·파일 검색 가능');
        const mode = find('image-mode');
        for (const option of mode.options) option.disabled = !imageModes.includes(option.value);
        mode.disabled = imageModes.length === 1;
        mode.value = imageModes.includes('global') ? 'global' : 'hash';
        const canDetect = Boolean(body.photo_detector) && imageModes.includes('region');
        find('detect-objects').hidden = !canDetect;
        find('photo-guide').hidden = !canDetect;
        find('image-submit').disabled = false;
    }).catch((error) => setStatus('capabilities', error.message, 'error'));

    function useObject(file, box, label) {
        chooseSearch('image');
        document.querySelector('input[name="image-source"][value="upload"]').click();
        const transfer = new DataTransfer();
        transfer.items.add(file);
        find('image-file').files = transfer.files;
        find('image-mode').value = 'region';
        updateImageMode();
        const ready = showUpload();
        // The source version increments synchronously before the decode.
        const version = picker.version;
        ready.then(() => {
            if (version !== picker.version || !picker.dimensions) return;
            acceptRegion(box, label);
            find('image-search').requestSubmit();
        });
    }

    async function loadLibrary() {
        const items = find('library-items');
        const {items: records} = await api('/library');
        const rows = records.map(({code, name}) => {
            const row = document.createElement('tr');
            row.insertCell().textContent = code;
            row.insertCell().textContent = name;
            const link = document.createElement('a');
            link.href = '#editor?code=' + encodeURIComponent(code);
            link.textContent = '편집';
            link.setAttribute('aria-label', name + ' 편집');
            row.insertCell().append(link);
            return row;
        });
        find('desk-records').replaceChildren(...rows);
        find('desk-table').hidden = !rows.length;
        setStatus('desk-library-status', rows.length ? '' : '색인된 상표가 없습니다.');
        items.replaceChildren(...records.map(({code, name}) => {
            const button = document.createElement('button');
            button.type = 'button';
            button.className = 'library-mark';
            button.setAttribute('aria-label', `${name} 이미지로 검색`);
            const icon = document.createElement('img');
            icon.src = `/api/lab/thumbnails/${encodeURIComponent(code)}`;
            icon.alt = '';
            icon.loading = 'lazy';
            const title = document.createElement('strong');
            title.textContent = name;
            const key = document.createElement('small');
            key.textContent = code;
            button.append(icon, title, key);
            button.addEventListener('click', () => {
                chooseSearch('image');
                document.querySelector('input[name="image-source"][value="code"]').click();
                resetSource();
                find('image-code').value = code;
                find('image-mode').value = imageModes.includes('global') ? 'global' : 'hash';
                updateImageMode();
                find('image-search').requestSubmit();
            });
            return button;
        }));
        find('library').hidden = !records.length || Boolean(find('result-context').textContent);
    }
    function useComponent(name) {
        chooseSearch('component');
        find('component-query').value = name;
        find('component-search').requestSubmit();
    }
    bindForm('home-name-form', () => {
        location.hash = 'search';
        chooseSearch('name');
        find('name-query').value = find('home-name').value.trim();
        find('name-search').requestSubmit();
    });
    return {useObject, useComponent, loadLibrary};
}

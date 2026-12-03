import {parseBox, setBox} from './lab-search.js';

export function startEditor({find, api, setStatus, bindForm, selectedFile, fileData, labelName}, saved, capabilities) {
    const fields = find('editor-fields');
    const image = find('editor-image');
    const regions = find('editor-regions');
    const coordinates = find('editor-roi');
    const status = (text, tone) => setStatus('index-status', text, tone);
    let record, sourceUrl, selected = -1, first, dirty = false, busy = false;
    let candidates = [];
    const nameInput = find('editor-label');
    const candidate = find('editor-candidate');

    function clearCandidates() {
        candidates = [];
        candidate.replaceChildren();
        find('editor-proposal').hidden = true;
        find('editor-candidate-field').hidden = find('editor-accept').hidden = true;
    }

    function render() {
        regions.replaceChildren();
        const overlays = find('editor-boxes');
        overlays.replaceChildren();
        const boxes = record?.regions ?? [];
        for (const [index, box] of boxes.entries()) {
            const outline = document.createElement('span');
            outline.className = 'object-box' + (index === selected ? ' selected' : '');
            const number = document.createElement('b');
            number.textContent = index + 1;
            outline.append(number);
            setBox(outline, box, record.dimensions);
            overlays.append(outline);
            const row = document.createElement('li');
            const select = document.createElement('button');
            select.type = 'button';
            select.className = 'region-chip';
            select.textContent = record.labels[index] ? `${index + 1} · ${record.labels[index]}` : `영역 ${index + 1}`;
            select.setAttribute('aria-pressed', String(index === selected));
            select.addEventListener('click', () => {
                selected = index;
                coordinates.value = box.join(', ');
                render();
                regions.children[index].firstChild.focus();
            });
            row.append(select);
            regions.append(row);
        }
        find('editor-remove').disabled = find('editor-update').disabled = selected < 0;
        nameInput.disabled = selected < 0;
        nameInput.value = record?.labels[selected] ?? '';
        find('editor-suggest').disabled = !record?.dimensions;
        find('editor-save').disabled = !dirty || !record?.dimensions;
    }

    function lock(value) {
        busy = value;
        fields.disabled = value || !record;
        find('editor-load').disabled = value;
        find('index-code').disabled = value;
    }

    async function preview(blob) {
        const url = URL.createObjectURL(blob);
        const loaded = new Image();
        try {
            loaded.src = url;
            await loaded.decode();
            if (Math.max(loaded.naturalWidth, loaded.naturalHeight) > 4096 || loaded.naturalWidth * loaded.naturalHeight > 3_000_000) {
                throw new Error('한 변 4096픽셀, 총 300만 픽셀 이하 이미지를 선택하세요.');
            }
        } catch (error) {
            URL.revokeObjectURL(url);
            throw error;
        }
        if (sourceUrl) URL.revokeObjectURL(sourceUrl);
        sourceUrl = url;
        image.src = url;
        const frame = find('editor-frame');
        frame.style.setProperty('--fit-width', Math.min(740, 420 * loaded.naturalWidth / loaded.naturalHeight) + 'px');
        frame.style.setProperty('--native-width', loaded.naturalWidth + 'px');
        find('editor-scale').disabled = false;
        find('editor-empty').hidden = true;
        find('editor-frame').hidden = false;
        return {width: loaded.naturalWidth, height: loaded.naturalHeight};
    }

    function resetSelection() {
        first = undefined;
        selected = -1;
        coordinates.value = '';
        find('editor-point').hidden = true;
    }
    find('editor-scale').addEventListener('change', event => {
        find('editor-frame').classList.toggle('native-scale', event.target.value === 'native');
    });

    bindForm('editor-open', async () => {
        if (busy) return;
        if (dirty && !window.confirm('저장하지 않은 변경 사항을 버리고 상표를 불러올까요?')) {
            find('index-code').value = record.code;
            return;
        }
        lock(true);
        const code = find('index-code').value.trim().toUpperCase();
        status('상표 불러오는 중…');
        try {
            const path = '/images/' + encodeURIComponent(code);
            const metadata = await api(path + '/metadata');
            const next = {code, path, version: metadata.version, pixels: metadata.pixel_sha,
                regions: metadata.regions, labels: metadata.region_labels ?? []};
            if (metadata.version !== 'new') {
                const result = await api(path, {image: true});
                if (result.pixels !== metadata.pixel_sha) throw new Error('불러오는 동안 이미지가 변경되었습니다. 상표를 다시 열어 주세요.');
                next.dimensions = await preview(result.blob);
            } else {
                if (sourceUrl) URL.revokeObjectURL(sourceUrl);
                sourceUrl = undefined;
                image.removeAttribute('src');
                find('editor-scale').disabled = true;
                find('editor-frame').hidden = true;
                find('editor-empty').textContent = '이미지 속성에서 파일을 선택하세요.';
                find('editor-empty').hidden = false;
            }
            record = next;
            clearCandidates();
            dirty = false;
            find('index-file').value = '';
            resetSelection();
            render();
            find('editor-current').textContent = code + (next.dimensions ? ` · ${next.dimensions.width} × ${next.dimensions.height} px` : '');
            status(metadata.version === 'new' ? '첫 이미지를 등록할 수 있습니다.' : '현재 버전을 불러왔습니다.');
        } catch (error) {
            status(error.message, 'error');
            if (record) find('index-code').value = record.code;
        } finally {
            lock(false);
        }
    });

    find('index-file').addEventListener('change', async () => {
        if (!record || busy || !find('index-file').files.length) return;
        lock(true);
        try {
            const file = selectedFile('index-file');
            record.dimensions = await preview(file);
            record.file = file;
            record.regions = [];
            record.labels = [];
            clearCandidates();
            resetSelection();
            dirty = true;
            render();
            find('editor-current').textContent = `${record.code} · ${record.dimensions.width} × ${record.dimensions.height} px`;
            status('교체할 이미지를 준비했습니다. 영역을 확인하고 저장하세요.');
        } catch (error) {
            status(error.message, 'error');
        } finally {
            lock(false);
        }
    });

    nameInput.addEventListener('input', () => {
        if (selected < 0) return;
        record.labels[selected] = nameInput.value;
        dirty = true;
        regions.children[selected].firstChild.textContent = nameInput.value ?
            `${selected + 1} · ${nameInput.value}` : `영역 ${selected + 1}`;
        find('editor-save').disabled = false;
        status('저장되지 않은 변경이 있습니다.');
    });
    capabilities.then(body => { find('editor-suggest').hidden = !body.photo_detector; }).catch(() => {});
    async function suggest(path) {
        if (busy || !record?.dimensions) return;
        lock(true);
        clearCandidates();
        status('구성요소 후보를 찾는 중…');
        try {
            const data = record.file ? {image: await fileData(record.file)} : {code: record.code, expected_pixels: record.pixels};
            const result = await api(path, {method: 'POST', data});
            candidates = result.objects.filter(item => !record.regions.some(box => String(box) === String(item.box)));
            for (const [i, item] of candidates.entries()) {
                const score = item.score === undefined ? '' : ` · ${Math.round(item.score * 100)}%`;
                candidate.add(new Option(`${item.id} · ${labelName(item.label)}${score}`, String(i)));
            }
            find('editor-candidate-field').hidden = find('editor-accept').hidden = !candidates.length;
            if (candidates.length) {
                candidate.dispatchEvent(new Event('change'));
                status('윤곽을 확인한 뒤 선택한 후보를 추가하세요.');
            } else status('새 후보를 찾지 못했습니다. 직접 영역을 그리고 이름을 입력할 수 있습니다.');
        } catch (error) { status(error.message, 'error'); }
        finally { lock(false); }
    }
    find('editor-shapes').addEventListener('click', () => suggest('/shapes'));
    find('editor-suggest').addEventListener('click', () => suggest('/objects'));
    candidate.addEventListener('change', () => {
        const item = candidates[Number(candidate.value)];
        if (item) setBox(find('editor-proposal'), item.box, record.dimensions);
    });
    find('editor-accept').addEventListener('click', () => {
        const item = candidates[Number(candidate.value)];
        if (!item) return;
        coordinates.value = item.box.join(', ');
        if (changeBox(false, labelName(item.label))) {
            candidates.splice(candidate.selectedIndex, 1);
            candidate.remove(candidate.selectedIndex);
            Array.from(candidate.options).forEach((option, i) => { option.value = i; });
            if (candidates.length) candidate.dispatchEvent(new Event('change'));
            else clearCandidates();
        }
    });

    function changeBox(update, label = '') {
        try {
            if (!record?.dimensions) throw new Error('이미지를 먼저 선택하세요.');
            const box = parseBox(coordinates.value, record.dimensions);
            if (!update && record.regions.length >= 12) throw new Error('Each record can store up to 12 search regions.');
            if (record.regions.some((other, i) => (!update || i !== selected) && String(other) === String(box))) {
                throw new Error('이미 추가한 영역입니다.');
            }
            if (update) record.regions[selected] = box;
            else { record.regions.push(box); record.labels.push(label); selected = record.regions.length - 1; }
            dirty = true;
            render();
            status('저장되지 않은 변경이 있습니다.');
            return true;
        } catch (error) { status(error.message, 'error'); }
    }
    find('editor-add').addEventListener('click', () => changeBox(false));
    find('editor-update').addEventListener('click', () => changeBox(true));
    find('editor-remove').addEventListener('click', () => {
        record.regions.splice(selected, 1);
        record.labels.splice(selected, 1);
        resetSelection();
        dirty = true;
        render();
        status('영역을 삭제했습니다. 저장하면 반영됩니다.');
        coordinates.focus();
    });
    image.addEventListener('click', event => {
        if (!record?.dimensions || busy) return;
        const {width, height} = record.dimensions;
        const bounds = image.getBoundingClientRect();
        const x = Math.max(0, Math.min(width, Math.round((event.clientX - bounds.left) * width / bounds.width)));
        const y = Math.max(0, Math.min(height, Math.round((event.clientY - bounds.top) * height / bounds.height)));
        if (!first) {
            first = [x, y];
            const dot = find('editor-point');
            dot.style.left = x * 100 / width + '%';
            dot.style.top = y * 100 / height + '%';
            dot.hidden = false;
            status('반대쪽 모서리를 선택하세요.');
        } else {
            coordinates.value = [Math.min(first[0], x), Math.min(first[1], y), Math.max(first[0], x), Math.max(first[1], y)].join(', ');
            first = undefined;
            find('editor-point').hidden = true;
            changeBox(false);
        }
    });
    bindForm('index-form', async () => {
        if (busy || !record || !dirty) return;
        lock(true);
        status('이미지와 영역을 저장하는 중…');
        try {
            const data = {version: record.version, regions: record.regions, region_labels: record.labels};
            const result = record.file ? await api(record.path, {method: 'PUT',
                data: {...data, image: await fileData(record.file), auto_regions: false}})
                : await api(record.path + '/regions', {method: 'PATCH', data});
            record.version = result.version;
            record.pixels = result.pixel_sha;
            record.file = undefined;
            find('index-file').value = '';
            dirty = false;
            render();
            saved();
            status(`${record.code} 저장 완료 · 영역 ${result.indexed_regions}개`);
        } catch (error) { status(error.message, 'error'); }
        finally { lock(false); }
    });
}

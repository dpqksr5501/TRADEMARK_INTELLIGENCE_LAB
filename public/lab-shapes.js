import {setBox} from './lab-search.js';

export function startShapes({find, api, setStatus, fileData, selectedFile, labelName}, capabilities, search) {
    const preview = find('shape-image');
    const overlay = find('shape-mask');
    const list = find('shape-list');
    let file, fileUrl, maskUrl, selected, controller, searchReady = false;
    capabilities.then(body => { searchReady = body.image_modes.includes('region'); find('shape-find').hidden = !selected || !searchReady; }).catch(() => {});
    function reset() {
        list.replaceChildren();
        selected = undefined;
        overlay.hidden = true;
        overlay.removeAttribute('src');
        if (maskUrl) URL.revokeObjectURL(maskUrl);
        maskUrl = undefined;
        find('shape-find').hidden = true;
        find('shape-name-search').hidden = true;
    }
    function choose(item, size, button) {
        selected = item;
        for (const child of list.querySelectorAll('button')) child.setAttribute('aria-pressed', String(child === button));
        if (maskUrl) URL.revokeObjectURL(maskUrl);
        const bytes = Uint8Array.from(atob(item.mask_png), c => c.charCodeAt(0));
        maskUrl = URL.createObjectURL(new Blob([bytes], {type: 'image/png'}));
        overlay.src = maskUrl;
        setBox(overlay, item.box, {width: size[0], height: size[1]});
        find('shape-find').hidden = !searchReady;
        find('shape-name-search').hidden = false;
        find('shape-name-search').textContent = `‘${labelName(item.label)}’ 이름으로 검색`;
    }
    async function analyze(source) {
        controller?.abort();
        const request = new AbortController();
        controller = request;
        const signal = request.signal;
        reset();
        find('shape-run').disabled = true;
        setStatus('shape-status', '도형의 윤곽을 비교하고 있습니다…');
        try {
            if (source === 'sample' || (!source && !file)) {
                const response = await fetch('/mono-demo.png', {signal});
                if (!response.ok) throw new Error('예제 이미지를 열 수 없습니다.');
                const blob = await response.blob();
                if (signal.aborted) return;
                file = new File([blob], '예제 도안.png', {type: 'image/png'});
            } else if (source) {
                file = selectedFile(source);
            }
            if (fileUrl) URL.revokeObjectURL(fileUrl);
            fileUrl = URL.createObjectURL(file);
            preview.src = fileUrl;
            find('shape-filename').textContent = file.name;
            await preview.decode();
            if (signal.aborted) return;
            if (Math.max(preview.naturalWidth, preview.naturalHeight) > 4096 || preview.naturalWidth * preview.naturalHeight > 3000000) {
                throw new Error('한 변 4096픽셀, 총 300만 픽셀 이하의 도안을 선택해 주세요.');
            }
            const image = await fileData(file);
            if (signal.aborted) return;
            const body = await api('/shapes', {method: 'POST', data: {image}, signal});
            if (signal.aborted) return;
            for (const item of body.objects) {
                const li = document.createElement('li');
                const button = document.createElement('button');
                button.type = 'button';
                button.className = 'object-row';
                const number = document.createElement('span');
                number.className = 'object-number';
                number.textContent = item.id;
                button.append(number, document.createTextNode(labelName(item.label)));
                button.addEventListener('click', () => choose(item, body.size, button));
                li.append(button);
                list.append(li);
            }
            if (body.objects.length) {
                choose(body.objects[0], body.size, list.firstChild.firstChild);
                setStatus('shape-status', `후보 ${body.objects.length}개를 찾았습니다. 이름을 누르면 겹친 부분까지 추정한 윤곽이 표시됩니다.`);
            } else setStatus('shape-status', '기본 도형과 충분히 일치하는 윤곽을 찾지 못했습니다. 다른 도안을 열거나 편집에서 직접 영역을 지정해 주세요.');
        } catch (error) {
            if (!signal.aborted) setStatus('shape-status', error.name === 'EncodingError' ? '이미지를 열 수 없습니다. PNG, JPEG 또는 WebP를 선택해 주세요.' : error.message, 'error');
        } finally {
            if (controller === request) find('shape-run').disabled = false;
        }
    }
    for (const id of ['launch-file', 'shape-file']) find(id).addEventListener('change', () => {
        if (!find(id).files.length) return;
        location.hash = 'shapes';
        analyze(id);
    });
    for (const id of ['launch-sample', 'shape-sample']) find(id).addEventListener('click', () => {
        location.hash = 'shapes';
        analyze('sample');
    });
    find('shape-run').addEventListener('click', () => analyze());
    find('shape-find').addEventListener('click', () => {
        if (!selected) return;
        location.hash = 'search';
        search.useObject(file, selected.box);
    });
    find('shape-name-search').addEventListener('click', () => {
        if (!selected) return;
        location.hash = 'search';
        search.useComponent(labelName(selected.label));
    });
}

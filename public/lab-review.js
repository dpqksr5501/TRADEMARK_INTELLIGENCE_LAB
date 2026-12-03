export function startReview({find, api, setStatus, bindForm}) {
    let state;
    let nextRoom;
    let signedOut = false;
    let active = true;
    const fields = find('review-fields');
    const note = find('review-note');
    const status = find('review-state');
    const cursors = new Map();

    function setPresence(text, connected = false) {
        setStatus('room-status', text);
        find('room-status').dataset.connected = String(connected);
    }

    function controls(current) {
        fields.disabled = !current.ready || signedOut;
        find('save-review').disabled = current.saving || current.reloading;
        find('reload-review').disabled = current.saving || current.reloading;
        find('review-conflict').hidden = !current.remote || current.saving;
        if (current.remote) {
            find('conflict-text').textContent = `다른 검토자가 버전 ${current.remote.revision}을 저장했습니다. 최신 버전을 불러오거나 현재 초안을 유지할 수 있습니다.`;
        }
    }

    function useReview(current, review) {
        current.revision = review.revision;
        current.remote = undefined;
        current.dirty = false;
        find('review-discard').hidden = true;
        status.value = review.status;
        note.value = review.note;
        setStatus('review-status', `버전 ${current.revision}`);
        controls(current);
    }

    function receiveReview(current, review) {
        current.ready = true;
        if (review.revision < current.revision) return;
        if (!current.dirty) {
            useReview(current, review);
            return;
        }
        if (review.revision > current.revision && (!current.remote || review.revision >= current.remote.revision)) {
            current.remote = review;
            if (!current.saving) setStatus('review-status', '다른 참여자가 내용을 수정했습니다. 내 초안은 보관되어 있습니다.');
        }
        controls(current);
    }

    function clearCursors() {
        for (const element of cursors.values()) element.remove();
        cursors.clear();
    }

    function connect(current) {
        if (!active || signedOut || current !== state) return;
        const protocol = location.protocol === 'https:' ? 'wss:' : 'ws:';
        const socket = new WebSocket(`${protocol}//${location.host}/api/lab/ws/${encodeURIComponent(current.name)}`);
        current.socket = socket;
        socket.addEventListener('message', ({data}) => {
            if (current !== state || current.socket !== socket || signedOut) return;
            const message = JSON.parse(data);
            if (message.type === 'snapshot') current.attempt = 0;
            if (message.type === 'snapshot' || message.type === 'review') receiveReview(current, message.review);
            if (message.type === 'presence') {
                setPresence(`${message.members.length}명 접속 · ${current.name}`, true);
                const active = new Set(message.members.map((member) => member.id));
                for (const [id, element] of cursors) {
                    if (!active.has(id)) {
                        element.remove();
                        cursors.delete(id);
                    }
                }
            }
            if (message.type === 'cursor') {
                if (!cursors.has(message.id)) {
                    const dot = document.createElement('b');
                    dot.className = 'peer-cursor';
                    dot.dataset.peer = message.id;
                    dot.setAttribute('aria-hidden', 'true');
                    find('review-surface').append(dot);
                    cursors.set(message.id, dot);
                }
                const dot = cursors.get(message.id);
                dot.style.left = `${message.x * 100}%`;
                dot.style.top = `${message.y * 100}%`;
            }
        });
        socket.addEventListener('close', () => {
            if (current !== state || current.socket !== socket || !active || signedOut) return;
            clearCursors();
            setPresence('연결이 끊겨 다시 연결하는 중…');
            current.retry = setTimeout(() => connect(current), Math.min(1000 * 2 ** current.attempt++, 10000));
        });
    }

    function reviewPath(current) {
        return `/reviews/${encodeURIComponent(current.name)}`;
    }

    async function openRoom(name) {
        const previous = state;
        const current = {name, revision: 0, edit: 0, attempt: 0, lastSent: 0};
        state = current;
        clearTimeout(previous?.retry);
        previous?.socket?.close();
        clearCursors();
        find('room-switch').hidden = true;
        find('review-discard').hidden = true;
        find('room-name').value = name;
        status.value = 'open';
        note.value = '';
        setStatus('review-status', '검토 내용 불러오는 중…');
        setPresence('연결 중…');
        controls(current);
        connect(current);
        try {
            const review = await api(reviewPath(current));
            if (current === state) receiveReview(current, review);
        } catch (error) {
            if (current === state && !current.ready) setStatus('review-status', error.message, 'error');
        }
    }

    bindForm('join-room', () => {
        const room = find('room-name').value;
        if (room === state.name) {
            find('room-switch').hidden = true;
            return;
        }
        if (state.dirty || state.saving) {
            nextRoom = room;
            find('room-switch').hidden = false;
            find('cancel-room').focus();
            return;
        }
        openRoom(room);
    });
    find('cancel-room').addEventListener('click', () => {
        find('room-switch').hidden = true;
        find('room-name').value = state.name;
        find('room-name').focus();
    });
    find('confirm-room').addEventListener('click', () => {
        openRoom(nextRoom);
        find('room-name').focus();
    });

    function markDirty() {
        state.edit++;
        state.dirty = true;
        if (!state.remote && !state.saving) setStatus('review-status', '저장되지 않은 초안');
    }

    note.addEventListener('input', markDirty);
    status.addEventListener('change', markDirty);
    find('review-surface').addEventListener('pointermove', (event) => {
        const now = performance.now();
        if (state.socket?.readyState !== WebSocket.OPEN || now - state.lastSent < 60) return;
        const area = event.currentTarget.getBoundingClientRect();
        const fraction = (position, offset, size) => Math.max(0, Math.min(1, (position - offset) / size));
        state.socket.send(JSON.stringify({type: 'cursor', x: fraction(event.clientX, area.left, area.width),
            y: fraction(event.clientY, area.top, area.height)}));
        state.lastSent = now;
    });

    bindForm('review-form', async () => {
        const current = state;
        if (!current.ready || current.saving || current.reloading) return;
        const savedEdit = current.edit;
        const data = {revision: current.revision, status: status.value, note: note.value};
        current.saving = true;
        setStatus('review-status', '검토 내용 저장 중…');
        controls(current);
        try {
            const review = await api(reviewPath(current), {method: 'PATCH', data});
            if (current !== state) return;
            const newer = current.remote?.revision > review.revision ? current.remote : undefined;
            if (current.edit === savedEdit) {
                useReview(current, newer ?? review);
            } else {
                current.revision = review.revision;
                current.remote = newer;
                setStatus('review-status', `버전 ${review.revision} 저장 완료. 이후 작성한 내용은 아직 저장되지 않았습니다.`);
            }
        } catch (error) {
            if (current === state) {
                if (error.review && (!current.remote || error.review.revision >= current.remote.revision)) current.remote = error.review;
                setStatus('review-status', error.message, 'error');
            }
        } finally {
            current.saving = false;
            if (current === state) controls(current);
        }
    });

    async function reloadReview() {
        const current = state;
        if (current.saving || current.reloading) return;
        const edit = current.edit;
        current.reloading = true;
        find('review-discard').hidden = true;
        setStatus('review-status', '최신 검토 내용 불러오는 중…');
        controls(current);
        try {
            const review = await api(reviewPath(current));
            if (current !== state) return;
            const latest = current.remote?.revision > review.revision ? current.remote : review;
            if (current.edit === edit && latest.revision >= current.revision) useReview(current, latest);
            else receiveReview(current, latest);
        } catch (error) {
            if (current === state) setStatus('review-status', error.message, 'error');
        } finally {
            current.reloading = false;
            if (current === state) controls(current);
        }
    }

    find('reload-review').addEventListener('click', () => {
        if (state.dirty) {
            find('review-discard').hidden = false;
            find('cancel-reload').focus();
        } else reloadReview();
    });
    find('cancel-reload').addEventListener('click', () => {
        find('review-discard').hidden = true;
        note.focus();
    });
    find('confirm-reload').addEventListener('click', () => {
        reloadReview();
        note.focus();
    });
    find('use-latest').addEventListener('click', () => {
        if (state.remote && !state.saving) useReview(state, state.remote);
        note.focus();
    });
    find('keep-draft').addEventListener('click', () => {
        if (!state.remote || state.saving) return;
        state.revision = state.remote.revision;
        state.remote = undefined;
        setStatus('review-status', `버전 ${state.revision} 기준으로 초안을 유지했습니다. 저장하면 다른 검토자에게도 반영됩니다.`);
        controls(state);
        note.focus();
    });

    openRoom('general');
    return {
        setActive(value) {
            if (active === value) return;
            active = value;
            if (active && !signedOut) {
                setPresence('연결 중…');
                connect(state);
            } else {
                clearTimeout(state.retry);
                state.socket?.close();
                state.socket = null;
                clearCursors();
            }
        },
        signOut() {
            signedOut = true;
            this.setActive(false);
            controls(state);
            setPresence('다시 로그인하면 연결됩니다.');
        },
    };
}

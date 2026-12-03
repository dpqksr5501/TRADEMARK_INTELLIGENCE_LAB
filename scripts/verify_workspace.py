"""Browser regressions for responsive search, the ROI picker, and review drafts."""

from pathlib import Path
import json
import os
import re

from PIL import Image
from playwright.sync_api import expect, sync_playwright


ROOT = Path(__file__).resolve().parents[1]


def sign_in(page, origin, password, screenshot=None):
    page.goto(origin + '/')
    artwork = page.locator('.sign-in-image')
    expect(artwork).to_have_js_property('complete', True)
    assert artwork.evaluate('(image) => image.naturalWidth') == 1000
    if screenshot:
        page.screenshot(path=screenshot, full_page=True)
        page.get_by_label('로컬 비밀번호').fill('wrong-password-for-regression')
        with page.expect_response(lambda response: response.url == origin + '/login' and response.status == 401):
            page.get_by_role('button', name='로그인').click()
        expect(page.get_by_role('alert')).to_contain_text('비밀번호가 일치하지')
        expect(page.get_by_label('로컬 비밀번호')).to_be_focused()
    page.get_by_label('로컬 비밀번호').fill(password)
    page.get_by_role('button', name='로그인').click()
    expect(page.locator('#home-view')).to_be_visible()
    page.locator('.app-bar a[href="#search"]').click()
    expect(page.locator('#view-title')).to_have_text('등록 상표 검색')


def verify_registration_error(page, origin):
    page.get_by_role('link', name='등록부', exact=True).click()
    page.get_by_label('등록 코드').fill('SYN-01')
    page.get_by_label('상표 이름').fill('Keep this draft')
    with page.expect_response(lambda response: response.url == origin + '/trademarks' and response.status == 409):
        page.get_by_role('button', name='등록하기').click()
    expect(page.get_by_role('alert')).to_contain_text('이미 등록된 코드')
    expect(page.get_by_label('등록 코드')).to_have_value('SYN-01')
    expect(page.get_by_label('상표 이름')).to_have_value('Keep this draft')
    page.get_by_role('link', name='분석 홈 열기').click()
    page.locator('.app-bar a[href="#search"]').click()


def assert_reflow(page):
    viewport, content = page.evaluate('() => [innerWidth, document.documentElement.scrollWidth]')
    assert content <= viewport, f'Workspace extends beyond {viewport}px to {content}px.'


def verify_shape_workflow(page, directory, model, *, mobile=False):
    page.locator('nav a[href="#home"]').click()
    expect(page.locator('#launch-sample')).to_be_visible()
    page.locator('.launch-art img').evaluate('img => img.decode()')
    assert_reflow(page)
    suffix = 'mobile' if mobile else 'desktop'
    expect(page.locator('#desk-records tr')).to_have_count(6)
    page.locator('#home-name').fill('Orbit Triangle')
    page.screenshot(path=directory / f'home-{suffix}.png', full_page=True)
    audit_accessibility(page, directory, 'home-' + suffix)
    with page.expect_response(lambda r: '/search/name?' in r.url) as searched:
        page.locator('#home-name-form button').click()
    assert searched.value.json()['results'][0]['code'] == 'SYN-01'
    expect(page.locator('#matches li').first).to_contain_text('Orbit Triangle')
    page.locator('nav a[href="#home"]').click()
    page.locator('#home-name').fill('ดาวสมุทร')
    with page.expect_response(lambda r: '/search/name?' in r.url) as alias_search:
        page.locator('#home-name-form button').click()
    assert alias_search.value.json()['results'][0]['matched_alias'] == 'ดาวสมุทร'
    expect(page.locator('#matches li').first).to_contain_text('등록된 다른 표기 일치 · ดาวสมุทร')
    page.locator('nav a[href="#home"]').click()
    page.locator('#desk-records a').first.click()
    expect(page.locator('#editor-image')).to_be_visible()
    expect(page.locator('#index-code')).to_have_value('SYN-01')
    page.locator('nav a[href="#home"]').click()
    with page.expect_response(lambda r: r.url.endswith('/shapes')) as analyzed:
        page.locator('#launch-sample').click()
    objects = analyzed.value.json()['objects']
    assert {obj['label'] for obj in objects} == {'ring', 'star', 'diamond'}
    for index, obj in enumerate(objects):
        page.locator('#shape-list button').nth(index).click()
        expect(page.locator('#shape-mask')).to_be_visible()
        page.locator('#shape-mask').evaluate('img => img.decode()')
        assert page.locator('#shape-list button[aria-pressed=true]').count() == 1
    assert_reflow(page)
    page.screenshot(path=directory / f'shapes-{suffix}.png', full_page=True)
    audit_accessibility(page, directory, 'shapes-' + suffix)
    if model:
        with page.expect_response(lambda r: r.url.endswith('/search/image')) as result:
            page.locator('#shape-find').click()
        assert result.value.ok and result.value.request.post_data_json['roi'] == objects[-1]['box']
        page.locator('nav a[href="#shapes"]').click()
    page.locator('#shape-name-search').click()
    expect(page.locator('#matches li')).to_have_count(3)
    page.locator('#matches li button').first.click()
    page.locator('#preview-edit').click()
    expect(page.locator('#editor-image')).to_be_visible()
    expect(page.locator('#index-code')).to_have_value(re.compile(r'SYN-\d+'))
    page.locator('nav a[href="#home"]').click()
    blank = directory / 'blank-shape.png'
    Image.new('RGB', (80,80), 'white').save(blank)
    page.locator('#launch-file').set_input_files(str(blank))
    expect(page.locator('#shape-status')).to_contain_text('찾지 못했습니다')
    expect(page.locator('#shape-mask')).to_be_hidden()
    page.locator('.app-bar a[href="#search"]').click()


def audit_accessibility(page, directory, name):
    script = os.environ.get('LAB_AXE_SOURCE')
    if not script:
        return
    page.evaluate(Path(script).read_text(encoding='utf-8'))
    report = page.evaluate("""async () => {
        const result = await axe.run({runOnly: {type: 'tag',
            values: ['wcag2a', 'wcag2aa', 'wcag21a', 'wcag21aa', 'wcag22aa']}});
        return {version: result.testEngine.version, passes: result.passes.map(rule => rule.id),
            incomplete: result.incomplete.map(rule => ({id: rule.id,
                nodes: rule.nodes.map(node => ({target: node.target, summary: node.failureSummary}))})),
            violations: result.violations.map(rule => ({id: rule.id, impact: rule.impact,
                nodes: rule.nodes.map(node => ({target: node.target, summary: node.failureSummary}))}))};
    }""")
    (directory / f'axe-{name}.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print(f'axe {report["version"]} | {name} | {len(report["violations"])} violations', flush=True)
    assert not report['violations'], report['violations']


def verify_search_order(page):
    pending = []
    pattern = '**/api/lab/search/name*'
    page.route(pattern, lambda route: pending.append(route))
    search = page.locator('#name-query')
    submit = page.locator('#name-search').get_by_role('button', name='찾기')
    search.fill('older')
    with page.expect_request(lambda request: 'q=older' in request.url):
        submit.click()
    search.fill('newer')
    with page.expect_event('requestfailed', predicate=lambda request: 'q=older' in request.url):
        with page.expect_request(lambda request: 'q=newer' in request.url):
            submit.click()
    pending[-1].fulfill(json={'results': [{'code': 'SYN-01', 'name': 'Newest result', 'score': 1, 'match': 'exact'}]})
    expect(page.locator('#matches')).to_contain_text('Newest result')
    pending[0].abort()
    page.unroute(pattern)
    search.fill('zzzzqqqq')
    submit.click()
    expect(page.locator('#search-status')).to_contain_text('검색 결과가 없습니다')
    expect(page.locator('#matches')).to_be_hidden()
    search.fill('Orbit Triangle')
    submit.click()
    expect(page.locator('#matches li').first).to_contain_text('SYN-01')


def verify_review_draft(page, origin, password):
    page.get_by_role('link', name='공동 검토', exact=True).click()
    page.locator('#room-name').fill('draft-regression')
    page.get_by_role('button', name='방 참여').click()
    expect(page.locator('#room-status')).to_contain_text('명 접속 · draft-regression')
    expect(page.locator('#review-status')).to_have_text('버전 0')
    note = page.locator('#review-note')
    save = page.get_by_role('button', name='검토 저장')
    pattern = '**/api/lab/reviews/draft-regression'
    pending = []
    page.route(pattern, lambda route: pending.append(route))
    note.fill('First draft')
    with page.expect_request(lambda request: request.method == 'PATCH'):
        save.click()
    expect(save).to_be_disabled()
    note.fill('New text typed while the first draft saved')
    pending[0].fulfill(response=pending[0].fetch())
    expect(page.locator('#review-status')).to_contain_text('이후 작성한 내용은 아직 저장되지')
    expect(note).to_have_value('New text typed while the first draft saved')
    page.unroute(pattern)
    page.locator('#room-name').fill('another-room')
    page.get_by_role('button', name='방 참여').click()
    expect(page.get_by_role('button', name='초안 버리고 이동')).to_be_visible()
    page.get_by_role('button', name='현재 방 유지').click()
    expect(note).to_have_value('New text typed while the first draft saved')
    save.click()
    expect(page.locator('#review-status')).to_have_text('버전 2')
    peer = page.context.browser.new_page()
    sign_in(peer, origin, password)
    peer.get_by_role('link', name='공동 검토', exact=True).click()
    peer.locator('#room-name').fill('draft-regression')
    peer.get_by_role('button', name='방 참여').click()
    expect(peer.locator('#review-status')).to_have_text('버전 2')
    note.fill('A draft to keep through the remote update')
    peer.locator('#review-note').fill('The peer saved a revision')
    peer.get_by_role('button', name='검토 저장').click()
    expect(page.get_by_role('button', name='내 초안 유지')).to_be_visible()
    page.get_by_role('button', name='내 초안 유지').click()
    expect(note).to_have_value('A draft to keep through the remote update')
    save.click()
    expect(page.locator('#review-status')).to_have_text('버전 4')
    expect(peer.locator('#review-note')).to_have_value('A draft to keep through the remote update')
    peer.close()
    page.locator('#room-name').fill('general')
    page.get_by_role('button', name='방 참여').click()
    expect(page.locator('#room-status')).to_contain_text('명 접속 · general')
    page.get_by_role('link', name='상표 검색', exact=True).click()


def verify_picker(page, directory, manifest, origin, model):
    page.get_by_role('button', name='이미지', exact=True).click()
    expect(page.locator('#image-submit')).to_be_enabled()
    page.get_by_label('등록 코드 입력').check()
    page.locator('#image-code').fill('SYN-01')
    page.get_by_role('button', name='불러오기').click()
    image = page.locator('#query-image')
    expect(image).to_be_visible()
    expect(page.locator('#image-source-status')).to_contain_text('224 × 224 px')
    if not model:
        expect(page.locator('#image-mode')).to_be_disabled()
        page.locator('#image-submit').click()
        expect(page.locator('#matches li').first).to_contain_text('동일한 파일')
        assert_reflow(page)
        return

    page.locator('#image-mode').select_option('region')
    page.get_by_role('button', name='영역 추천').click()
    page.locator('#suggested button').first.click()
    expect(page.locator('#query-outline')).to_be_visible()
    width = image.bounding_box()['width']
    image.tap(position={'x': width * 35 / 224, 'y': width * 42 / 224})
    image.tap(position={'x': width * 112 / 224, 'y': width * 122 / 224})
    expect(page.locator('#query-outline')).to_be_visible()
    selected = [int(value) for value in page.locator('#image-roi').input_value().split(',')]
    assert all(abs(actual - expected) <= 1 for actual, expected in zip(selected, (35, 42, 112, 122), strict=True))
    assert_reflow(page)

    coordinates = page.locator('#image-roi')
    coordinates.fill('120, 90, 5, 6')
    page.locator('#image-submit').click()
    expect(page.locator('#region-status')).to_contain_text('두 번째 모서리')
    expect(coordinates).to_be_focused()
    coordinates.fill('35, 42, 112, 122')
    with page.expect_request(lambda request: request.url == origin + '/api/lab/search/image') as search:
        coordinates.press('Enter')
    assert len(search.value.post_data_json['expected_pixels']) == 64
    expect(page.locator('#search-status')).to_contain_text('저장된 벡터 사용')
    expect(page.locator('#matches li').first).to_contain_text('SYN-01')
    page.get_by_role('button', name='미리보기 Orbit Triangle').click()
    expect(page.locator('#preview-outline')).to_be_visible()
    expect(page.locator('#comparison-outline')).to_be_visible()
    expect(page.locator('#preview-caption')).to_contain_text('일치 영역 35, 42, 112, 122')
    page.get_by_role('button', name='미리보기 닫기').click()
    expect(page.get_by_role('button', name='미리보기 Orbit Triangle')).to_be_focused()
    assert_reflow(page)
    page.screenshot(path=directory / 'workspace-mobile.png', full_page=True)

    page.get_by_label('파일 업로드').check()
    fixture = manifest.parent / 'triangle.png'
    page.locator('#image-file').set_input_files(str(fixture))
    expect(image).to_be_visible()
    coordinates.fill('36, 42, 112, 122')
    with page.expect_response(lambda response: response.url == origin + '/api/lab/search/image' and response.ok) as result:
        page.locator('#image-submit').click()
    assert result.value.json()['query_inferences'] == 1
    expect(page.locator('#matches li').first).to_contain_text('SYN-01')
    expect(page.locator('#search-status')).to_contain_text('CPU 추론 1회')

    photo = directory / 'oriented.jpg'
    raw = Image.new('RGB', (120, 70), 'white')
    raw.paste('#20554b', (10, 15, 55, 40))
    exif = raw.getexif()
    exif[274] = 6
    raw.save(photo, exif=exif)
    page.locator('#image-file').set_input_files(str(photo))
    expect(page.locator('#image-source-status')).to_contain_text('70 × 120 px')
    coordinates.fill('2, 2, 70, 110')
    page.locator('#image-submit').click()
    expect(page.locator('#search-status')).to_contain_text('CPU 추론 1회')


def verify_editor(page, directory):
    page.get_by_role('link', name='편집', exact=True).click()
    page.locator('#index-code').fill('SYN-01')
    page.locator('#editor-load').click()
    expect(page.locator('#editor-image')).to_be_visible()
    page.locator('#editor-scale').select_option('native')
    assert page.locator('#editor-image').evaluate('im => im.clientWidth === im.naturalWidth')
    page.locator('#editor-scale').select_option('fit')
    initial = page.locator('.region-chip').count()
    page.locator('#editor-roi').fill('7, 7, 47, 49')
    page.locator('#editor-add').click()
    expect(page.locator('.region-chip')).to_have_count(initial + 1)
    page.locator('#editor-label').fill('왕관')
    page.locator('#editor-roi').fill('12, 14, 48, 51')
    page.locator('#editor-add').click()
    page.locator('#editor-label').fill('왕관')
    page.screenshot(path=directory / 'workspace-editor.png', full_page=True)
    audit_accessibility(page, directory, 'editor')
    page.locator('#editor-save').click()
    expect(page.locator('#index-status')).to_contain_text('저장 완료')
    page.get_by_role('link', name='상표 검색', exact=True).click()
    page.locator('#tab-component').click()
    page.locator('#component-query').fill('왕관')
    page.locator('#component-search button').click()
    hits = page.locator('#matches li')
    expect(hits).to_have_count(2)
    for i, coords in enumerate(('7, 7, 47, 49', '12, 14, 48, 51')):
        hits.nth(i).get_by_role('button').click()
        expect(page.locator('#preview-caption')).to_contain_text(coords)
        expect(page.locator('#preview-outline')).to_be_visible()
        page.locator('#close-preview').click()
    page.locator('#component-pair summary').click()
    page.locator('#component-with').fill('왕관')
    page.locator('#component-relation').select_option('overlap')
    page.locator('#component-search button').click()
    expect(hits).to_have_count(1)
    hits.first.get_by_role('button').click()
    expect(page.locator('#preview-caption')).to_contain_text('두 번째 영역 12, 14, 48, 51')
    expect(page.locator('#preview-outline')).to_be_visible()
    expect(page.locator('#preview-related')).to_be_visible()
    audit_accessibility(page, directory, 'component-results')
    page.locator('#close-preview').click()
    page.get_by_role('link', name='편집', exact=True).click()
    page.locator('#editor-load').click()
    expect(page.locator('#index-status')).to_contain_text('현재 버전을 불러왔습니다')
    page.locator('.region-chip').last.click()
    expect(page.locator('#editor-label')).to_have_value('왕관')
    page.locator('#editor-remove').click()
    page.locator('.region-chip').last.click()
    expect(page.locator('#editor-roi')).to_have_value('7, 7, 47, 49')
    page.locator('#editor-roi').fill('8, 7, 47, 49')
    page.locator('#editor-update').click()
    page.locator('#editor-remove').click()
    page.locator('#editor-save').click()
    expect(page.locator('#index-status')).to_contain_text('저장 완료')
    expect(page.locator('.region-chip')).to_have_count(initial)
    if os.environ.get('LAB_PHOTO_DETECTOR_DIR'):
        page.locator('#index-file').set_input_files(str(ROOT / 'public' / 'bikepolo.jpg'))
        expect(page.locator('#index-status')).to_contain_text('교체할 이미지를 준비했습니다')
        page.locator('#editor-suggest').click()
        expect(page.locator('#editor-proposal')).to_be_visible(timeout=30000)
        expect(page.locator('.region-chip')).to_have_count(0)
        page.locator('#editor-accept').click()
        expect(page.locator('.region-chip')).to_have_count(1)
        assert page.locator('#editor-label').input_value()
        page.once('dialog', lambda dialog: dialog.accept())
        page.locator('#editor-load').click()
        expect(page.locator('.region-chip')).to_have_count(initial)


def verify_scene(page, directory, origin, model, detector):
    page.get_by_role('link', name='사진 분석', exact=True).click()
    if not detector:
        expect(page.locator('#scene-run')).to_be_disabled()
        expect(page.locator('#scene-status')).to_contain_text('사진 분석 모델이 준비되지')
        return
    calls = []
    page.on('request', lambda req: calls.append(req.url) if req.url.endswith('/objects') else None)
    with page.expect_response(lambda response: response.url == origin + '/api/lab/objects') as analyzed:
        page.locator('#scene-run').click()
    assert analyzed.value.ok
    body = analyzed.value.json()
    all_objects = body['objects']
    found = [item for item in all_objects if item['score'] > body['default_score']]
    assert sum(o['label'] == 'person' for o in found) >= 2
    assert sum(o['label'] == 'bicycle' for o in found) >= 2
    assert [o['id'] for o in found] == list(range(1, len(found) + 1))
    expect(page.locator('#scene-list button')).to_have_count(len(found))
    expect(page.locator('#scene-boxes > span')).to_have_count(len(found))
    if len(found) < len(all_objects):
        page.locator('#scene-review').check()
        expect(page.locator('#scene-list button')).to_have_count(len(all_objects))
        expect(page.locator('#scene-list button').last).to_contain_text('검토')
        page.locator('#scene-review').uncheck()
        expect(page.locator('#scene-list button')).to_have_count(len(found))
    if body['model'].startswith('rf-detr-seg-small:'):
        expect(page.locator('#scene-mask')).to_be_visible()
        page.locator('#scene-mask').evaluate('img => img.decode()')
        assert page.locator('#scene-mask').evaluate('img => img.naturalWidth > 0')
    which = next(i for i, o in enumerate(found) if o['label'] == 'bicycle')
    page.locator('#scene-list button').nth(which).click()
    expect(page.locator('#scene-list button').nth(which)).to_contain_text('자전거')
    expect(page.locator('#scene-list button').nth(which)).to_have_attribute('aria-pressed', 'true')
    page.locator('#scene-show-all').uncheck()
    assert page.locator('#scene-boxes > span:visible').count() == 1
    page.locator('#scene-show-all').check()
    rect = page.locator('#scene-image').bounding_box()
    target = found[which]['box']
    width, height = analyzed.value.json()['size']
    page.locator('#scene-image').click(position={'x': (target[0] + target[2]) * rect['width'] / (2 * width),
                                               'y': (target[1] + target[3]) * rect['height'] / (2 * height)})
    assert page.locator('#scene-list button[aria-pressed=true]').count() == 1
    page.locator('#scene-list button').nth(which).click()
    audit_accessibility(page, directory, 'multi-object')
    page.screenshot(path=directory / 'workspace-objects.png', full_page=True)
    if model:
        with page.expect_response(lambda response: response.url.endswith('/search/image')) as result:
            page.locator('#scene-search').click()
        assert result.value.ok and result.value.request.post_data_json['roi'] == found[which]['box']
        expect(page.locator('#matches li').first).to_be_visible()
    assert len(calls) == 1, calls
    page.get_by_role('link', name='사진 분석', exact=True).click()
    with page.expect_response(lambda res: res.url.endswith('/objects')) as uploaded:
        page.locator('#scene-file').set_input_files(str(ROOT / 'public' / 'bikepolo.jpg'))
    assert uploaded.value.json()['objects'] == all_objects and len(calls) == 2
    if page.locator('#scene-detail').is_visible():
        with page.expect_response(lambda res: res.url.endswith('/objects')) as crowded:
            page.locator('#scene-detail').select_option('crowded')
        detail = crowded.value.json()
        assert detail['high_detail'] and detail['objects'] and detail['size'] == body['size'] and len(calls) == 3


def verify_workspace(executable, directory, manifest, origin, password, model):
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(executable_path=executable, headless=True,
                                             args=['--disable-background-networking', '--disable-component-update'])
        desktop = browser.new_page(viewport={'width': 1440, 'height': 1000})
        desktop.goto((ROOT / 'public' / 'lab.html').as_uri())
        expect(desktop.get_by_role('heading', name='로컬 서버에서 열기')).to_be_visible()
        expect(desktop.locator('#view-title')).to_be_hidden()
        audit_accessibility(desktop, directory, 'file-entry')
        errors = []
        desktop.on('pageerror', lambda error: errors.append(str(error)))
        traffic, sockets = [], []
        desktop.on('request', lambda request: traffic.append(request.url))
        desktop.on('websocket', lambda sock: sockets.append(sock.url))
        sign_in(desktop, origin, password, directory / 'workspace-sign-in.png')
        expect(desktop.locator('#library-items button')).to_have_count(6)
        expect(desktop.locator('#editor-view')).to_be_hidden()
        assert not sockets and not any(url.endswith(('/jobs', '/alerts', '/reviews/general')) for url in traffic)
        desktop.screenshot(path=directory / 'workspace-search.png', full_page=True)
        verify_shape_workflow(desktop, directory, model)
        desktop.goto('about:blank')
        desktop.goto(origin + '/lab#search')
        desktop.keyboard.press('Tab')
        expect(desktop.get_by_role('link', name='본문 바로가기')).to_be_focused()
        desktop.keyboard.press('Enter')
        expect(desktop.locator('#search-view')).to_be_focused()
        verify_registration_error(desktop, origin)
        verify_search_order(desktop)
        verify_review_draft(desktop, origin, password)
        audit_accessibility(desktop, directory, 'desktop-results')
        desktop.screenshot(path=directory / 'workspace-desktop.png', full_page=True)
        verify_editor(desktop, directory)
        verify_scene(desktop, directory, origin, model, os.environ.get('LAB_PHOTO_DETECTOR_DIR'))
        mobile = browser.new_page(viewport={'width': 320, 'height': 740}, is_mobile=True, has_touch=True)
        mobile.on('pageerror', lambda error: errors.append(str(error)))
        sign_in(mobile, origin, password)
        assert_reflow(mobile)
        verify_shape_workflow(mobile, directory, model, mobile=True)
        verify_picker(mobile, directory, manifest, origin, model)
        audit_accessibility(mobile, directory, 'narrow-image-search')
        for view in ('편집', '사진 분석', '공동 검토'):
            mobile.get_by_role('link', name=view, exact=True).click()
            assert_reflow(mobile)
        assert not errors, errors
        browser.close()
    print('PASS: workspace responsive reflow, search cancellation, empty results, and safe concurrent drafts.', flush=True)
    if model:
        print('PASS: touch and keyboard ROI, suggestions, result overlay, cached and real CPU searches, and EXIF rotation.', flush=True)

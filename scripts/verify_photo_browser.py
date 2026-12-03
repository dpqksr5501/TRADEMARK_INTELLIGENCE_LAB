"""Optional browser smoke test with two measured real-photo cases and licensed references."""

import json
import numpy as np
from pathlib import Path

from playwright.sync_api import expect, sync_playwright
from pymongo import MongoClient

from read_api.catalog import Catalog
from read_api.vision import CAR_CONTEXT_GAIN, CAR_RETRY_SCORE, DinoEncoder, car_search_box
from scripts.benchmark_object_regions import iou
from scripts.benchmark_real_photos import load_photo
from scripts.verify_workspace import assert_reflow, audit_accessibility, sign_in


def verify_photo_browser(manifest_path, report_path, setup, directory, executable):
    root = manifest_path.resolve().parent
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    observations = json.loads(report_path.read_text(encoding='utf-8'))['observations']
    query = {row['image_id']: row for row in manifest['query']}
    origin, password = setup['LAB_ORIGIN'], setup['LAB_ADMIN_PASSWORD']
    encoder = DinoEncoder(Path(setup['LAB_MODEL_DIR']))
    with MongoClient(setup['LAB_MONGODB_URI'], timeoutMS=5000) as client:
        catalog = Catalog(client[setup['LAB_DB_NAME']], encoder)
        for index, row in enumerate(manifest['gallery'], start=1):
            load_photo(root, row)
            code = f'OI-{index:03d}'
            catalog.register(code, f'{row["label"]} reference {index}')
            catalog.index_image(code, (root / row['file']).read_bytes(), [row['box']])
        reference_vectors = [(row['_id'], row['region_vectors']) for row in
                             catalog.images.find({'embedding_model': encoder.version}, {'region_vectors': 1})]

    checked = []
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(executable_path=executable, headless=True,
                                             args=['--disable-background-networking', '--disable-component-update'])
        page = browser.new_page(viewport={'width': 1280, 'height': 960})
        sign_in(page, origin, password)
        page.get_by_role('button', name='이미지', exact=True).click()
        page.locator('#image-mode').select_option('region')
        for label in ('Person', 'Car'):
            row = next(query[item['image_id']] for item in observations if item['label'] == label
                       and item['rtdetr']['category_detected'] and item['rtdetr']['category_after_best_box'] == label
                       and item['rtdetr']['best_matching_category_iou'] == item['rtdetr']['best_iou'])
            edge_car = label == 'Car' and Path(setup['LAB_PHOTO_DETECTOR_DIR']).name == 'rf-detr-small'
            if edge_car:
                row = query['0f82ee68e51747d4']
            page.locator('#image-file').set_input_files(str(root / row['file']))
            expect(page.locator('#query-image')).to_be_visible()
            with page.expect_response(lambda response: response.url == origin + '/api/lab/regions' and response.ok) as detection:
                page.get_by_role('button', name='사진 객체 찾기').click()
            objects = detection.value.json()['objects']
            overlap, index = max((iou(row['box'], item['box']), index) for index, item in enumerate(objects)
                                 if item['label'] == label.lower())
            assert overlap >= .5, f'{label}: detected category box has IoU {overlap:.3f}'
            page.locator('#suggested button').nth(index).click()
            expect(page.locator('#query-outline')).to_be_visible()
            with page.expect_response(lambda response: response.url == origin + '/api/lab/search/image'
                                      and response.ok) as search:
                page.locator('#image-submit').click()
            top = search.value.json()['results'][0]
            image = load_photo(root, row)
            selected_box = objects[index]['box']
            request = search.value.request.post_data_json
            assert request['roi'] == selected_box
            def rank(box):
                vector = encoder.embed([image.crop(box)])[0]
                return sorted((-float(np.max(np.asarray(vectors, dtype=np.float32) @ vector)), code)
                              for code, vectors in reference_vectors if vectors)

            expected_box, ranking = selected_box, rank(selected_box)
            calls = 1
            if label == 'Car':
                context = list(car_search_box(selected_box, image.size))
                if context != selected_box and -ranking[0][0] < CAR_RETRY_SCORE:
                    alternative = rank(context)
                    calls += 1
                    if -alternative[0][0] >= -ranking[0][0] + CAR_CONTEXT_GAIN:
                        expected_box, ranking = context, alternative
                assert request['roi_context'] == 'car' and search.value.json()['search_roi'] == expected_box
            else:
                assert 'roi_context' not in request and 'search_roi' not in search.value.json()
            assert search.value.json()['query_inferences'] == calls
            assert ranking[0][1] == top['code'] and abs(-ranking[0][0] - top['score']) < 1e-4, (ranking[0], top)
            if edge_car or Path(setup['LAB_PHOTO_DETECTOR_DIR']).name == 'rtdetr-r18':
                assert top['name'].startswith(label + ' reference'), top
            expect(page.locator('#matches li').first).to_contain_text(top['code'])
            page.get_by_role('button', name=f'미리보기 {top["name"]}').click()
            expect(page.locator('#comparison-outline')).to_be_visible()
            expect(page.locator('#preview-outline')).to_be_visible()
            assert_reflow(page)
            if label == 'Car':
                audit_accessibility(page, directory, 'actual-photo-detection')
            checked.append({'query_id': row['image_id'], 'expected_class': label, 'selected_iou': round(overlap, 4),
                            'selected_box': selected_box, 'search_box': expected_box, 'query_inferences': calls,
                            'result_code': top['code'], 'result_name': top['name'],
                            'class_hit_at_1': top['name'].startswith(label + ' reference')})
            page.get_by_role('button', name='미리보기 닫기').click()
            if edge_car:
                page.locator('#image-roi').fill(','.join(str(v) for v in selected_box))
                with page.expect_response(lambda r: r.url == origin + '/api/lab/search/image' and r.ok) as manual:
                    page.locator('#image-submit').click()
                assert 'roi_context' not in manual.value.request.post_data_json
                assert 'search_roi' not in manual.value.json()
                assert manual.value.json()['results'][0]['name'].startswith('Person reference')
        browser.close()

    (directory / 'real-photo-browser.json').write_text(json.dumps(checked, indent=2) + '\n', encoding='utf-8')
    print(f'PASS: real-photo browser upload, object detection, independently ranked ROI search, and preview for {len(checked)} selected cases.', flush=True)

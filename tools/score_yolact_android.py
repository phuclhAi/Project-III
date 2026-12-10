"""Score IR Lab COCO's exported Android detections against COCO annotations."""

import argparse
import json
from pathlib import Path
from statistics import median

from pycocotools import mask as coco_mask
from pycocotools.coco import COCO

from evaluate_yolact import score_coco


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--annotations', required=True, type=Path)
    parser.add_argument('--predictions', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    source = json.loads(args.predictions.read_text(encoding='utf-8'))
    coco = COCO(str(args.annotations))
    images = source['images']
    if not images:
        raise ValueError('The Android export contains no completed images')
    ids = sorted(map(int, images))
    manifest = source['manifest']
    if not set(ids) <= set(manifest['sample_ids']):
        raise ValueError('Unexpected sample IDs')
    report = {key: source[key] for key in ('device', 'android', 'threads', 'experiment_sha256')}
    report.update(image_ids=ids, expected_sample_ids=manifest['sample_ids'], metrics={}, android_runs={})
    variants = manifest['variants']
    if variants != ['clean', 'noisy', 'mirage'] or manifest.get('restore_max_edge') != 0:
        raise ValueError('Expected the native-resolution Android protocol')
    for variant in variants:
        predictions = []
        times = []
        for image_id in ids:
            image = images[str(image_id)]
            if image['image_id'] != image_id or set(image['variants']) != set(variants):
                raise ValueError(f'Inconsistent variants or image ID: {image_id}')
            result = image['variants'][variant]
            width, height = (coco.imgs[image_id][key] for key in ('width', 'height'))
            for item in result['detections']:
                segmentation = item['segmentation']
                if (item['image_id'] != image_id or item['category_id'] not in coco.cats or
                        segmentation['size'] != [height, width] or sum(segmentation['counts']) != width * height):
                    raise ValueError(f'Malformed Android detection on image {image_id}')
                encoded = coco_mask.frPyObjects(segmentation, height, width)
                encoded['counts'] = encoded['counts'].decode('ascii')
                predictions.append({**item, 'segmentation': encoded})
            times.append({key: result[key] for key in ('yolact_invoke_ms', 'yolact_total_ms', 'mirage_ms')})
        report['android_runs'][variant] = [dict(image_id=image_id, **time) for image_id, time in zip(ids, times)]
        report['metrics'][variant] = {
            'bbox': score_coco(coco, ids, predictions, 'bbox'), 'segm': score_coco(coco, ids, predictions, 'segm'),
            'detections': len(predictions), **{key + '_median': median(row[key] for row in times) for key in times[0]}}
        print(variant, report['metrics'][variant], flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()

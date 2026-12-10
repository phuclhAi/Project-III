"""Render the saved YOLACT detections and masks on the paired COCO examples."""

import argparse
import json
from pathlib import Path
import sqlite3

import cv2
import numpy as np
from pycocotools import mask as coco_mask


TITLES = {'clean': 'Clean', 'noisy': 'Noise sigma=25', 'noisy_resize_control': 'Noise + resize only',
          'mirage': 'Noise + MIRAGE'}


def overlay(image, detections, labels):
    image = image.copy()
    for item in reversed(detections):
        color = tuple(int(c) for c in np.random.default_rng(item['category_id']).integers(85, 255, 3))
        mask = coco_mask.decode(item['segmentation']).astype(bool)
        image[mask] = np.rint(image[mask] * .55 + np.asarray(color) * .45).astype(np.uint8)
        x, y, width, height = map(int, item['bbox'])
        cv2.rectangle(image, (x, y), (x + width, y + height), color, 2)
        label = f"{labels[item['category_id']]} {item['score']:.2f}"
        point = (x, max(15, y - 4))
        cv2.putText(image, label, point, cv2.FONT_HERSHEY_SIMPLEX, .46, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(image, label, point, cv2.FONT_HERSHEY_SIMPLEX, .46, color, 1, cv2.LINE_AA)
    return image


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--annotations', required=True, type=Path)
    parser.add_argument('--evaluation', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    labels = {row['id']: row['name'] for row in json.loads(args.annotations.read_text(encoding='utf-8'))['categories']}
    with sqlite3.connect(args.evaluation / 'predictions.sqlite') as db:
        config = json.loads(db.execute('SELECT value FROM config').fetchone()[0])
        rows = []
        for image_id in config['ids'][:3]:
            columns = []
            for variant in config['variants']:
                path = args.evaluation / 'examples' / str(image_id) / (variant + '.png')
                frame = cv2.imread(str(path))
                if frame is None:
                    raise ValueError(f'No saved example: {path}')
                data, = db.execute('SELECT detections FROM predictions WHERE image_id = ? AND variant = ?',
                                   (image_id, variant)).fetchone()
                detections = [item for item in json.loads(data) if item['score'] >= .30]
                frame = overlay(frame, detections, labels)
                scale = min(384 / frame.shape[1], 270 / frame.shape[0])
                frame = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
                tile = np.full((302, 396, 3), 245, dtype=np.uint8)
                x = (tile.shape[1] - frame.shape[1]) // 2
                tile[32:32 + frame.shape[0], x:x + frame.shape[1]] = frame
                cv2.putText(tile, f'{image_id} | {TITLES[variant]}', (10, 21),
                            cv2.FONT_HERSHEY_SIMPLEX, .55, (25, 25, 25), 1, cv2.LINE_AA)
                columns.append(tile)
            rows.append(np.hstack(columns))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(args.output), np.vstack(rows)):
        raise OSError(f'Could not write {args.output}')


if __name__ == '__main__':
    main()

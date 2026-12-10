"""Paired COCO val2017 detection and instance segmentation on CPU LiteRT."""

import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stdout
import hashlib
import io
import json
import os
from pathlib import Path
import platform
import sqlite3
import time
import zipfile

# Keep BLAS from competing with the interpreter's worker pool.
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
import cv2
import numpy as np
from ai_edge_litert.interpreter import Interpreter
from pycocotools import mask as coco_mask
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval


ROOT = Path(__file__).resolve().parents[1]
MIRAGE = ROOT / 'android/app/src/main/assets/models/mirage_small_5d_128_fp32.tflite'
SCORE = .05
IOU = .5
TOP_PER_CLASS = 200
MAX_DETECTIONS = 100
MEAN = np.array([103.94, 116.78, 123.68], dtype=np.float32)[:, None, None]
STD = np.array([57.38, 57.12, 58.40], dtype=np.float32)[:, None, None]
HEADS = {(1, 19248, 4), (1, 19248, 81), (1, 19248, 32), (1, 138, 138, 32)}
VARIANTS = ('clean', 'noisy', 'noisy_resize_control', 'mirage')
cv2.setNumThreads(1)


def noisy_image(image, image_id, sigma, seed):
    rng = np.random.default_rng(np.random.SeedSequence([seed, image_id]))
    noise = rng.standard_normal(image.shape, dtype=np.float32) * sigma
    return np.rint(np.clip(image.astype(np.float32) + noise, 0, 255)).astype(np.uint8)


def open_interpreter(model, threads):
    runtime = Interpreter(model_path=str(model), num_threads=threads)
    runtime.allocate_tensors()
    return runtime


class Yolact:
    def __init__(self, directory, threads):
        self.runtime = open_interpreter(directory / 'yolact.tflite', threads)
        self.input, = self.runtime.get_input_details()
        self.outputs = {tuple(row['shape']): row['index'] for row in self.runtime.get_output_details()}
        self.priors = np.fromfile(directory / 'priors.bin', dtype='<f4').reshape(-1, 4)
        self.cuda = None
        if tuple(self.input['shape']) != (1, 3, 550, 550) or set(self.outputs) != HEADS or self.priors.shape != (19248, 4):
            raise ValueError('Unexpected YOLACT tensor shapes or priors')

    @staticmethod
    def preprocess(image):
        resized = cv2.resize(image, (550, 550), interpolation=cv2.INTER_LINEAR)
        return np.ascontiguousarray(((resized.transpose(2, 0, 1).astype(np.float32) - MEAN) / STD)[None])

    def infer(self, tensor):
        if self.cuda is not None:
            start = time.perf_counter()
            heads, _ = self.cuda.run(tensor)
            return {(1, *head.shape): head for head in heads}, time.perf_counter() - start
        self.runtime.set_tensor(self.input['index'], tensor)
        invoke_start = time.perf_counter()
        self.runtime.invoke()
        elapsed = time.perf_counter() - invoke_start
        return {shape: self.runtime.get_tensor(index)[0] for shape, index in self.outputs.items()}, elapsed

    def run(self, image):
        start = time.perf_counter()
        heads, elapsed = self.infer(self.preprocess(image))
        detections = self.decode(heads, *image.shape[:2])
        return detections, elapsed, time.perf_counter() - start

    def decode(self, heads, height, width):
        loc, conf, coeff, proto = (heads[shape] for shape in ((1, 19248, 4), (1, 19248, 81), (1, 19248, 32), (1, 138, 138, 32)))
        if not all(np.isfinite(x).all() for x in heads.values()):
            raise ValueError('Nonfinite YOLACT outputs')
        if abs(float(conf[0].sum()) - 1) > .001:
            raise ValueError('Expected post-softmax confidence probabilities')
        center = self.priors[:, :2] + loc[:, :2] * .1 * self.priors[:, 2:]
        half = self.priors[:, 2:] * np.exp(loc[:, 2:] * .2) / 2
        boxes = np.concatenate([center - half, center + half], axis=1)
        detections = fast_nms(boxes, conf[:, 1:])
        results = []
        if detections:
            indices = np.array([item[2] for item in detections])
            logits = (proto.reshape(-1, 32) @ coeff[indices].T).reshape(138, 138, -1)
            masks = 1 / (1 + np.exp(-np.clip(logits, -80, 80)))
            axis = np.arange(138)
            for j, (score, cls, anchor) in enumerate(detections):
                x1, y1, x2, y2 = np.clip(boxes[anchor], 0, 1)
                crop_x = (axis >= x1 * 138 - 1) & (axis < x2 * 138 + 1)
                crop_y = (axis >= y1 * 138 - 1) & (axis < y2 * 138 + 1)
                cropped = masks[:, :, j] * (crop_y[:, None] & crop_x[None, :])
                mask = cv2.resize(cropped, (width, height), interpolation=cv2.INTER_LINEAR) > .5
                encoded = coco_mask.encode(np.asfortranarray(mask, dtype=np.uint8))
                encoded['counts'] = encoded['counts'].decode('ascii')
                results.append({'class_index': cls, 'score': score, 'bbox': [float(v) for v in
                                (x1 * width, y1 * height, (x2 - x1) * width, (y2 - y1) * height)],
                                'segmentation': encoded})
        return results


def fast_nms(boxes, scores):
    """Classwise Fast NMS, retaining low-confidence candidates for COCO AP."""
    anchors, classes = np.nonzero(scores > SCORE)
    confidence = scores[anchors, classes]
    result = []
    for cls in np.unique(classes):
        select = np.flatnonzero(classes == cls)
        select = select[np.argsort(-confidence[select], kind='stable')[:TOP_PER_CLASS]]
        ids = anchors[select]
        b = boxes[ids]
        areas = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
        wh = np.maximum(np.minimum(b[:, None, 2:], b[None, :, 2:]) -
                        np.maximum(b[:, None, :2], b[None, :, :2]), 0)
        intersection = wh[:, :, 0] * wh[:, :, 1]
        ious = intersection / np.maximum(areas[:, None] + areas - intersection, 1e-12)
        keep = np.triu(ious, k=1).max(axis=0) <= IOU
        result.extend((float(confidence[i]), int(cls), int(k)) for i, k in zip(select[keep], ids[keep]))
    return sorted(result, key=lambda row: (-row[0], row[1], row[2]))[:MAX_DETECTIONS]


def resize_for_restoration(bgr, max_edge):
    height, width = bgr.shape[:2]
    if max_edge == 0 or max(height, width) <= max_edge:
        return bgr
    scale = max_edge / max(height, width)
    size = max(1, round(width * scale)), max(1, round(height * scale))
    return cv2.resize(bgr, size, interpolation=cv2.INTER_LINEAR)


class Mirage:
    def __init__(self, threads):
        self.runtime = open_interpreter(MIRAGE, threads)
        self.input, = self.runtime.get_input_details()
        self.output, = self.runtime.get_output_details()
        if tuple(self.input['shape']) != (1, 128, 128, 3) or tuple(self.output['shape']) != (1, 128, 128, 3):
            raise ValueError('Expected the validated 128x128 MIRAGE model')

    def run(self, bgr):
        height, width = bgr.shape[:2]
        rgb = bgr[:, :, ::-1]
        padded = np.pad(rgb, ((0, max(0, 128 - height)), (0, max(0, 128 - width)), (0, 0)), mode='edge')
        accumulated = np.zeros_like(padded, dtype=np.float32)
        weight = np.zeros(padded.shape[:2], dtype=np.float32)
        ramp = np.minimum(np.minimum(np.arange(128) + 1, 128 - np.arange(128)), 32) / 32
        window = (ramp[:, None] * ramp[None, :]).astype(np.float32)
        positions = lambda n: list(range(0, n - 128, 96)) + [n - 128]
        for y in positions(padded.shape[0]):
            for x in positions(padded.shape[1]):
                patch = np.s_[y:y + 128, x:x + 128]
                tensor = padded[patch].astype(np.float32)[None] / np.float32(255)
                self.runtime.set_tensor(self.input['index'], tensor)
                self.runtime.invoke()
                output = self.runtime.get_tensor(self.output['index'])[0]
                accumulated[patch] += output * window[:, :, None]
                weight[patch] += window
        restored = accumulated[:height, :width] / weight[:height, :width, None]
        return np.rint(np.clip(restored[:, :, ::-1], 0, 1) * 255).astype(np.uint8)


def score_coco(coco, ids, predictions, kind):
    submitted = [{key: v for key, v in row.items() if key != ('bbox' if kind == 'segm' else 'segmentation')}
                 for row in predictions]
    with redirect_stdout(io.StringIO()):
        if submitted:
            result = coco.loadRes(submitted)
        else:
            result = COCO()
            result.dataset = {'images': coco.loadImgs(ids), 'categories': list(coco.cats.values()), 'annotations': []}
            result.createIndex()
        evaluator = COCOeval(coco, result, kind)
        evaluator.params.imgIds = ids
        evaluator.evaluate()
        evaluator.accumulate()
        evaluator.summarize()
    return {name: round(float(value) * 100, 4) if value >= 0 else None for name, value in
            zip(('AP', 'AP50', 'AP75', 'AP_small', 'AP_medium', 'AP_large', 'AR1', 'AR10', 'AR100',
                 'AR_small', 'AR_medium', 'AR_large'), evaluator.stats)}


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--limit', type=int, default=5000)
    parser.add_argument('--sample-seed', type=int, default=417)
    parser.add_argument('--noise-seed', type=int, default=20261207)
    parser.add_argument('--sigma', type=float, default=25)
    parser.add_argument('--restore', action='store_true')
    parser.add_argument('--restore-max-edge', type=int, default=256, help='Max edge before restoration; 0 keeps native resolution')
    parser.add_argument('--save-examples', type=int, default=0)
    parser.add_argument('--backend', choices=('litert', 'cuda'), default='litert')
    parser.add_argument('--decode-workers', type=int, default=1, help='Pipeline CPU decode for the CUDA clean/noisy run')
    args = parser.parse_args()
    if not (1 <= args.limit <= 5000 and args.threads >= 1 and np.isfinite(args.sigma) and args.sigma >= 0 and args.restore_max_edge >= 0):
        parser.error('Invalid limit, thread count or sigma')
    if args.decode_workers < 1 or (args.decode_workers > 1 and (args.backend != 'cuda' or args.restore or args.save_examples)):
        parser.error('Pipelined decode requires a CUDA clean/noisy run without saved examples')
    args.output.mkdir(parents=True, exist_ok=True)
    coco = COCO(str(args.data / 'instances_val2017.json'))
    categories = sorted(coco.getCatIds())
    if len(categories) != 80 or len(coco.imgs) != 5000:
        raise ValueError('Expected official COCO val2017 instances')
    order = np.random.default_rng(args.sample_seed).permutation(sorted(coco.imgs))
    ids = [int(image_id) for image_id in order[:args.limit]]
    variants = VARIANTS if args.restore else VARIANTS[:2]
    if args.restore and args.restore_max_edge == 0:
        variants = (*VARIANTS[:2], 'mirage')
    sources = json.loads((args.data / 'sources.json').read_text())
    config = {'setting_version': 1, 'dataset': 'COCO val2017', 'ids': ids, 'noise_sigma_8bit': args.sigma,
              'noise_seed': args.noise_seed, 'sample_seed': args.sample_seed, 'threads': args.threads,
              'score_threshold': SCORE, 'fast_nms_iou': IOU, 'top_per_class': TOP_PER_CLASS,
              'max_detections_per_image': MAX_DETECTIONS, 'yolact': sources,
              'variants': list(variants), 'mirage_sha256': digest(MIRAGE) if args.restore else None}
    if args.restore and args.restore_max_edge != 256:
        config['restore_max_edge'] = args.restore_max_edge
    detector = Yolact(args.data, args.threads)
    if args.backend == 'cuda':
        from yolact_cuda import CudaYolact
        checks = []
        with zipfile.ZipFile(args.data / 'val2017.zip') as archive:
            for image_id in ids[:3]:
                name = coco.imgs[image_id]['file_name']
                pixels = cv2.imdecode(np.frombuffer(archive.read('val2017/' + name), dtype=np.uint8),
                                      cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
                for label, image in [('clean', pixels), ('noisy', noisy_image(pixels, image_id, args.sigma, args.noise_seed))]:
                    checks.append((f'{image_id}/{label}', detector.preprocess(image)))
        detector.cuda = CudaYolact(args.data, detector, checks, digest)
        # Evidence has measured float values and stays separate from the resume key.
        config['backend'] = {'name': 'PyTorch CUDA FP32', **{k: v for k, v in detector.cuda.evidence.items() if k != 'parity'}}
        (args.output / 'cuda-parity.json').write_text(json.dumps(detector.cuda.evidence, indent=2) + '\n', encoding='utf-8')
    db = sqlite3.connect(args.output / 'predictions.sqlite')
    db.execute('CREATE TABLE IF NOT EXISTS config (value TEXT NOT NULL)')
    previous = db.execute('SELECT value FROM config').fetchone()
    if previous and json.loads(previous[0]) != config:
        raise ValueError('Output directory has a different configuration')
    if not previous:
        db.execute('INSERT INTO config VALUES (?)', (json.dumps(config),))
    db.execute('CREATE TABLE IF NOT EXISTS predictions (image_id INTEGER, variant TEXT, detections TEXT, invoke_s REAL, yolact_s REAL, restore_s REAL, PRIMARY KEY (image_id, variant))')
    db.commit()
    mirage = Mirage(args.threads) if args.restore else None
    completed = {row[0] for row in db.execute('SELECT image_id FROM predictions GROUP BY image_id HAVING COUNT(*) = ?', (len(variants),))}
    per_run = time.monotonic()
    processed = 0
    pending = deque()

    def store(index, image_id, predictions, restoration):
        nonlocal processed
        rows = []
        for variant, (detections, invoke, elapsed) in predictions.items():
            for row in detections:
                row.update(image_id=image_id, category_id=categories[row.pop('class_index')])
            rows.append((image_id, variant, json.dumps(detections, separators=(',', ':')), invoke, elapsed,
                         restoration if variant == 'mirage' else 0.))
        with db:
            db.executemany('INSERT OR REPLACE INTO predictions VALUES (?, ?, ?, ?, ?, ?)', rows)
        processed += 1
        if processed < 4 or processed % 100 == 0 or index + 1 == len(ids):
            print(f'{index + 1}/{len(ids)} paired images, {(time.monotonic()-per_run)/processed:.2f}s per pair/group in this run', flush=True)

    def decode(heads, height, width, invoke, prepare):
        start = time.perf_counter()
        detections = detector.decode(heads, height, width)
        return detections, invoke, prepare + time.perf_counter() - start

    def drain_one():
        index, image_id, jobs = pending.popleft()
        store(index, image_id, {condition: job.result() for condition, job in jobs.items()}, 0)

    with zipfile.ZipFile(args.data / 'val2017.zip') as images, ThreadPoolExecutor(max_workers=args.decode_workers) as pool:
        for index, image_id in enumerate(ids):
            if image_id in completed:
                continue
            info = coco.imgs[image_id]
            content = images.read('val2017/' + info['file_name'])
            clean = cv2.imdecode(np.frombuffer(content, dtype=np.uint8), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
            if clean is None or clean.shape[:2] != (info['height'], info['width']):
                raise ValueError(f'Wrong JPEG dimensions for COCO image {image_id}')
            noisy = noisy_image(clean, image_id, args.sigma, args.noise_seed)
            frames = {'clean': clean, 'noisy': noisy}
            restoration = 0.
            if mirage:
                small = resize_for_restoration(noisy, args.restore_max_edge)
                size = info['width'], info['height']
                if 'noisy_resize_control' in variants:
                    frames['noisy_resize_control'] = cv2.resize(small, size, interpolation=cv2.INTER_LINEAR)
                start = time.perf_counter()
                result = mirage.run(small)
                frames['mirage'] = result if small is noisy else cv2.resize(result, size, interpolation=cv2.INTER_LINEAR)
                restoration = time.perf_counter() - start
            if args.decode_workers > 1:
                jobs = {}
                for variant, frame in frames.items():
                    start = time.perf_counter()
                    heads, invoke = detector.infer(detector.preprocess(frame))
                    jobs[variant] = pool.submit(decode, heads, *frame.shape[:2], invoke, time.perf_counter() - start)
                pending.append((index, image_id, jobs))
                if len(pending) >= args.decode_workers * 2:
                    drain_one()
                continue
            predictions = {}
            for variant, image in frames.items():
                predictions[variant] = detector.run(image)
                if index < args.save_examples:
                    directory = args.output / 'examples' / str(image_id)
                    directory.mkdir(parents=True, exist_ok=True)
                    if not cv2.imwrite(str(directory / (variant + '.png')), image):
                        raise OSError('Could not save example image')
            store(index, image_id, predictions, restoration)
        while pending:
            drain_one()
    report = {**config, 'host': platform.platform(), 'metrics': {}, 'evaluation_scope':
              'COCO AP in points (0–100). AP averages IoU thresholds .50:.95. Batch 1, FP32.'}
    if detector.cuda is not None:
        report['raw_head_parity'] = detector.cuda.evidence['parity']
    else:
        report['backend'] = {'name': 'LiteRT CPU FP32'}
    for variant in variants:
        rows = db.execute('SELECT detections, invoke_s, yolact_s, restore_s FROM predictions WHERE variant = ?', (variant,)).fetchall()
        if len(rows) != len(ids):
            raise ValueError(f'Incomplete predictions for {variant}')
        detections = [item for row in rows for item in json.loads(row[0])]
        times = np.array([row[1:] for row in rows])
        report['metrics'][variant] = {'bbox': score_coco(coco, ids, detections, 'bbox'),
                                     'segm': score_coco(coco, ids, detections, 'segm'),
                                     'detections': len(detections), 'invoke_median_ms': round(float(np.median(times[:, 0])) * 1000, 2),
                                     'yolact_pipeline_median_ms': round(float(np.median(times[:, 1])) * 1000, 2),
                                     'mirage_stage_median_ms': round(float(np.median(times[:, 2])) * 1000, 2)}
        print(variant, report['metrics'][variant], flush=True)
    (args.output / 'results.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    db.close()


if __name__ == '__main__':
    main()

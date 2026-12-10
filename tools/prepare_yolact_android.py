"""Prepare YOLACT plus paired COCO PNGs for the optional benchmark APK."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sqlite3


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', required=True, type=Path)
    parser.add_argument('--pilot', required=True, type=Path)
    parser.add_argument('--assets', required=True, type=Path)
    args = parser.parse_args()
    target = args.assets / 'yolact'
    target.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(args.pilot / 'predictions.sqlite') as db:
        config = json.loads(db.execute('SELECT value FROM config').fetchone()[0])
    ids = config['ids'][:3]
    if len(ids) != 3 or not config['mirage_sha256'] or config.get('restore_max_edge') != 0:
        raise ValueError('Expected three examples from a native-resolution MIRAGE pilot')
    model_dir = args.assets / 'models'
    model_dir.mkdir(exist_ok=True)
    model_source = Path(__file__).resolve().parents[1] / 'android/app/src/main/assets/models'
    mirage = model_source / 'mirage_small_5d_128_fp32.tflite'
    with mirage.open('rb') as stream:
        if hashlib.file_digest(stream, 'sha256').hexdigest() != config['mirage_sha256']:
            raise ValueError('MIRAGE hash differs from the pilot configuration')
    shutil.copyfile(mirage, model_dir / mirage.name)
    golden = model_source / (mirage.name + '.output.f32')
    shutil.copyfile(golden, model_dir / golden.name)
    categories = json.loads((args.data / 'instances_val2017.json').read_text(encoding='utf-8'))['categories']
    manifest = {'sample_ids': ids, 'categories': sorted(categories, key=lambda item: item['id']),
                'noise_sigma_8bit': config['noise_sigma_8bit'], 'noise_seed': config['noise_seed'],
                'variants': config['variants'], 'restore_max_edge': config['restore_max_edge'],
                'mirage_sha256': config['mirage_sha256'], 'score_threshold': config['score_threshold'],
                'yolact_sha256': config['yolact']['files']['yolact.tflite']['sha256'],
                'priors_sha256': config['yolact']['files']['priors.bin']['sha256'], 'examples': {}}
    for name in ('yolact.tflite', 'priors.bin'):
        source = args.data / name
        with source.open('rb') as stream:
            if hashlib.file_digest(stream, 'sha256').hexdigest() != config['yolact']['files'][name]['sha256']:
                raise ValueError(f'Unexpected file hash for {name}')
        shutil.copyfile(source, target / name)
    for image_id in ids:
        directory = target / 'examples' / str(image_id)
        directory.mkdir(parents=True, exist_ok=True)
        hashes = {}
        for name in ('clean', 'noisy'):
            path = args.pilot / 'examples' / str(image_id) / (name + '.png')
            content = path.read_bytes()
            (directory / path.name).write_bytes(content)
            hashes[path.name] = hashlib.sha256(content).hexdigest()
        manifest['examples'][str(image_id)] = hashes
    manifest['experiment_sha256'] = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
    (target / 'examples.json').write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')
    print('Bundled COCO sample IDs:', ids)


if __name__ == '__main__':
    main()

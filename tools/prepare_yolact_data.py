"""Download the COCO validation archives and the pinned LiteRT YOLACT export."""

import argparse
import concurrent.futures
import hashlib
import json
from pathlib import Path
import shutil
import time
import urllib.request
import zipfile


MODEL_REPO = 'https://huggingface.co/litert-community/YOLACT-ResNet50-LiteRT'
MODEL_REVISION = '3ecb14b9c4635cd87b515e1d12201c2c1631e19c'
COCO = 'https://s3.amazonaws.com/images.cocodataset.org'
CUDA_SOURCE = '902073d414728280b496c5f0a59a8e8285b3c13c'
CUDA_WEIGHTS_REVISION = '5c7479044b53b9b6372ad1ee6862f264350e3b8b'


def download(url, target, size=None, digest=None):
    if target.exists() and (size is None or target.stat().st_size == size):
        with target.open('rb') as stream:
            checksum = hashlib.file_digest(stream, 'sha256').hexdigest()
        if digest is None or checksum == digest:
            return checksum
    partial = target.with_suffix(target.suffix + '.part')
    for attempt in range(3):
        try:
            print(f'Downloading {target.name}', flush=True)
            request = urllib.request.Request(url, headers={'User-Agent': 'ProjectIII-COCO-eval'})
            if target.name == 'val2017.zip':
                download_ranges(url, partial, size)
            else:
                with urllib.request.urlopen(request, timeout=60) as source, partial.open('wb') as output:
                    shutil.copyfileobj(source, output, length=1024 * 1024)
            if size is not None and partial.stat().st_size != size:
                raise ValueError(f'Unexpected size for {target.name}: {partial.stat().st_size}')
            with partial.open('rb') as stream:
                checksum = hashlib.file_digest(stream, 'sha256').hexdigest()
            if digest is not None and checksum != digest:
                raise ValueError(f'Unexpected SHA256 for {target.name}')
            partial.replace(target)
            print(f'Ready {target.name}: {target.stat().st_size:,} bytes', flush=True)
            return checksum
        except (OSError, ValueError) as error:
            if attempt == 2:
                raise
            print(f'{target.name}: {error}; retrying', flush=True)
            time.sleep(2 ** attempt)


def download_ranges(url, target, size):
    """Fetch the large validation archive in verified HTTP ranges."""
    chunk_size = 8 * 1024 * 1024
    with target.open('wb') as output:
        output.truncate(size)
    ranges = [(offset, min(offset + chunk_size, size) - 1) for offset in range(0, size, chunk_size)]

    def fetch(bounds):
        first, last = bounds
        # Distinct request URLs also keep range responses separate on proxies.
        request = urllib.request.Request(f'{url}?part={first}', headers={'Range': f'bytes={first}-{last}'})
        for attempt in range(4):
            try:
                with urllib.request.urlopen(request, timeout=25) as response:
                    if response.status != 206 or response.headers['Content-Range'] != f'bytes {first}-{last}/{size}':
                        raise ValueError(f'Invalid Content-Range for offset {first}')
                    data = response.read(last - first + 1)
                if len(data) != last - first + 1:
                    raise ValueError(f'Truncated range for offset {first}')
                with target.open('r+b', buffering=0) as output:
                    output.seek(first)
                    output.write(data)
                return
            except (OSError, ValueError):
                if attempt == 3:
                    raise
                time.sleep(2 ** attempt)

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        futures = [pool.submit(fetch, bounds) for bounds in ranges]
        for index, future in enumerate(concurrent.futures.as_completed(futures), 1):
            future.result()
            if index % 10 == 0 or index == len(futures):
                print(f'COCO archive ranges: {index}/{len(futures)}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('data_dir', type=Path)
    parser.add_argument('--revision', default=MODEL_REVISION)
    parser.add_argument('--with-cuda', action='store_true', help='Also fetch the upstream PyTorch source and checkpoint')
    args = parser.parse_args()
    root = args.data_dir
    root.mkdir(parents=True, exist_ok=True)
    api = MODEL_REPO.replace('huggingface.co/', 'huggingface.co/api/models/')
    with urllib.request.urlopen(f'{api}/revision/{args.revision}?blobs=true', timeout=60) as response:
        model = json.load(response)
    revision = model['sha']
    names = ['yolact.tflite', 'priors.bin']
    artifacts = {file['rfilename']: file for file in model['siblings']}
    downloads = {
        name: (f'{MODEL_REPO}/resolve/{revision}/{name}', artifacts[name].get('size'),
               artifacts[name].get('lfs', {}).get('sha256')) for name in names
    }
    downloads.update({
        'val2017.zip': (f'{COCO}/zips/val2017.zip', 815585330,
                        '4f7e2ccb2866ec5041993c9cf2a952bbed69647b115d0f74da7ce8f4bef82f05'),
        'annotations_trainval2017.zip': (f'{COCO}/annotations/annotations_trainval2017.zip', 252907541,
                                        '113a836d90195ee1f884e704da6304dfaaecff1f023f49b6ca93c4aaae470268'),
    })
    def fetch(item):
        name, (url, size, checksum) = item
        return name, {'source': url, 'sha256': download(url, root / name, size, checksum)}
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        files = dict(pool.map(fetch, downloads.items()))
    with zipfile.ZipFile(root / 'annotations_trainval2017.zip') as archive:
        annotations = archive.read('annotations/instances_val2017.json')
    if len(json.loads(annotations)['images']) != 5000:
        raise ValueError('Expected 5,000 COCO val2017 images')
    with zipfile.ZipFile(root / 'val2017.zip') as archive:
        if sum(name.endswith('.jpg') for name in archive.namelist()) != 5000:
            raise ValueError('Expected 5,000 COCO val2017 JPEG files')
    (root / 'instances_val2017.json').write_bytes(annotations)
    (root / 'sources.json').write_text(json.dumps({'yolact_revision': revision, 'files': files}, indent=2) + '\n')
    if args.with_cuda:
        source_zip = root / 'yolact-source.zip'
        download(f'https://codeload.github.com/dbolya/yolact/zip/{CUDA_SOURCE}', source_zip)
        with zipfile.ZipFile(source_zip) as archive:
            for name in archive.namelist():
                item = Path(name)
                if item.is_absolute() or '..' in item.parts or item.parts[0] != f'yolact-{CUDA_SOURCE}':
                    raise ValueError(f'Unexpected source archive member: {name}')
            archive.extractall(root)
        name = 'yolact_resnet50_54_800000.pth'
        download(f'https://huggingface.co/dbolya/yolact-resnet50/resolve/{CUDA_WEIGHTS_REVISION}/{name}',
                 root / name, 127300392, 'c12bb7a7e0343281db7f1407b376970bb52651f121d0b60bc4a49207acb6d6d7')


if __name__ == '__main__':
    main()

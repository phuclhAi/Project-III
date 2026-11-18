"""Fetch only author-linked checkpoints, and keep provenance and SHA256."""
from pathlib import Path
import argparse
import hashlib
import json
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / '.tools/python'))
import gdown

FILES = {
    'mirage-small-5d': ('MIRAGE', '13C-eso1XB5VlTUCmubzrEAB4b_aSsHzb', 'mirage_small_5d.ckpt'),
    'mirage-tiny-5d': ('MIRAGE', '1GNjqXsVE7uik5wWpnuPAzC-C05S9DpgO', 'mirage_tiny_5d.ckpt'),
    'vlunet': ('VLU-Net', '1214SfTO5LDMr3Ck_aVVUuZhuqhteMJ7P', 'vlunet_pretrained.7z'),
    'cyclicprompt': ('CyclicPrompt', '1S7RLqnwhNG1cdwvDmAyrsbWaQ1F57XOg', 'cyclicprompt_weights.zip'),
    # DSwinIR README links this checkpoint for SINGLE TASK Rain100L only.
    'dswinir-single-rain': ('DSwinIR', '1yQcnuRUepg9NW5DVh3MmBFlA-H1r7y7E', 'dswinir_single_rain.pth'),
}
FOLDERS = {
    'baryir': ('BaryIR', '1OyGS4UNvLcVPmHPAKwkVw6ryBm9mRIuU'),
    'dfpir': ('DFPIR', '15bOk4xrsK1b3nIu3-OzUj4O_ZssdFN5Y'),
}

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('models', nargs='+', choices=[*FILES, *FOLDERS])
    args = parser.parse_args()
    record_path = ROOT / 'research/weight-downloads.json'
    records = json.loads(record_path.read_text(encoding='utf-8')) if record_path.exists() else {}
    for key in args.models:
        row = {'status': 'failed'}
        try:
            if key in FILES:
                name, file_id, filename = FILES[key]
                out = ROOT / 'models' / name / filename
                out.parent.mkdir(parents=True, exist_ok=True)
                row['source'] = f'https://drive.google.com/file/d/{file_id}/view'
                if key == 'vlunet' and not out.exists() and shutil.disk_usage(ROOT).free < 6_550_000_000 + 2 * 1024**3:
                    raise RuntimeError('VLU-Net archive is about 6.55 GB; need archive size plus 2 GiB free reserve. Download/extract it on Colab or a larger disk.')
                result = str(out) if out.exists() else gdown.download(id=file_id, output=str(out), quiet=False, use_cookies=False)
                if not result: raise RuntimeError('No file returned by Google Drive')
                files = [out]
            else:
                name, folder_id = FOLDERS[key]
                out = ROOT / 'models' / name
                row['source'] = f'https://drive.google.com/drive/folders/{folder_id}'
                files = [Path(p) for p in gdown.download_folder(url=row['source'], output=str(out), quiet=False, use_cookies=False, remaining_ok=False)]
            details = []
            for path in files:
                with path.open('rb') as f:
                    prefix = f.read(128).lstrip().lower()
                    if prefix.startswith((b'<!doctype html', b'<html')):
                        raise RuntimeError(f'HTML received instead of weights: {path}')
                    f.seek(0)
                    digest = hashlib.file_digest(f, 'sha256').hexdigest()
                details.append({'path': str(path.relative_to(ROOT)), 'bytes': path.stat().st_size, 'sha256': digest})
            row.update(status='downloaded', files=details)
        except Exception as error:
            row['error'] = str(error)
            print(key, 'FAILED:', error, flush=True)
        records[key] = row
        record_path.write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding='utf-8')

if __name__ == '__main__':
    main()

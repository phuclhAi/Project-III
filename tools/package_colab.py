"""Build a small, reproducible Colab input bundle, excluding model weights."""
from pathlib import Path
import json
import zipfile

ROOT = Path(__file__).resolve().parents[1]

def cell(kind, text):
    result = {'cell_type': kind, 'metadata': {}, 'source': text.splitlines(keepends=True)}
    if kind == 'code': result.update(execution_count=None, outputs=[])
    return result

cells = [
cell('markdown', '''# MIRAGE 5 tác vụ → TFLite → Android

Notebook dùng checkpoint chính thức của MIRAGE Small (khoảng 10M tham số).
Chạy CPU là đủ; không cần chọn GPU trả phí. Bắt đầu ở 128×128, FP32.
Chỉ xuất file tải về khi ba phép so sánh PyTorch/TFLite đạt ngưỡng sai lệch.

Tải `artifacts/colab-input.zip` lên ở ô đầu. Các mô hình còn lại có tình trạng
và trở ngại riêng trong `research/MODELS.md`; notebook này chỉ chuyển MIRAGE.
'''),
cell('code', '''from google.colab import files
from pathlib import Path
import os, sys, subprocess, zipfile, json
uploaded = files.upload()
bundle_name = next(name for name in uploaded if name.endswith('.zip'))
ROOT = Path('/content/ir-project')
ROOT.mkdir(exist_ok=True)
with zipfile.ZipFile(bundle_name) as archive:
    for name in archive.namelist():
        if not (ROOT / name).resolve().is_relative_to(ROOT.resolve()):
            raise ValueError('Unsafe zip path')
    archive.extractall(ROOT)
os.chdir(ROOT)
print(ROOT)
'''),
cell('code', '''# Giữ Python riêng để tránh xung đột với các thư viện cài sẵn của Colab.
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'uv==0.9.9', 'gdown==5.2.0'], check=True)
ENV = '/content/ir-env'
PY = ENV + '/bin/python'
subprocess.run(['uv', 'venv', '--python', '3.11', ENV], check=True)
subprocess.run(['uv', 'pip', 'install', '--python', PY, '--index-url',
                'https://download.pytorch.org/whl/cpu', 'torch==2.9.1'], check=True)
subprocess.run(['uv', 'pip', 'install', '--python', PY, '--index-strategy', 'unsafe-best-match',
                '--extra-index-url', 'https://download.pytorch.org/whl/cpu',
                '-r', 'tools/requirements-conversion.txt'], check=True)
'''),
cell('code', '''# File trained do chính tác giả liên kết; không huấn luyện lại.
subprocess.run([sys.executable, 'tools/download_weights.py', 'mirage-small-5d'], check=True)
record = json.loads(Path('research/weight-downloads.json').read_text())
assert record['mirage-small-5d']['status'] == 'downloaded', record
'''),
cell('code', '''# RGB [0,1], NHWC, một đầu vào và một đầu ra; đầu ra giữ float32.
subprocess.run([PY, 'tools/export_mirage.py', '--variant', 'small', '--size', '128'], check=True)
report = json.loads(Path('artifacts/mirage_small_5d_128_fp32.json').read_text())
assert report['status'] == 'converted_and_parity_passed', report
print(json.dumps(report, indent=2))
'''),
cell('code', '''# Tải .tflite, golden output PyTorch và báo cáo kiểm tra.
archive_path = Path('/content/MIRAGE_TFLite.zip')
with zipfile.ZipFile(archive_path, 'w', compression=zipfile.ZIP_DEFLATED) as archive:
    for path in Path('artifacts').glob('mirage_small_5d_128_fp32*'):
        archive.write(path, path.name)
files.download(str(archive_path))
print('Giải nén; chép .tflite sang điện thoại và bấm Nhập mô hình trong IR Lab.')
''')]

for number, item in enumerate(cells):
    item['id'] = f'ir-cell-{number:02d}'

notebook = {'cells': cells, 'metadata': {'colab': {'name': 'MIRAGE_to_TFLite.ipynb'},
    'kernelspec': {'display_name': 'Python 3', 'name': 'python3'},
    'language_info': {'name': 'python'}}, 'nbformat': 4, 'nbformat_minor': 5}
(ROOT / 'colab').mkdir(exist_ok=True)
(ROOT / 'colab/MIRAGE_to_TFLite.ipynb').write_text(json.dumps(notebook, ensure_ascii=False, indent=2), encoding='utf-8')

include = ['tools/export_mirage.py', 'tools/download_weights.py', 'tools/requirements-conversion.txt',
           'third_party/MIRAGE/net/mirage_small.py', 'third_party/MIRAGE/net/mirage_tiny.py',
           'third_party/MIRAGE/LICENSE', 'third_party/MIRAGE/README.md', 'research/source-lock.json',
           'research/MODELS.md']
(ROOT / 'artifacts').mkdir(exist_ok=True)
with zipfile.ZipFile(ROOT / 'artifacts/colab-input.zip', 'w', compression=zipfile.ZIP_DEFLATED) as archive:
    for relative in include:
        path = ROOT / relative
        if path.exists(): archive.write(path, relative)
print('Created colab/MIRAGE_to_TFLite.ipynb and artifacts/colab-input.zip')

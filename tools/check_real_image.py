"""Additional PyTorch/LiteRT parity check on an author-supplied hazy image."""
from collections import Counter
from pathlib import Path
import json
import numpy as np
from PIL import Image
import torch
from ai_edge_litert.interpreter import Interpreter
from export_mirage import ROOT, AndroidRGB, load_model, sha256

source = ROOT / 'third_party/Cat-AIR/static/images/compare/haze_input.jpg'
if not source.exists():
    raise FileNotFoundError('This local extra check needs the downloaded Cat-AIR website image.')
size = 128
image = Image.open(source).convert('RGB')
side = min(image.size)
left, top = (image.width - side) // 2, (image.height - side) // 2
crop = image.crop((left, top, left + side, top + side)).resize((size, size), Image.Resampling.BILINEAR)
x = np.asarray(crop, dtype=np.float32)[None] / np.float32(255)
torch.set_num_threads(4)
model, _ = load_model('small', ROOT / 'models/MIRAGE/mirage_small_5d.ckpt')
with torch.inference_mode():
    expected = AndroidRGB(model).eval()(torch.from_numpy(x)).numpy()
path = ROOT / 'artifacts/mirage_small_5d_128_fp32.tflite'
interpreter = Interpreter(model_path=str(path), num_threads=4)
interpreter.allocate_tensors()
interpreter.set_tensor(interpreter.get_input_details()[0]['index'], x)
interpreter.invoke()
actual = interpreter.get_tensor(interpreter.get_output_details()[0]['index'])
delta = np.abs(actual - expected)
report = {
    'input_source': 'https://github.com/kongwanbianjinyu/Cat-AIR/blob/main/static/images/compare/haze_input.jpg',
    'input_sha256': sha256(source), 'tflite_sha256': sha256(path),
    'preprocessing': 'RGB, center square crop, bilinear resize to 128, divide by 255',
    'max_abs_error': float(delta.max()), 'mae': float(delta.mean()),
    'passed': bool(np.isfinite(actual).all() and delta.max() <= 0.002 and delta.mean() <= 0.0005),
    'operators': dict(Counter(op['op_name'] for op in interpreter._get_ops_details())),
    'quality_metrics': 'Ground truth not used; runtime parity only, no PSNR/SSIM evaluation.',
}
(ROOT / 'artifacts/real-image-parity.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
crop.save(ROOT / 'artifacts/example-input-128.png')
Image.fromarray(np.round(np.clip(actual[0], 0, 1) * 255).astype('uint8')).save(ROOT / 'artifacts/example-restored-128.png')
print(json.dumps(report, indent=2))
if not report['passed']:
    raise RuntimeError('Real-image numerical parity failed')

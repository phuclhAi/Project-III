"""Convert the official BaryIR 5D checkpoint; allowlist reviewed classes only."""
from pathlib import Path
import argparse
import ast
import importlib
import json
import shutil
import sys
import time
import types

import numpy as np
import torch
from export_mirage import ROOT, sha256

def load_baryir(checkpoint):
    source = ROOT / 'third_party/BaryIR/model_bary.py'
    tree = ast.parse(source.read_text(encoding='utf-8'), filename=str(source))
    # save_image is an unused visualization import, unrelated to forward.
    tree.body = [node for node in tree.body if not (isinstance(node, ast.ImportFrom) and node.module == 'torchvision.utils')]
    module = types.ModuleType('model_bary')
    module.__file__ = str(source)
    sys.modules['model_bary'] = module
    exec(compile(tree, str(source), 'exec'), module.__dict__)
    allowed = []
    for name in torch.serialization.get_unsafe_globals_in_checkpoint(checkpoint):
        package, symbol = name.rsplit('.', 1)
        if package == 'model_bary':
            value = getattr(module, symbol)
        elif package.startswith('torch.nn.modules.'):
            value = getattr(importlib.import_module(package), symbol)
        else:
            raise ValueError(f'Unexpected checkpoint global: {name}')
        if not isinstance(value, type) or not issubclass(value, torch.nn.Module):
            raise ValueError(f'Unexpected checkpoint type: {name}')
        allowed.append(value)
    with torch.serialization.safe_globals(allowed):
        ckpt = torch.load(checkpoint, map_location='cpu', weights_only=True)
    trained = ckpt['BaryIR']
    model = module.BaryNet(decoder=True).eval()
    model.load_state_dict(trained.state_dict(), strict=True)
    return model, source

class AndroidBaryIR(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, rgb):
        restored, *_features = self.model(rgb.permute(0, 3, 1, 2).contiguous())
        return restored.permute(0, 2, 3, 1).contiguous()

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--size', type=int, default=128)
    parser.add_argument('--bundle-android', action='store_true')
    args = parser.parse_args()
    if args.size < 16 or args.size % 8: parser.error('Size must be >=16, divisible by 8')
    stem = f'baryir_5d_{args.size}_fp32'
    output = ROOT / 'artifacts'
    output.mkdir(exist_ok=True)
    report = {'model':'BaryIR-5D', 'status':'started', 'input_contract':{'shape':[1,args.size,args.size,3], 'dtype':'float32', 'layout':'NHWC', 'color':'RGB', 'range':[0,1]}, 'parity_tests':[]}
    try:
        torch.set_num_threads(4)
        checkpoint = ROOT / 'models/BaryIR/model_allBaryNet__61_1.0_5D.pt'
        model, source = load_baryir(checkpoint)
        report.update(checkpoint_sha256=sha256(checkpoint), source_sha256=sha256(source), parameters=sum(p.numel() for p in model.parameters()), torch=torch.__version__)
        print('Strict checkpoint load OK:', report['parameters'], flush=True)
        wrapper = AndroidBaryIR(model).eval()
        index = np.arange(args.size**2).reshape(1,args.size,args.size,1)
        golden = ((index*17 + np.arange(3)*73) % 256).astype(np.float32) / np.float32(255)
        samples = [golden, np.random.default_rng(2026).random(golden.shape,dtype=np.float32), np.zeros_like(golden)]
        with torch.inference_mode():
            references = [wrapper(torch.from_numpy(x)).numpy() for x in samples]
        assert all(np.isfinite(y).all() for y in references), 'Non-finite PyTorch output'
        print('PyTorch references OK. Converting…', flush=True)
        import litert_torch
        from ai_edge_litert.interpreter import Interpreter
        start = time.perf_counter()
        converted = litert_torch.convert(wrapper, (torch.from_numpy(golden),))
        path = output / f'{stem}.tflite'
        converted.export(str(path))
        report['conversion_seconds'] = time.perf_counter()-start
        runtime = Interpreter(model_path=str(path), num_threads=4)
        runtime.allocate_tensors()
        inp,out = runtime.get_input_details()[0],runtime.get_output_details()[0]
        assert inp['shape'].tolist()==list(golden.shape)==out['shape'].tolist()
        for i,(x,ref) in enumerate(zip(samples,references)):
            runtime.set_tensor(inp['index'],x)
            runtime.invoke()
            actual = runtime.get_tensor(out['index'])
            error = np.abs(actual-ref)
            row = {'sample':i, 'max_abs_error':float(error.max()), 'mae':float(error.mean()), 'passed':bool(np.isfinite(actual).all() and error.max()<=0.002 and error.mean()<=0.0005)}
            report['parity_tests'].append(row)
            print(row,flush=True)
        assert all(row['passed'] for row in report['parity_tests']), 'Numerical parity failed'
        golden_path = output / f'{stem}.tflite.output.f32'
        references[0].astype('<f4').tofile(golden_path)
        report.update(status='converted_and_parity_passed',bytes=path.stat().st_size,tflite_sha256=sha256(path))
        if args.bundle_android:
            assets = ROOT / 'android/app/src/main/assets/models'
            assets.mkdir(parents=True,exist_ok=True)
            shutil.copy2(path,assets/path.name)
            shutil.copy2(golden_path,assets/golden_path.name)
        print('PASS',path,flush=True)
    except Exception as error:
        report.update(status='failed',error=f'{type(error).__name__}: {error}')
        raise
    finally:
        (output/f'{stem}.json').write_text(json.dumps(report,indent=2),encoding='utf-8')

if __name__ == '__main__':
    main()

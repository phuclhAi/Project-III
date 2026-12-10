"""Run the upstream ResNet50 checkpoint with the raw heads used by the LiteRT export."""

import sys
from unittest.mock import patch

import numpy as np
import torch
from torch import nn


SOURCE_REVISION = '902073d414728280b496c5f0a59a8e8285b3c13c'
WEIGHTS_SHA256 = 'c12bb7a7e0343281db7f1407b376970bb52651f121d0b60bc4a49207acb6d6d7'
KEYS = ('loc', 'conf', 'mask', 'proto')


class CudaYolact:
    def __init__(self, directory, lite, tensors, digest):
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA is unavailable')
        torch.cuda.init()
        path = directory / 'yolact_resnet50_54_800000.pth'
        if digest(path) != WEIGHTS_SHA256:
            raise ValueError('Unexpected upstream YOLACT checkpoint hash')
        source = directory / ('yolact-' + SOURCE_REVISION)
        if not (source / 'yolact.py').is_file():
            raise FileNotFoundError(source)
        sys.path.insert(0, str(source))
        try:
            # The published LiteRT exporter disables the legacy scripted FPN.
            with patch.object(torch.cuda, 'device_count', return_value=2):
                from yolact import Yolact
            from data.config import cfg, set_cfg
            set_cfg('yolact_resnet50_config')
            net = Yolact()
        finally:
            sys.path.remove(str(source))
        weights = torch.load(path, map_location='cpu', weights_only=True)
        for name in list(weights):
            if (name.startswith('backbone.layer') and not name.startswith('backbone.layers')) or (
                    name.startswith('fpn.downsample_layers.') and int(name.split('.')[2]) >= cfg.fpn.num_downsample):
                del weights[name]
        net.load_state_dict(weights, strict=True)
        del weights
        net.detect = lambda outputs, *_: outputs
        net.eval()
        # Prime the legacy anchor factory on CPU. Its own cache migrates the
        # priors to CUDA when the first 550x550 input runs on the GPU.
        torch.set_num_threads(4)
        with torch.inference_mode():
            net(torch.zeros(1, 3, 550, 550))
        self.net = net.to(device='cuda', memory_format=torch.channels_last)
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False
        self.evidence = {'source_revision': SOURCE_REVISION, 'checkpoint_sha256': WEIGHTS_SHA256,
                         'gpu': torch.cuda.get_device_name(), 'torch': torch.__version__, 'parity': []}
        for label, tensor in tensors:
            actual, priors = self.run(tensor, return_priors=True)
            np.testing.assert_allclose(lite.priors, priors, atol=1e-6, rtol=0)
            expected, _ = lite.infer(tensor)
            for key, head in zip(KEYS, actual):
                reference = expected[(1, *head.shape)]
                delta = np.abs(head - reference)
                row = {'input': label, 'head': key, 'mae': float(delta.mean()), 'max': float(delta.max())}
                self.evidence['parity'].append(row)
                if not np.isfinite(head).all() or delta.mean() > .0001 or delta.max() > .003:
                    raise ValueError(f'CUDA output differs from LiteRT: {row}')
            print('CUDA vs LiteRT raw outputs and priors pass:', label, flush=True)

    @torch.inference_mode()
    def run(self, tensor, return_priors=False):
        source = torch.from_numpy(tensor).to(device='cuda', memory_format=torch.channels_last)
        result = self.net(source)
        return ([result[key][0].cpu().numpy() for key in KEYS],
                result['priors'].cpu().numpy() if return_priors else None)

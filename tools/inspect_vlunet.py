"""Inspect author checkpoint contents without executing pickled Python code."""
import json
from pathlib import Path
import torch
from export_mirage import ROOT, sha256

torch.set_num_threads(4)
report={}
for path in (ROOT/'models/VLU-Net/pretrained_ckpt').iterdir():
    print('Loading',path.name,flush=True)
    data=torch.load(path,map_location='cpu',weights_only=True)
    tensors=data.get('state_dict',data.get('learnable_params',data))
    report[path.name]={'bytes':path.stat().st_size,'sha256':sha256(path),'keys':list(data),'tensors':{k:list(v.shape) for k,v in tensors.items() if isinstance(v,torch.Tensor)}}
    print(path.name,len(tensors),'keys',list(data),flush=True)
    del data,tensors
(ROOT/'artifacts/vlunet-checkpoint-inspection.json').write_text(json.dumps(report,indent=2))

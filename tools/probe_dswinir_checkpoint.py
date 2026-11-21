"""Inspect official Rain100L weights; do not substitute them for five-task weights."""
import json
import torch
from export_mirage import ROOT,sha256

def main():
    path=ROOT/'models/DSwinIR/dswinir_single_rain.pth'
    data=torch.load(path,map_location='cpu',weights_only=True)
    state=data.get('params_ema',data.get('params',data.get('state_dict',data)))
    keys=list(state)
    report={'model':'DSwinIR','status':'blocked_missing_matching_five_task_release',
            'available_checkpoint_setting':'single-task Rain100L','checkpoint_sha256':sha256(path),
            'checkpoint_bytes':path.stat().st_size,'checkpoint_top_keys':list(data),
            'parameters_or_buffers':len(state),
            'sample_shapes':{k:list(state[k].shape) for k in keys if 'rpb' in k or 'patch_embed' in k},
            'notes':['The public README explicitly labels this checkpoint single-task Rain100L. It is not a replacement for the five-task Table III checkpoint.',
                     'The public source imports missing basicsr.archs.arch_util.LayerNorm2d and requires NATTEN kernels. No dummy attention is used for deployment.']}
    (ROOT/'research/reports/dswinir-source-checkpoint-probe.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps({k:v for k,v in report.items() if k!='sample_shapes'},indent=2),flush=True)
    print('Example tensors:',list(report['sample_shapes'].items())[:5],flush=True)

if __name__=='__main__':main()

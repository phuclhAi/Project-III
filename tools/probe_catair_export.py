"""Probe the author's Cat-AIR EMA demo without freezing content-dependent routing."""
import importlib.util
import json
import sys
import torch
from export_mirage import ROOT, sha256

def main():
    report={'model':'Cat-AIR official HF EMA demo','status':'started','table_iii_5d_checkpoint_verified':False}
    try:
        torch.set_num_threads(4)
        source=ROOT/'third_party/Cat-AIR-HF/net/mask_spatial_mixer_channel_easyshallow_harddeep_twomore_prompt.py'
        spec=importlib.util.spec_from_file_location('official_catair_demo',source)
        module=importlib.util.module_from_spec(spec)
        sys.modules[spec.name]=module
        spec.loader.exec_module(module)
        model=module.SpatialMixerChannelEasyShallowHardDeepTwoMorePrompt(
            inp_channels=3,out_channels=3,dim=48,num_blocks=[2,4,4,4],num_refinement_blocks=4,
            channel_heads=[1,1,1,1],spatial_heads=[1,2,4,8],overlap_ratio=0.5,dim_head=16,
            ratio=0.5,window_size=8,bias=False,ffn_expansion_factor=2.66,
            LayerNorm_type='WithBias',dual_pixel_task=False,scale=1,prompt=True,hard_ratio=0.5)
        checkpoint=ROOT/'models/Cat-AIR/cat_air_demo.ckpt'
        ckpt=torch.load(checkpoint,map_location='cpu',weights_only=True)
        model.load_state_dict(ckpt['ema_model_state_dict'],strict=True)
        model.eval()
        report.update(strict_checkpoint_loaded=True,source_sha256=sha256(source),checkpoint_sha256=sha256(checkpoint),parameters=sum(p.numel() for p in model.parameters()))
        class RGB(torch.nn.Module):
            def __init__(self,net):
                super().__init__()
                self.net=net
            def forward(self,x):
                y,_masks=self.net(x.permute(0,3,1,2).contiguous(),training=False)
                return y.permute(0,2,3,1).contiguous()
        wrapper=RGB(model).eval()
        sample=torch.rand(1,128,128,3,generator=torch.Generator().manual_seed(2026))
        with torch.inference_mode():
            output=wrapper(sample)
        report.update(pytorch_forward_passed=bool(torch.isfinite(output).all()),output_shape=list(output.shape))
        print('Strict checkpoint and PyTorch forward passed. Probing torch.export…',flush=True)
        torch.export.export(wrapper,(sample,))
        report['status']='torch_export_passed_no_tflite_yet'
    except Exception as error:
        report.update(status='blocked_export',error_type=type(error).__name__,error=str(error)[:6000])
        raise
    finally:
        (ROOT/'artifacts/catair-export-probe.json').write_text(json.dumps(report,indent=2),encoding='utf-8')

if __name__=='__main__':
    main()

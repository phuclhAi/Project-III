"""Locate discrete routing differences between the original demo and TFLite."""
import json
import numpy as np
import flatbuffers
import torch
from torch.nn import functional as F
from ai_edge_litert import schema_py_generated as s
from ai_edge_litert.interpreter import Interpreter
from export_mirage import ROOT
from export_catair import load_model,AndroidCatAIR

def main():
    torch.set_num_threads(4);folder=ROOT/'artifacts';model,_,_=load_model();wrapper=AndroidCatAIR(model).eval()
    native=[];hard=[];original=F.gumbel_softmax
    def capture(*args,**kwargs):
        result=original(*args,**kwargs);hard.append(result.argmax(-1).detach().numpy());return result
    def hook(layer,inputs,output):
        idx=output[0][0].detach().numpy();n=output[0][0].shape[1]+output[0][1].shape[1]
        mask=np.zeros((1,n),dtype=bool);np.put_along_axis(mask,idx,True,axis=1)
        native.append({'selected':mask,'keep':idx.shape[1]})
    for layer in model.modules():
        if layer.__class__.__name__=='PredictorLG':layer.register_forward_hook(hook)
    i=np.arange(128**2).reshape(1,128,128,1);x=((i*17+np.arange(3)*73)%256).astype(np.float32)/np.float32(255)
    F.gumbel_softmax=capture;torch.manual_seed(0)
    try:
        with torch.no_grad():wrapper(torch.from_numpy(x))
    finally:F.gumbel_softmax=original
    del model,wrapper
    path=folder/'catair_demo_seed0_128_fp32_mobile.tflite'
    model=s.ModelT.InitFromObj(s.Model.GetRootAsModel(path.read_bytes(),0));graph=model.subgraphs[0]
    argmax=[];selected=[]
    for op in graph.operators:
        code=model.operatorCodes[op.opcodeIndex].builtinCode;out=int(op.outputs[0]);shape=list(graph.tensors[out].shape)
        if code==s.BuiltinOperator.ARG_MAX:argmax.append(out)
        if code==s.BuiltinOperator.LESS and len(shape)==2 and shape[0]==1 and shape[1] in (9,36,144,576):selected.append(out)
    print('Routing debug tensors',len(argmax),len(selected),len(native),flush=True)
    if (len(argmax),len(selected),len(native))!=(28,28,28):raise ValueError('Unexpected debug tensor count')
    graph.outputs=np.concatenate([graph.outputs,np.asarray(argmax+selected,dtype=np.int32)])
    builder=flatbuffers.Builder(1024);builder.Finish(model.Pack(builder),file_identifier=b'TFL3');content=bytes(builder.Output());del model,builder
    runtime=Interpreter(model_content=content,num_threads=4);runtime.allocate_tensors();runtime.set_tensor(runtime.get_input_details()[0]['index'],x);runtime.invoke()
    rows=[]
    for layer,(ai,si,ref,h) in enumerate(zip(argmax,selected,native,hard)):
        a=runtime.get_tensor(ai);chosen=runtime.get_tensor(si)
        row={'layer':layer,'windows':h.shape[1],'hard_mask_differences':int(np.count_nonzero(a!=h)),
             'native_keep':ref['keep'],'tflite_keep':int(chosen.sum()),'selected_window_differences':int(np.count_nonzero(chosen!=ref['selected']))}
        rows.append(row);print(row,flush=True)
    (folder/'catair-tflite-routing-diagnosis.json').write_text(json.dumps(rows,indent=2)+'\n')

if __name__=='__main__':main()

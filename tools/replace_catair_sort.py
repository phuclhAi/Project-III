"""Lower this exported Cat-AIR's argsorts to portable TFLite TOPK_V2.

Only accepts last-axis sorts with canonical iota indices and unused values.
Integer argsorts are permutations: casting to int32 and negating is exact.
TOPK tie ordering can differ from PyTorch's unstable sort, so this file alone
does not establish equivalence; full native-output validation is mandatory.
"""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
import flatbuffers
from ai_edge_litert import schema_py_generated as s

def main():
    parser=argparse.ArgumentParser();parser.add_argument('source',type=Path);parser.add_argument('output',type=Path)
    args=parser.parse_args();raw=args.source.read_bytes();model=s.ModelT.InitFromObj(s.Model.GetRootAsModel(raw,0))
    graph=model.subgraphs[0];new_ops=[];counts={'ascending_float':0,'ascending_permutation':0}
    def opcode(kind):
        for i,c in enumerate(model.operatorCodes):
            if c.builtinCode==kind and c.version==1:return i
        c=s.OperatorCodeT();c.builtinCode=kind;c.deprecatedBuiltinCode=min(kind,127);c.version=1
        model.operatorCodes.append(c);return len(model.operatorCodes)-1
    def tensor(shape,dtype,name,data=None):
        t=s.TensorT();t.shape=np.asarray(shape,dtype=np.int32);t.type=dtype;t.name=name.encode();t.buffer=0
        if data is not None:
            buffer=s.BufferT();buffer.data=np.frombuffer(data,dtype=np.uint8);model.buffers.append(buffer);t.buffer=len(model.buffers)-1
        graph.tensors.append(t);return len(graph.tensors)-1
    def operator(kind,inputs,outputs,option_type=0,options=None):
        op=s.OperatorT();op.opcodeIndex=opcode(kind);op.inputs=np.asarray(inputs,dtype=np.int32);op.outputs=np.asarray(outputs,dtype=np.int32)
        op.builtinOptionsType=option_type;op.builtinOptions=options;new_ops.append(op)
    def cast(inp,dtype,name):
        before=graph.tensors[inp];out=tensor(before.shape,dtype,name)
        options=s.CastOptionsT();options.inDataType=before.type;options.outDataType=dtype
        operator(s.BuiltinOperator.CAST,[inp],[out],s.BuiltinOptions.CastOptions,options);return out
    for position,op in enumerate(graph.operators):
        if model.operatorCodes[op.opcodeIndex].builtinCode!=s.BuiltinOperator.STABLEHLO_SORT:new_ops.append(op);continue
        options=op.builtinOptions2;value,index=map(int,op.inputs);sorted_value,sorted_index=map(int,op.outputs)
        shape=list(graph.tensors[value].shape);length=shape[-1]
        if options.dimension!=len(shape)-1:raise ValueError('Sort must be along the last axis')
        if any(sorted_value in x.inputs for x in graph.operators) or sorted_value in graph.outputs:raise ValueError('Sorted values are used')
        indices=graph.tensors[index];data=model.buffers[indices.buffer].data
        expected=np.broadcast_to(np.arange(length,dtype='<i8'),shape)
        if data is None or indices.type!=s.TensorType.INT64 or not np.array_equal(np.frombuffer(data.tobytes(),dtype='<i8').reshape(shape),expected):raise ValueError('Noncanonical sort indices')
        comparator=model.subgraphs[options.comparatorSubgraphIndex]
        last=comparator.operators[-1];kind=model.operatorCodes[last.opcodeIndex].builtinCode
        if graph.tensors[value].type==s.TensorType.FLOAT32:
            if kind!=s.BuiltinOperator.STABLEHLO_COMPARE or last.builtinOptions2.comparisonDirection!=s.StablehloComparisonDirection.STABLEHLO_COMPARISON_DIRECTION_LT:raise ValueError('Not an ascending floating-point argsort')
            # The export has already negated descending score keys. Respect the
            # actual comparator in the graph, rather than guessing from PyTorch.
            key=tensor(shape,s.TensorType.FLOAT32,f'sort_{position}_negative_float')
            operator(s.BuiltinOperator.NEG,[value],[key]);counts['ascending_float']+=1
        elif graph.tensors[value].type==s.TensorType.INT64 and kind==s.BuiltinOperator.LESS:
            # In this architecture these are inverse-permutation argsorts only.
            key=cast(value,s.TensorType.INT32,f'sort_{position}_key32')
            negative=tensor(shape,s.TensorType.INT32,f'sort_{position}_negative')
            operator(s.BuiltinOperator.NEG,[key],[negative]);key=negative;counts['ascending_permutation']+=1
        else:raise ValueError('Unexpected sort comparator or dtype')
        k=tensor([],s.TensorType.INT32,f'sort_{position}_k',np.asarray(length,dtype='<i4').tobytes())
        vals=tensor(shape,graph.tensors[key].type,f'sort_{position}_values')
        inds=tensor(shape,s.TensorType.INT32,f'sort_{position}_indices32')
        operator(s.BuiltinOperator.TOPK_V2,[key,k],[vals,inds],s.BuiltinOptions.TopKV2Options,s.TopKV2OptionsT())
        cast_options=s.CastOptionsT();cast_options.inDataType=s.TensorType.INT32;cast_options.outDataType=s.TensorType.INT64
        operator(s.BuiltinOperator.CAST,[inds],[sorted_index],s.BuiltinOptions.CastOptions,cast_options)
    if counts!={'ascending_float':28,'ascending_permutation':56}:raise ValueError(f'Unexpected Cat-AIR sort graph: {counts}')
    graph.operators=new_ops;model.subgraphs=[graph]
    used=sorted({o.opcodeIndex for o in new_ops});mapping={old:new for new,old in enumerate(used)}
    model.operatorCodes=[model.operatorCodes[i] for i in used]
    for op in new_ops:op.opcodeIndex=mapping[op.opcodeIndex]
    builder=flatbuffers.Builder(1024);builder.Finish(model.Pack(builder),file_identifier=b'TFL3');args.output.write_bytes(builder.Output())
    report={'input_sha256':hashlib.sha256(raw).hexdigest(),'output_sha256':hashlib.sha256(args.output.read_bytes()).hexdigest(),
            'sort_replacements':counts,'requires_native_parity_validation':True,'tie_note':'TOPK uses its runtime tie order; PyTorch argsort is unstable. Full output checks are required, including zero input.'}
    args.output.with_suffix('.sort-rewrite.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2),flush=True)

if __name__=='__main__':main()

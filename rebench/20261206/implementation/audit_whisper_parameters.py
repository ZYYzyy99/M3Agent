"""Read CT2 tensor headers and seek past data. No GPU, decoding, or modification."""
import collections
import hashlib
import inspect
import json
import math
from pathlib import Path
import struct
import re
import ctranslate2
import ctranslate2.specs.model_spec as spec

PATH=Path('/NVME2/liangh/models/faster-whisper-large-v3/model.bin')
OUT=Path('/home/liangh/Project-VideoMemory/zyy/m3-agent-repro/output/rebench/m3-rebench-20261206/whisper-parameter-audit-20261208')


def main():
    size=PATH.stat().st_size
    with PATH.open('rb') as stream:
        def unpack(fmt):
            fmt='<'+fmt;count=struct.calcsize(fmt);data=stream.read(count)
            assert len(data)==count,'Truncated model header'
            return struct.unpack(fmt,data)[0]
        def string():
            n=unpack('H');data=stream.read(n)
            assert len(data)==n and data[-1:]==b'\0'
            return data[:-1].decode('utf-8')
        version=unpack('I');assert version==6,version
        name=string();revision=unpack('I');n=unpack('I');tensors=[]
        dtypes=('float32','int8','int16','int32','float16','bfloat16')
        element_bytes=(4,1,2,4,2,2)
        for index in range(n):
            tensor_name=string();rank=unpack('B');shape=[unpack('I') for _ in range(rank)]
            dtype=unpack('B');assert dtype<len(dtypes)
            nbytes=unpack('I');elements=math.prod(shape)
            assert nbytes==elements*element_bytes[dtype],(tensor_name,shape,nbytes)
            offset=stream.tell();assert offset+nbytes<=size
            tensors.append({'name':tensor_name,'shape':shape,'dtype':dtypes[dtype],'elements':elements,'bytes':nbytes,'offset':offset})
            stream.seek(nbytes,1)
        aliases=[{'alias':string(),'target':string()} for _ in range(unpack('I'))]
        assert stream.tell()==size,(stream.tell(),size)
    assert len({t['name'] for t in tensors})==len(tensors)
    names={t['name'] for t in tensors}
    assert all(a['target'] in names for a in aliases)
    OUT.mkdir(exist_ok=True)
    report={'model_path':str(PATH),'file_bytes':size,'ctranslate2_version':ctranslate2.__version__,
        'binary_version':version,'model_spec_name':name,'model_spec_revision':revision,
        'stored_tensors':n,'stored_tensor_elements':sum(t['elements'] for t in tensors),
        'dtype_elements':{d:sum(t['elements'] for t in tensors if t['dtype']==d) for d in dtypes},
        'complete_file_structure_parsed':True,'gpu_used':False,'full_weights_loaded':False,
        'small_payload_reads':'two head-count scalars and 122880 synthetic zero K-bias elements; other tensor data skipped',
        'serializer_source':inspect.getsource(spec.ModelSpec._serialize),
        'dtype_source':inspect.getsource(spec._dtype_to_type_id),
        'tensors':tensors,'aliases':aliases}
    by_name={t['name']:t for t in tensors}
    def stored_scalar(name):
        t=by_name[name]
        with PATH.open('rb') as f:
            f.seek(t['offset']);raw=f.read(t['bytes'])
        return struct.unpack('<h' if t['dtype']=='int16' else '<b',raw)[0]
    enc_layers=sorted({int(m.group(1)) for t in tensors if (m:=re.match(r'encoder/layer_(\d+)/',t['name']))})
    dec_layers=sorted({int(m.group(1)) for t in tensors if (m:=re.match(r'decoder/layer_(\d+)/',t['name']))})
    assert enc_layers==list(range(32)) and dec_layers==list(range(32))
    width=by_name['decoder/embeddings/weight']['shape'][1]
    # CT2 fuses biasless K projections with Q/V and explicitly pads K with zeros.
    zero_bias_checks=[]
    with PATH.open('rb') as f:
        for side,layers in [('encoder',enc_layers),('decoder',dec_layers)]:
            for layer in layers:
                names_and_starts=[(f'{side}/layer_{layer}/self_attention/linear_0/bias',width)]
                if side=='decoder':names_and_starts.append((f'{side}/layer_{layer}/attention/linear_1/bias',0))
                for name,start in names_and_starts:
                    t=by_name[name];assert t['dtype']=='float16'
                    f.seek(t['offset']+start*2);raw=f.read(width*2)
                    assert raw==b'\0'*(width*2),(name,'Unexpected nonzero fused K bias')
                    zero_bias_checks.append({'tensor':name,'start_element':start,'elements':width,'all_zero':True})
    import torch
    import transformers
    from transformers import WhisperConfig,WhisperForConditionalGeneration
    config=WhisperConfig(vocab_size=by_name['decoder/embeddings/weight']['shape'][0],d_model=width,
        encoder_layers=len(enc_layers),decoder_layers=len(dec_layers),
        encoder_attention_heads=stored_scalar('encoder/num_heads'),decoder_attention_heads=stored_scalar('decoder/num_heads'),
        encoder_ffn_dim=by_name['encoder/layer_0/ffn/linear_0/weight']['shape'][0],
        decoder_ffn_dim=by_name['decoder/layer_0/ffn/linear_0/weight']['shape'][0],
        num_mel_bins=by_name['encoder/conv1/weight']['shape'][1],
        max_source_positions=by_name['encoder/position_encodings/encodings']['shape'][0],
        max_target_positions=by_name['decoder/position_encodings/encodings']['shape'][0])
    with torch.device('meta'):model=WhisperForConditionalGeneration(config)
    parameters=sum(p.numel() for p in model.parameters())
    trainable=sum(p.numel() for p in model.parameters() if p.requires_grad)
    frozen=[{'name':n,'elements':p.numel()} for n,p in model.named_parameters() if not p.requires_grad]
    synthetic=sum(t['elements'] for t in zero_bias_checks)
    fp16_elements=report['dtype_elements']['float16']
    assert parameters+synthetic==fp16_elements,(parameters,synthetic,fp16_elements)
    assert parameters-trainable==1920000
    assert not torch.cuda.is_initialized()
    import ctranslate2.converters.transformers as converter
    from ctranslate2.converters import utils
    report['architecture_parameter_audit']={'method':'Infer architecture from actual CT2 tensor shapes/scalars; instantiate equivalent HF model on meta device; validate exact element reconciliation and shared weights.',
        'config':{'d_model':width,'encoder_layers':len(enc_layers),'decoder_layers':len(dec_layers),
                  'encoder_attention_heads':config.encoder_attention_heads,'decoder_attention_heads':config.decoder_attention_heads,
                  'encoder_ffn_dim':config.encoder_ffn_dim,'decoder_ffn_dim':config.decoder_ffn_dim,
                  'num_mel_bins':config.num_mel_bins,'vocab_size':config.vocab_size,
                  'max_source_positions':config.max_source_positions,'max_target_positions':config.max_target_positions},
        'equivalent_hf_parameters_shared_weights_deduplicated':parameters,
        'equivalent_hf_trainable_flag_parameters':trainable,'frozen_parameters':frozen,
        'ct2_synthetic_zero_k_bias_elements':synthetic,'zero_bias_checks':zero_bias_checks,
        'ct2_float16_elements':fp16_elements,'integer_configuration_elements':11,
        'reconciliation':f'{parameters} original architecture parameters + {synthetic} explicit zero K-bias padding = {fp16_elements} stored FP16 elements',
        'transformers_version':transformers.__version__,'meta_only_no_weights_loaded':True,
        'conversion_source':{'attention':inspect.getsource(converter.BartLoader.set_attention),'fuse_linear':inspect.getsource(utils.fuse_linear),
                             'whisper_loader':inspect.getsource(converter.WhisperLoader)}}
    report['model_bin_sha256']=hashlib.file_digest(PATH.open('rb'),'sha256').hexdigest()
    (OUT/'tensor_inventory.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({k:v for k,v in report.items() if k not in ('tensors','serializer_source','dtype_source','architecture_parameter_audit')},ensure_ascii=False,indent=2))
    print('PARAMETER_AUDIT',parameters,trainable,synthetic,report['model_bin_sha256'])
    print('FIRST',[(t['name'],t['shape'],t['dtype']) for t in tensors[:18]])
    print('LAST',[(t['name'],t['shape'],t['dtype']) for t in tensors[-12:]])


if __name__=='__main__':main()

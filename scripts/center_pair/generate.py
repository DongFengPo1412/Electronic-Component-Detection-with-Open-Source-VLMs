"""Offline centre experiment. Inference gets unlabeled manifests only and one adapter at a time."""
from core import *
from PIL import Image
import torch,transformers
from transformers import AutoModelForImageTextToText,AutoProcessor,BitsAndBytesConfig,GenerationConfig
from peft import PeftModel
from dslr_tiling_r69 import parse_qwen3_json_output, TileSpec, reconstruct_board_from_tile_preds
from safetensors.torch import load_file
import gc
def init(seed):
    torch.manual_seed(seed)
    assert torch.cuda.is_bf16_supported() and transformers.__version__=='4.57.6'
    cfg=read(W/'model.json')
    proc=AutoProcessor.from_pretrained(cfg['base'],local_files_only=True,size={'shortest_edge':65536,'longest_edge':589824})
    proc.tokenizer.padding_side='left'
    quant=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type='nf4',bnb_4bit_compute_dtype=torch.bfloat16,bnb_4bit_use_double_quant=True,llm_int8_skip_modules=['visual','lm_head'])
    mod=AutoModelForImageTextToText.from_pretrained(cfg['base'],local_files_only=True,dtype=torch.bfloat16,attn_implementation='sdpa',device_map={'':'cuda:0'},quantization_config=quant)
    assert not any('4bit' in type(x).__name__.lower()for x in mod.model.visual.modules())
    assert any('4bit' in type(x).__name__.lower()for x in mod.model.language_model.modules())
    g=mod.generation_config
    conf=GenerationConfig(max_new_tokens=768,do_sample=False,repetition_penalty=1.0,eos_token_id=g.eos_token_id,pad_token_id=g.pad_token_id,bos_token_id=g.bos_token_id,use_cache=True)
    stop=set(g.eos_token_id if isinstance(g.eos_token_id,list)else[g.eos_token_id])
    return mod,proc,conf,stop,cfg['prompt']
def jobs(seed):
    for arm in ('A','B'):
        for step in ((0,) if arm=='A' else ())+ (34,67,101,134):
            k=D/'runs'/f'{seed}{arm}'/str(step)
            yield (arm,step,k)
def subset(role):
    m={'probe':'probe','val':'valscreen','dev':'panels'}[role]
    q=read(D/(m+'_input.json'))
    assert len(q)==dict(probe=16,val=59,dev=506)[role]
    assert all(set(r)=={'uid','side','group','tile','file_sha256'}for r in q)
    return q
def output_groups(q):
    b=defaultdict(list)
    for r in q:b[r['side']].append(r)
    for k in sorted(b):yield k,sorted(b[k],key=lambda r:r['tile']['tile_index'])
def parse(tok,stop,proc):
    n=next((i+1 for i,v in enumerate(tok)if v in stop),None)
    rawids=tok[:n];eos=n is not None
    assert eos or len(tok)==768
    clean=proc.decode(rawids,skip_special_tokens=True)
    return dict(ids=rawids,raw=proc.decode(rawids,skip_special_tokens=False,clean_up_tokenization_spaces=False),clean=clean,eos=eos,parsed=parse_qwen3_json_output(clean,stopped_cleanly=eos))
def loadlines(f):
    return [json.loads(x)for x in raw(f).splitlines()] if f.is_file() else []
def reconstruct(rows,replies):
    inputs=[TileSpec(**r['tile'])for r in rows]
    assert [r['uid'] for r in rows]==[r['uid']for r in replies]
    return reconstruct_board_from_tile_preds(inputs,{r['tile']['tile_index']:a['parsed']['items'] for r,a in zip(rows,replies)},iou_thresh=.50)
def one(model,proc,conf,stop,txt,out,role,board,q,ckpt):
    f=out/f'{role}_{board}.jsonl';g=out/f'{role}_{board}.board'
    if g.exists():
        z=read(g);assert z['hash']==sha(f) and z['checkpoint']==ckpt and z['count']==len(q)
        return z
    prev=loadlines(f);assert [r['uid']for r in prev]==[r['uid']for r in q[:len(prev)]]
    assert len(prev)%4==0 or len(prev)==len(q)
    assert all(r['checkpoint']==ckpt for r in prev)
    torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
    start=time.perf_counter()
    for idx in range(len(prev),len(q),4):
        t=time.perf_counter()
        rows=q[idx:idx+4];pics=[]
        for r in rows:
            fn=D/('train'if role=='probe' else role)/(r['uid']+'.png')
            assert sha(fn)==r['file_sha256']
            with Image.open(fn) as pic:pics.append(pic.convert('RGB'))
        text=[proc.apply_chat_template([{'role':'user','content':[{'type':'image','image':pic},{'type':'text','text':txt}]}],tokenize=False,add_generation_prompt=True) for pic in pics]
        x=proc(text=text,images=pics,padding=True,return_tensors='pt').to('cuda:0')
        assert x.image_grid_thw.tolist()==[[1,48,48]]*len(pics)
        lead=x.input_ids.shape[1]
        torch.cuda.synchronize();tgen=time.perf_counter()
        with torch.inference_mode():
            y=model.generate(**x,generation_config=conf,use_model_defaults=False)
        torch.cuda.synchronize();gen=time.perf_counter()-tgen
        parsed=[dict(uid=r['uid'],batch=idx//4,source=r['file_sha256'],checkpoint=ckpt,**parse(ids,stop,proc))for r,ids in zip(rows,y[:,lead:].tolist())]
        delta=time.perf_counter()-t
        for a in parsed:a.update(wall_share=delta/len(rows),gen_share=gen/len(rows))
        with f.open('a',encoding='utf-8',newline='\n')as fd:fd.write(''.join(compact(a)+'\n'for a in parsed))
        del x,y
    calls=loadlines(f)
    proof=reconstruct(q,calls)
    result=dict(board=board,role=role,checkpoint=ckpt,hash=sha(f),count=len(q),new_wall=time.perf_counter()-start,prev=len(prev),call_time=sum(x['wall_share']for x in calls),generate=sum(x['gen_share']for x in calls),peak_mib=torch.cuda.max_memory_allocated()/2**20,proof=proof)
    put(g,result)
    return result
def run(seed,out):
    from peft import get_peft_model_state_dict
    begin=time.perf_counter()
    base,proc,conf,stop,txt=init(seed)
    loaded=time.perf_counter()-begin
    print('loaded',round(loaded,2),flush=True)
    model=None
    for arm,step,folder in jobs(seed):
        name=arm+str(step);dest=out/name;dest.mkdir(parents=True,exist_ok=True)
        ckpt=sha(folder/'adapter_model.safetensors')
        assert ckpt==read(folder/'checkpoint.json')['sha']
        if not model:
            model=PeftModel.from_pretrained(base,folder,is_trainable=False,adapter_name='default')
        else:
            from peft import set_peft_model_state_dict
            rr=set_peft_model_state_dict(model,load_file(folder/'adapter_model.safetensors'),adapter_name='default')
            assert not rr.unexpected_keys and not any('lora_' in k for k in rr.missing_keys)
        model.eval()
        state=get_peft_model_state_dict(model);disk=load_file(folder/'adapter_model.safetensors')
        assert set(state)==set(disk) and len(state)==408 and all(torch.equal(v.detach().cpu(),disk[k]) for k,v in state.items())
        assert not any('aux.' in n for n,p in model.named_parameters())
        del state,disk
        for role in (('probe','val','dev') if step==134 else ('probe','val')):
            rows=subset(role)
            t0=time.perf_counter()
            for b,q in output_groups(rows):
                obj=one(model,proc,conf,stop,txt,dest,role,b,q,ckpt)
                if role=='dev':print('BOARD',name,b,len(q),round(obj['call_time']),utc(),flush=True)
            print('OK',name,role,len(rows),round(time.perf_counter()-t0,2),utc(),flush=True)
        gc.collect()
    put(out/'completed.json',dict(utc=utc(),wall=time.perf_counter()-begin,load=loaded,shared_zero=True,stop=sorted(stop),base=read(W/'model.json')['weights'],marks=[0,34,67,101,134]))
if __name__=='__main__':
    seed=int(sys.argv[1])
    verify(E/f's{seed}'/'predict.lock.json',True)
    out=E/f's{seed}'/'responses';out.mkdir(parents=True,exist_ok=True)
    run(seed,out)

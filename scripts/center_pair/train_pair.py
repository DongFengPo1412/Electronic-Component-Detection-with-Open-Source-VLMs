"""One isolated run of the centre-supervision pair. Never opens development or validation data."""
from core import *
import random, platform, gc
from PIL import Image
import numpy as np
import torch
import torch.nn.functional as F
import transformers, peft, bitsandbytes as bnb
from transformers import AutoModelForImageTextToText,AutoProcessor,BitsAndBytesConfig
from peft import LoraConfig,get_peft_model,get_peft_model_state_dict,prepare_model_for_kbit_training
from safetensors.torch import save_file,load_file
REGEX=r".*(language_model\..*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)|visual\.(merger|deepstack_merger_list\.\d+)\.(linear_fc1|linear_fc2))$"
MARKS=(0,34,67,101,134)
def reset(s):
    random.seed(s);np.random.seed(s);torch.manual_seed(s);torch.cuda.manual_seed_all(s)
def statehash(params):
    h=hashlib.sha256()
    for k,v in sorted(params.items()):
        h.update(str((k,v.shape,v.dtype)).encode());h.update(v.detach().contiguous().cpu().view(torch.uint8).numpy().tobytes())
    return h.hexdigest()
def built(seed):
    assert transformers.__version__=='4.57.6' and torch.cuda.is_bf16_supported()
    cfg=read(W/'model.json')
    assert all(sha(k)==v for k,v in cfg['weights'].items())
    reset(seed)
    proc=AutoProcessor.from_pretrained(cfg['base'],local_files_only=True,size=dict(shortest_edge=65536,longest_edge=589824))
    q=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type='nf4',bnb_4bit_compute_dtype=torch.bfloat16,bnb_4bit_use_double_quant=True,llm_int8_skip_modules=['visual','lm_head'])
    base=AutoModelForImageTextToText.from_pretrained(cfg['base'],dtype=torch.bfloat16,device_map={'':'cuda:0'},local_files_only=True,attn_implementation='sdpa',quantization_config=q)
    # Preserve BF16 for the frozen tables and vision branch. PEFT would otherwise cast them to fp32.
    base.requires_grad_(False)
    base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    base.config.use_cache=False
    base.model.visual.gradient_checkpointing_disable()
    assert base.model.visual.spatial_merge_size==2 and base.config.vision_config.patch_size==16
    assert not any('4bit' in type(x).__name__.lower() for x in base.model.visual.modules())
    reset(seed)
    net=get_peft_model(base,LoraConfig(r=16,lora_alpha=32,lora_dropout=0.05,bias='none',task_type='CAUSAL_LM',target_modules=REGEX))
    net.train()
    head=torch.nn.Linear(2048,1,device='cuda',dtype=torch.float32)
    torch.nn.init.normal_(head.weight,std=.002);torch.nn.init.zeros_(head.bias)
    trainable={n:p for n,p in net.named_parameters() if p.requires_grad}
    assert len(trainable)==408 and all('lora_' in n and p.dtype==torch.float32 for n,p in trainable.items()),(len(trainable),set(p.dtype for p in trainable.values()))
    params=dict(trainable,**{'aux.'+n:p for n,p in head.named_parameters()})
    tag={'initial':statehash(params),'lora':statehash(trainable),'params':sum(p.numel()for p in trainable.values()),'layers':len(trainable)//2,'head_size':2049,'gpu':torch.cuda.get_device_name(),'torch':torch.__version__,'transformers':transformers.__version__,'peft':peft.__version__,'bnb':bnb.__version__,'python':sys.version}
    print('model',compact(tag),flush=True)
    return net,proc,head,params,tag,cfg['prompt']
def collate(proc,prompt,row):
    f=D/'train'/(row['uid']+'.png')
    assert sha(f)==row['file_sha256']
    with Image.open(f)as file:im=file.convert('RGB')
    assert im.size==(768,768)
    msgs=[dict(role='user',content=[dict(type='image',image=im),dict(type='text',text=prompt)])]
    prefix=proc.apply_chat_template(msgs,tokenize=False,add_generation_prompt=True)
    text=compact(row['boxes'])
    complete=proc.apply_chat_template(msgs+[dict(role='assistant',content=[dict(type='text',text=text)])],tokenize=False,add_generation_prompt=False)
    assert complete.startswith(prefix+text+proc.tokenizer.eos_token)
    tin=proc(text=[prefix+text+proc.tokenizer.eos_token],images=[im],padding=False,return_tensors='pt')
    answer=proc.tokenizer.encode(text,add_special_tokens=False)+[proc.tokenizer.eos_token_id]
    assert 1<len(answer)<=768 and len(answer)==row['tokens'] and tin.input_ids[0,-len(answer):].tolist()==answer
    assert tin.image_grid_thw.tolist()==[[1,48,48]]
    assert (tin.input_ids==proc.tokenizer.convert_tokens_to_ids('<|image_pad|>')).sum().item()==576
    return tin.to('cuda:0'),len(answer)
def check_mapping(proc):
    # Patch packing must be row-major after merging four 16-pixel patches.
    img=np.zeros((768,768,3),np.uint8);want=[0,2*24+17,22*24+3,575]
    for i in want:
        y,x=divmod(i,24);img[y*32:y*32+32,x*32:x*32+32]=255
    d=proc.image_processor(images=[Image.fromarray(img)],return_tensors='pt')
    assert d.image_grid_thw.tolist()==[[1,48,48]]
    ind=torch.where(d.pixel_values.reshape(576,4,-1).mean((1,2))>0)[0].tolist()
    assert ind==want,(ind,want)
    row=dict(centers=[[0,0],[544,64],[575.9,95.9],[96,704],[767.9,767.9]],valid=[768,768],border=[[543,64,552,83]])
    pos,ign,coll,pad=center_grid(row)
    assert pos==ind and ign==[64] and coll==1 and pad==0
    assert 575 in center_grid({**row,'valid':[765,768],'centers':[[761,767]]})[1]
    return ind
def calc_aux(visual,head,row):
    assert visual.shape==(576,2048) and visual.requires_grad
    logits=head(visual.float()).flatten()
    pos,ign,coll,pad=center_grid(row)
    assert len(pos)==row['center_count'] and len(ign)==row['masked']
    y=torch.zeros(576);y[ign]=-1;y[pos]=1
    keep=y>=0;N=int((y==0).sum())
    if not keep.any():return logits.sum()*0.
    # Per-image class-balanced BCE. No implicit ratio from the size of the background.
    w=(y==0).float()/max(1,N)+(y==1).float()/max(1,len(pos))
    w/=int(N>0)+int(bool(pos))
    return F.binary_cross_entropy_with_logits(logits,y.clamp_min(0).to(logits.device),weight=w.to(logits.device),reduction='sum')
def loss(pkg,row,measure=False):
    net,proc,head,params,tag,prompt=pkg
    tin,n=collate(proc,prompt,row)
    act=[]
    h=net.get_base_model().model.visual.merger.register_forward_hook(lambda _m,_i,x:act.append(x))
    try:
        with torch.autocast('cuda',dtype=torch.bfloat16):
            out=net(**tin,use_cache=False,logits_to_keep=n+1)
    finally:h.remove()
    assert len(act)==1
    aux=calc_aux(act[0],head,row)
    lm=F.cross_entropy(out.logits[0,:-1].float(),tin.input_ids[0,-n:])
    diag=None
    if measure:
        vv=[p for k,p in params.items()if 'visual.merger.' in k]
        assert len(vv)==4
        grad=torch.autograd.grad(aux,vv,retain_graph=True)
        diag=sum(g.detach().square().sum().item()for g in grad)**.5
        assert math.isfinite(diag) and diag>0
    return lm,aux,diag
def optim(params):
    return bnb.optim.AdamW8bit(list(params.values()),lr=2e-4,weight_decay=0.)
def order(fit,seed):
    rng=random.Random(seed)
    rows=[]
    for ep in (1,2):
        q=list(fit);rng.shuffle(q)
        rows.extend([q[i:i+8] for i in range(0,len(q),8)])
    assert len(rows)==134 and all(len(q)==8 for q in rows)
    return rows
def step(pkg,opt,group,seed,i,weight,diag=False):
    reset(seed*1000+i)
    params=pkg[3];warm=13
    lr=2.e-4*i/warm if i<=warm else 2.e-5+9.e-5*(1+math.cos(math.pi*(i-warm)/(134-warm)))
    for p in opt.param_groups:p['lr']=lr
    opt.zero_grad(set_to_none=True);ls=[];gradaux=None
    for k,row in enumerate(group):
        gen,spatial,g=loss(pkg,row,diag and k==0)
        if g is not None:gradaux=g
        ( (gen+weight*spatial)/len(group) ).backward()
        ls.append([gen.detach().item(),spatial.detach().item()])
    assert all(math.isfinite(v) for r in ls for v in r)
    assert all(p.grad is not None for p in params.values())
    mg=sum(p.grad.square().sum().item() for k,p in params.items()if 'visual.merger.' in k)**.5
    hg=sum(p.grad.square().sum().item() for k,p in params.items()if k.startswith('aux.'))**.5
    assert mg>0 and ((weight==0 and hg==0)or(weight>0 and hg>0)),(mg,hg)
    gn=float(torch.nn.utils.clip_grad_norm_(list(params.values()),1.0,error_if_nonfinite=True))
    assert math.isfinite(gn) and gn>0 and math.isfinite(mg)
    grad=statehash({k:p.grad for k,p in params.items()}) if i==1 else None
    opt.step()
    return dict(step=i,lr=lr,ids=[r['uid'] for r in group],loss=ls,gradnorm=gn,merger=mg,head=hg,grad_aux=gradaux,grad=grad,after=statehash(params) if i==1 else None,peak_mib=torch.cuda.max_memory_allocated()/2**20)
def pilot():
    pkg=built(17);params=pkg[3];ind=check_mapping(pkg[1]);tr=read(D/'fit.json')
    samples=[max(tr,key=lambda r:r['tokens']),next(r for r in tr if not r['boxes']),next(r for r in tr if r['uid'].startswith('s25_front_t023_'))]
    assert statehash(params)==pkg[4]['initial']
    initial={n:p.detach().cpu().clone()for n,p in params.items()}
    trials=[]
    for weight in (0.,0.,.1):
        for k,p in params.items():p.data.copy_(initial[k])
        opt=optim(params);torch.cuda.reset_peak_memory_stats()
        r=step(pkg,opt,samples,17,1,weight,diag=True)
        print('control',weight,compact(r),flush=True);trials.append(r)
        del opt;gc.collect()
    for k in ['loss','grad','after']:assert trials[0][k]==trials[1][k],k
    assert trials[0]['loss']==trials[2]['loss'] and trials[0]['after']!=trials[2]['after']
    put(W/'feasibility.json',dict(utc=utc(),model=pkg[4],indices=ind,trials=trials))
def train(seed,arm):
    start=time.perf_counter();assert seed in (17,43,89) and arm in ('A','B')
    from lock import guard
    guard(seed)
    out=D/'runs'/f'{seed}{arm}';out.mkdir(exist_ok=False,parents=True)
    pkg=built(seed);net,proc,head,params,t,prompt=pkg
    if seed==17:assert t['initial']==read(W/'feasibility.json')['model']['initial']
    assert check_mapping(proc)==[0,65,531,575]
    opt=optim(params);tr=read(D/'fit.json')
    sched=order(tr,seed)
    tag=dict(arm=arm,weight=0 if arm=='A' else .1,seed=seed,utc=utc(),model=t,train=sha(D/'fit.json'),order=hashb(compact([[r['uid'] for r in gs]for gs in sched]).encode()))
    if arm=='B':
        ctrl=read(D/'runs'/f'{seed}A'/'init.json')
        for k in ('model','train','order'):assert ctrl[k]==tag[k]
    put(out/'init.json',tag)
    def save(i):
        folder=out/str(i)
        net.save_pretrained(folder,safe_serialization=True,save_embedding_layers=False)
        assert all(torch.isfinite(p).all().item() for p in params.values())
        original=get_peft_model_state_dict(net)
        clean=load_file(folder/'adapter_model.safetensors')
        assert not any('aux.' in k for k in clean) and statehash(clean)==statehash(original)
        put(folder/'checkpoint.json',dict(time=utc(),step=i,signature=statehash(clean),sha=sha(folder/'adapter_model.safetensors')))
    save(0)
    torch.cuda.reset_peak_memory_stats()
    with (out/'updates.jsonl').open('x',encoding='utf8')as h:
        for i,group in enumerate(sched,1):
            row=step(pkg,opt,group,seed,i,tag['weight'])
            if i==1 and arm=='B':
                a=json.loads(raw(D/'runs'/f'{seed}A'/'updates.jsonl').splitlines()[0])
                assert a['loss']==row['loss'] and a['ids']==row['ids'] and a['grad']!=row['grad']
            row['elapsed']=time.perf_counter()-start
            print(compact(row),file=h,flush=True)
            if i%5==0 or i==1 or i in MARKS:print('STEP',seed,arm,i,round(row['elapsed'],1),round(row['peak_mib']),flush=True)
            if i in MARKS:save(i)
    seal(out/'trained.json',[out/'init.json',out/'updates.jsonl']+[out/str(i)/f for i in MARKS for f in ('adapter_config.json','adapter_model.safetensors','checkpoint.json')],wall=time.perf_counter()-start)
if __name__=='__main__':
    if sys.argv[1]=='preflight':pilot()
    else:train(int(sys.argv[1]),sys.argv[2])

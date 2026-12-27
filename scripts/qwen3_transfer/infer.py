"""Inference only. The input directory contains picture bytes and opaque IDs, never annotations."""
from __future__ import annotations
import argparse,contextlib,hashlib,os,sys,time,datetime as dt,json,itertools,random,io,platform,importlib.metadata
from pathlib import Path
from collections import defaultdict
from PIL import Image,ImageOps
import numpy as np
import recipes as cfg
from dslr_tiling_r69 import generate_padded_tiles_768, render_tile_image,parse_qwen3_json_output
from decisions import ROT, LABELS, rgb, proposal_grid, crop, finish_k, controls
def utc():return dt.datetime.now(dt.timezone.utc).isoformat()
def sha(f):
 h=hashlib.sha256()
 with f.open('rb') as fd:
    for b in iter(lambda:fd.read(2**20),b''): h.update(b)
 return h.hexdigest()
def load(f):return json.loads(f.read_text(encoding='utf-8-sig'))
def streams(f):return [json.loads(i) for i in f.read_text(encoding='utf8').splitlines() if i.strip()] if f.exists() else []
def put(f,t):
 if f.is_file():
    assert load(f)==t,f;return
 with f.open('x',encoding='utf8') as z:json.dump(t,z,ensure_ascii=False,allow_nan=False,indent=1)
def append(f,obj):
 with f.open('a',encoding='utf8',newline='\n') as z:z.write(json.dumps(obj,ensure_ascii=False,allow_nan=False)+'\n')
def imagefile(r):
 f=inp/r['path']
 assert f.parent==inp and f.resolve()==f and sha(f)==r['sha256'] and f.suffix=='.jpg'
 with Image.open(f) as im:
    orig=list(im.size);ori=im.getexif().get(274,1);mode=im.mode
    pic=ImageOps.exif_transpose(im).convert('RGB')
 return pic,dict(original=orig,decoded=list(pic.size),rgb=rgb(pic),exif=ori,mode=mode)
def chunks(seq,n):
 for j in range(0,len(seq),n):yield seq[j:j+n]
def board_specs(im):
 t,s=generate_padded_tiles_768((0,0,*im.size));assert s==614;return t
def ids(rows,stub):
 for i,p in enumerate(rows):p['id']=f'{stub}{i:05}'
 return rows
def init_qwen(branch):
 import torch,transformers,bitsandbytes,peft
 from transformers import AutoModelForImageTextToText,AutoProcessor,BitsAndBytesConfig,GenerationConfig
 from peft import PeftModel
 assert transformers.__version__=='4.57.6',transformers.__version__
 assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
 quant=branch in ('G','E');cfg0={}
 if quant:cfg0['quantization_config']=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type='nf4',bnb_4bit_compute_dtype=torch.bfloat16,bnb_4bit_use_double_quant=True,llm_int8_skip_modules=['visual','lm_head'])
 size={'G':(65536,589824),'v6':(200704,200704),'v8':(254016,254016),'E':(254016,254016)}[branch]
 proc=AutoProcessor.from_pretrained(assets['base'],local_files_only=True,size=dict(shortest_edge=size[0],longest_edge=size[1]))
 proc.tokenizer.padding_side='left'
 base=AutoModelForImageTextToText.from_pretrained(assets['base'],local_files_only=True,dtype=torch.bfloat16,attn_implementation='sdpa',device_map={'':'cuda:0'},low_cpu_mem_usage=True,**cfg0)
 is4=any('4bit' in type(m).__name__.lower() for n,m in base.named_modules())
 assert is4==quant and not any('4bit' in type(m).__name__.lower() for n,m in base.named_modules() if 'visual' in n)
 ad=assets['adapters'][{'G':0,'v6':1,'v8':2,'E':2}[branch]]
 mod=PeftModel.from_pretrained(base,ad,is_trainable=False).eval()
 cfgb=mod.generation_config
 eos=cfgb.eos_token_id
 stop=set(eos if isinstance(eos,list) else [eos])
 limit={'G':768,'v6':8,'v8':8,'E':6}[branch]
 conf=GenerationConfig(max_new_tokens=limit,do_sample=False,repetition_penalty=1.0,eos_token_id=eos,pad_token_id=cfgb.pad_token_id,bos_token_id=cfgb.bos_token_id)
 first={k:proc.tokenizer.encode(k,add_special_tokens=False)[0] for k in cfg.VALID_7}
 assert len(set(first.values()))==7
 q={'G':cfg.COMPACT_T768_PROMPT,'v6':cfg.CROP7_V4_PROMPT,'v8':cfg.CROP7_V8_WIDE_PROMPT,'E':cfg.E_PROMPT}[branch]
 return mod,proc,conf,stop,first,q,dict(base=sha(Path(assets['base'])/'model.safetensors'),adapter=sha(Path(ad)/'adapter_model.safetensors'),prompt=q,token_limit=limit,first=first,torch=torch.__version__,bnb=bitsandbytes.__version__,hf=transformers.__version__,peft=peft.__version__,quantized_language=quant,shape=size)
def generate(sid,jobs,pics,model):
 import torch
 mod,proc,conf,stop,first,prompt,_=model
 text=[proc.apply_chat_template([{'role':'user','content':[{'type':'image','image':pic},{'type':'text','text':prompt}]}],tokenize=False,add_generation_prompt=True) for pic in pics]
 tin=proc(text=text,images=pics,padding=True,return_tensors='pt').to('cuda:0')
 lead=tin.input_ids.shape[1]
 vit=tin.image_grid_thw.tolist()
 torch.cuda.synchronize();start=time.perf_counter();review=branch in ('v6','v8')
 with torch.inference_mode():
    if branch=='E':
        with torch.autocast('cuda',dtype=torch.bfloat16):
            out=mod.generate(**tin,max_new_tokens=6,do_sample=False,use_cache=True)
    elif review:out=mod.generate(**tin,generation_config=conf,output_scores=True,return_dict_in_generate=True,use_model_defaults=False)
    else:out=mod.generate(**tin,generation_config=conf,use_model_defaults=False)
 torch.cuda.synchronize();elapsed=time.perf_counter()-start
 rows=[]
 for j,t in enumerate(jobs):
    all_ids=(out.sequences if review else out)[j,lead:].tolist()
    toks,eos,trunc=cfg._trim_at_first_eos(all_ids,stop,conf.max_new_tokens)
    raw=proc.tokenizer.decode(all_ids,skip_special_tokens=False,clean_up_tokenization_spaces=False)
    clean=proc.decode(toks,skip_special_tokens=True)
    if branch=='G':ans=parse_qwen3_json_output(clean,stopped_cleanly=eos)
    elif branch=='E':
        val=cfg.parse_crop7(raw)
        ans={'winner':val,'parse_status':'parse_fail' if val=='parse_fail' else 'ok'}
    else:
        ans=cfg.parse_crop7_label(clean)
        ans.update(cfg.extract_7class_confidence(out.scores[0][j],first,ans['pred_label']))
    rows.append(dict(panel_id=sid,job=t,branch=branch,pixels=rgb(pics[j]),input_wh=list(pics[j].size),image_grid_thw=vit[j],prompt_tokens=lead,output_ids=toks,full_ids=all_ids,raw_text=raw,clean=clean,eos=eos,trunc=trunc,parsed=ans,batch=len(jobs),gpu_batch_s=elapsed if j==0 else 0.0))
 return rows
def detect(sid,jobs,pics,detector):
 import torch
 torch.cuda.synchronize();t0=time.perf_counter()
 out=detector.predict(source=[np.array(im)[:,:,::-1].copy() for im in pics],device=0,imgsz=768,iou=.50,conf=.05,max_det=300,verbose=False,save=False)
 torch.cuda.synchronize();duration=time.perf_counter()-t0
 assert len(out)==len(pics)
 rows=[]
 for q,res,pic in zip(jobs,out,pics):
    items=[]
    for x1,y1,x2,y2,score,cls in res.boxes.data.tolist():
        assert int(cls)==cls and 0<=int(cls)<6 and 0<=score<=1
        items.append(dict(label=LABELS[int(cls)],score=score,norm_box=[a/768*1000 for a in [x1,y1,x2,y2]]))
    rows.append(dict(panel_id=sid,branch='C',job=q,parsed=dict(items=items,parse_status='detector'),pixels=rgb(pic),batch=len(out),gpu_batch_s=duration if q==jobs[0] else 0.0))
 return rows

def main():
 global assets,inp,branch
 ap=argparse.ArgumentParser()
 ap.add_argument('branch',choices=['G','v6','v8','C','E','join'])
 ap.add_argument('--assets',type=Path,required=True)
 ap.add_argument('--manifest',type=Path,required=True)
 ap.add_argument('--output',type=Path,required=True)
 ap.add_argument('--pilot',action='store_true',help='Check only one batch of tiles and two review locations, outside scored inputs.')
 a=ap.parse_args()
 t0=time.perf_counter();init_utc=utc()
 root=a.output.resolve();root.mkdir(exist_ok=True,parents=True);branch=a.branch
 inp=a.manifest.resolve().parent
 records=load(a.manifest)
 assert len({s['id'] for s in records})==len(records) and 1<=len(records)<=11
 assert all(set(s)=={'id','path','sha256','controls'} and s['id'].isalnum() for s in records)
 assert {x.name for x in inp.iterdir()}=={a.manifest.name}|{q['path'] for q in records}
 assert not a.pilot or [r['id'] for r in records]==['pilot']
 assert a.pilot or all(r['id']!='pilot' for r in records)
 assets=load(a.assets);os.environ['HF_HUB_OFFLINE']='1';os.environ['TRANSFORMERS_OFFLINE']='1';os.environ['TOKENIZERS_PARALLELISM']='false'
 if branch in ('G','v6','v8','E'):sys.path.insert(0,assets['overlay'])
 if branch in ('C','E'):records=[r for r in records if r['controls']]
 stats={'branch':branch,'utc_begin':init_utc,'pilot':a.pilot,'manifest_sha256':sha(a.manifest),'assets_sha256':sha(a.assets),'python':platform.python_version(),'boards':{}}
 if branch!='join':
    import torch
    torch.manual_seed(17);np.random.seed(17);random.seed(17);torch.cuda.manual_seed_all(17)
    stats['gpu']=torch.cuda.get_device_name(0)
    stats['torch']=torch.__version__
    torch.cuda.reset_peak_memory_stats(0)
    if branch=='C':
        os.environ['YOLO_CONFIG_DIR']=str(root.parent/'detector_cfg');os.environ['YOLO_OFFLINE']='true';os.environ['YOLO_AUTOINSTALL']='false'
        from ultralytics import YOLO
        path=Path(assets['detector']);assert sha(path)=='7a321f3ad1c1bbd0aadb40230018fc6d152f42675c9d050dc23d7797a1560cdd'
        model=YOLO(str(path),task='detect',verbose=False)
        assert [model.names[i] for i in range(6)]==LABELS
        stats['model']={'detector':sha(path),'ultralytics':importlib.metadata.version('ultralytics')}
    else:
        for f,hv in assets['checksums'].items():
            if f!=assets['detector']:assert sha(Path(f))==hv,f
        model=init_qwen(branch);stats['model']=model[-1]
    stats['initialize_s']=time.perf_counter()-t0
    print(branch,'ready',utc(),flush=True)
 totaljobs=0;ntiles=0;nproposal=0
 for rec in records:
    sid=rec['id'];b0=time.perf_counter();pic,details=imagefile(rec);specs=board_specs(pic)
    ntiles+=len(specs);assert ntiles<=1200
    if branch=='join':
        proposals=load(root/f'{sid}_G.json')['boxes']
        def group(tag):
            xx=streams(root/f'{sid}_{tag}.jsonl');data=defaultdict(dict)
            for a1 in xx:
                assert a1['panel_id']==sid and a1['branch']==tag
                u,v=a1['job'].split(':');assert v not in data[u]
                data[u][v]=a1['parsed']['probs_7']
            assert set(data)=={p['id'] for p in proposals} and len(xx)==4*len(proposals)
            return data
        arms,tr=finish_k(proposals,group('v6'),group('v8'))
        et=[]
        if rec['controls']:
            cp=load(root/f'{sid}_C.json')['boxes']
            xx=streams(root/f'{sid}_E.jsonl')
            answers={s['job'].split(':')[0]:s['parsed']['winner'] for s in xx}
            assert len(answers)==len(xx)==len(cp)
            add,et=controls(cp,answers);arms.update(add)
        put(root/f'{sid}_results.json',dict(panel_id=sid,checksum=rec['sha256'],**details,arms=arms,trace=tr,secondary=et))
        stats['boards'][sid]=dict(wall_s=time.perf_counter()-b0)
        continue
    rows_path=root/f'{sid}_{branch}.jsonl'
    logged=streams(rows_path)
    if branch in ('G','C'):
        queue=[str(t.tile_index) for t in specs]
        if a.pilot:queue=queue[:4]
        def render(job):return render_tile_image(pic,specs[int(job)])
    else:
        subset=load(root/f'{sid}_{"C" if branch=="E" else "G"}.json')['boxes']
        dic={p['id']:p for p in subset}
        queue=[p['id']+':'+v for p in subset for v in (('orig',) if branch=='E' else ROT)]
        def render(job):
            k,v=job.split(':')
            return crop(pic,dic[k]['bbox'],branch,v)
    bs={'G':4,'C':8,'E':4,'v6':8,'v8':8}[branch]
    assert [r['job'] for r in logged]==queue[:len(logged)]
    assert len(logged)==len(queue) or len(logged)%bs==0
    prevlen=len(logged)
    totaljobs+=len(queue)
    if branch in ('v6','v8'):assert totaljobs<=24000
    if branch=='E':assert totaljobs<=6000
    for sub in chunks(queue[len(logged):],bs):
        inpictures=[render(job) for job in sub]
        outs=(detect if branch=='C' else generate)(sid,sub,inpictures,model)
        assert len(outs)==len(sub)
        with rows_path.open('a',encoding='utf8',newline='\n') as fd:
            fd.write(''.join(json.dumps(r,ensure_ascii=False,allow_nan=False)+'\n' for r in outs))
        logged.extend(outs)
        if len(logged)%80<bs or len(logged)==len(queue):
            print(branch,sid,'batch progress',len(logged),len(queue),utc(),flush=True)
    assert len(logged)==len(queue) and [r['job'] for r in logged]==queue
    if not rows_path.exists():rows_path.touch(exist_ok=False)
    if branch in ('G','C'):
        bytid={int(x['job']):[p for p in x['parsed']['items'] if branch=='G' or p['score']>=.15] for x in logged}
        if a.pilot:
            for tile in specs:bytid.setdefault(tile.tile_index,[])
        proof=proposal_grid(pic.size,bytid)
        pp=proof['post_nms_boxes']
        if a.pilot and not pp:pp=[dict(bbox=[81.,75.,131.,143.],label='resistor',score=.4)]
        if a.pilot:pp=pp[:2]
        for obj in pp:
            x,y,z,w1=obj['bbox'];assert 0<=x<z<=pic.width and 0<=y<w1<=pic.height
        boxes=ids([dict(p) for p in pp],branch)
        nproposal+=len(boxes);assert nproposal<=6000
        put(root/f'{sid}_{branch}.json',dict(panel_id=sid,checksum=rec['sha256'],**details,pilot=a.pilot,grid=[t.__dict__ for t in specs],proof=proof,boxes=boxes))
    stats['boards'][sid]=dict(jobs=len(queue),resumed=prevlen,wall_s=time.perf_counter()-b0,gpu_batch_s=sum(q['gpu_batch_s'] for q in logged),peak_allocated=torch.cuda.max_memory_allocated(0))
 stats['total_s']=time.perf_counter()-t0;stats['utc_end']=utc()
 put(root/f'run_{branch}.json',stats)
 print('complete',branch,utc(),flush=True)
if __name__=='__main__':main()

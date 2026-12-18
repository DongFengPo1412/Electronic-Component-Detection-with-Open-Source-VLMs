"""Shared 24-update language LoRA for three frozen local VLMs."""
import argparse
from contextlib import ExitStack
import json, math, os, random, sys, time
from shared import *
from rules import coefficients
for key in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE"):
    os.environ[key]="1"
os.environ["TOKENIZERS_PARALLELISM"]="false"

def digest_state(state):
    import torch
    h = hashlib.sha256()
    for name,t in sorted(state.items()):
        t=t.detach().contiguous().cpu()
        h.update(f"{name}:{t.dtype}:{tuple(t.shape)}".encode())
        h.update(t.view(torch.uint8).numpy().tobytes())
    return h.hexdigest()

def append(path, obj):
    with Path(path).open("a",encoding="utf8") as fp:
        fp.write(json.dumps(obj,allow_nan=False)+"\n")

def setup(model_key):
    cfg=read(PREV/"model_config.json")["models"][MODELS[model_key]]
    if model_key=="qwen3":
        sys.path.insert(0,cfg["overlay"])
    elif model_key=="deepseek":
        sys.path.insert(0,str(Path(cfg["overlay"]).parent))
    import transformers
    assert transformers.__version__==cfg["runtime_transformers"]
    return cfg

def processor_for(key,cfg):
    from transformers import AutoProcessor
    snap=cfg["snapshot_dir"]
    if key=="deepseek":
        from deepseek_vl.models import VLChatProcessor
        return VLChatProcessor.from_pretrained(snap,local_files_only=True)
    pixels=dict(min_pixels=65536,max_pixels=589824) if key=="qwen2" else dict(size={"shortest_edge":65536,"longest_edge":589824})
    return AutoProcessor.from_pretrained(snap,local_files_only=True,**pixels)

def encode(key, proc, cfg, example, rgb):
    import torch
    answer=target(key,example)
    if key=="deepseek":
        prep=proc(conversations=[
            {"role":"User","content":"<image_placeholder>"+cfg["prompt"],"images":["img"]},
            {"role":"Assistant","content":""}],images=[rgb],force_batchify=True)
        tokens=proc.tokenizer.encode(answer,add_special_tokens=False)+[proc.tokenizer.eos_token_id]
        prefix=prep.input_ids.size(1)
        inputs={k:prep[k] for k in ("input_ids","attention_mask","pixel_values","images_seq_mask","images_emb_mask")}
        inputs["input_ids"]=torch.cat((inputs["input_ids"],torch.tensor([tokens])),dim=1)
        inputs["attention_mask"]=torch.cat((inputs["attention_mask"],torch.ones((1,len(tokens)),dtype=inputs["attention_mask"].dtype)),dim=1)
        inputs["images_seq_mask"]=torch.cat((inputs["images_seq_mask"],torch.zeros((1,len(tokens)),dtype=torch.bool)),dim=1)
        assert not inputs["images_seq_mask"][0,prefix:].any()
    else:
        user=[{"role":"user","content":[{"type":"image","image":rgb},{"type":"text","text":cfg["prompt"]}]}]
        pre=proc.apply_chat_template(user,tokenize=False,add_generation_prompt=True)
        full=proc.apply_chat_template(user+[{"role":"assistant","content":[{"type":"text","text":answer}]}],
                                      tokenize=False,add_generation_prompt=False)
        inputs=dict(proc(text=[full],images=[rgb],padding=True,return_tensors="pt"))
        short=proc(text=[pre],images=[rgb],padding=True,return_tensors="pt")
        prefix=short.input_ids.size(1)
        assert torch.equal(inputs["input_ids"][:,:prefix],short.input_ids)
        after=inputs["input_ids"][0,prefix:].tolist()
        tokens=after[:after.index(proc.tokenizer.eos_token_id)+1]
    assert 1<len(tokens)<=512 and proc.tokenizer.eos_token_id not in tokens[:-1]
    assert proc.tokenizer.decode(tokens[:-1],skip_special_tokens=False,clean_up_tokenization_spaces=False)==answer
    labels=torch.full_like(inputs["input_ids"],-100)
    labels[:,prefix:prefix+len(tokens)]=torch.tensor(tokens)
    assert bool(inputs["attention_mask"][0,prefix:prefix+len(tokens)].all())
    return inputs,labels,dict(prefix=prefix,supervised=len(tokens),eos=tokens[-1],context=labels.size(1))

def open_rgb(ex):
    from PIL import Image
    p=allow(ex["image_path"],ROUND71/"train_corpus/tiles")
    assert sha(p)==ex["image_sha256"]
    with Image.open(p) as image: return image.convert("RGB")

def contract(key,cfg):
    doc=read(ROOT/"training.json")
    proc=processor_for(key,cfg)
    expected={x["tile_uid"]:x for x in read(ROOT/f"tokens_{key}.json")}
    output=[]
    for example in doc["training"]:
        image=open_rgb(example)
        data,labels,info=encode(key,proc,cfg,example,image)
        assert expected[example["tile_uid"]]["supervised_tokens"]==info["supervised"]
        output.append(dict(info,id=example["tile_uid"],empty=not example["targets"]))
    write(ROOT/f"contract_{key}.json",output)
    print("CPU_CONTRACT",key,len(output),sum(r["supervised"] for r in output),flush=True)

def fit(key,cfg,end_step,resume,deadline):
    import torch, numpy as np, peft
    from transformers import AutoConfig, BitsAndBytesConfig
    from peft import LoraConfig, get_peft_model, get_peft_model_state_dict, set_peft_model_state_dict
    from safetensors.torch import save_file
    random.seed(17)
    np.random.seed(17)
    torch.manual_seed(17)
    torch.cuda.manual_seed_all(17)
    snap=cfg["snapshot_dir"]
    proc=processor_for(key,cfg)
    if key=="deepseek":
        from deepseek_vl.models import MultiModalityCausalLM
        model=MultiModalityCausalLM.from_pretrained(snap,local_files_only=True,torch_dtype=torch.bfloat16,device_map="cuda:0")
        language=model.language_model
        vision=model.vision_model
        frozen_interface={"vision":vision,"aligner":model.aligner}
    else:
        if key=="qwen2":
            from transformers import Qwen2VLForConditionalGeneration as Constructor
        else:
            from transformers import AutoModelForImageTextToText as Constructor
        quant=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,bnb_4bit_use_double_quant=True,
            llm_int8_skip_modules=["visual","lm_head"])
        model=Constructor.from_pretrained(snap,local_files_only=True,torch_dtype=torch.bfloat16,
                   attn_implementation="sdpa",quantization_config=quant,device_map={"":"cuda:0"})
        language=model
        vision=model.visual
        frozen_interface={"vision":vision}
    for parameter in model.parameters(): parameter.requires_grad_(False)
    projection_names={"q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"}
    module_names=[n for n,_ in language.named_modules() if n.split(".")[-1] in projection_names
                  and re.search(r"(?:^|\.)layers\.\d+\.(self_attn|mlp)\.",n)
                  and not re.search(r"(?:^|\.)(visual|vision_model|merger|aligner)(?:\.|$)",n)]
    groups={n.rsplit(".",2)[0] for n in module_names}
    config=getattr(language.config,"text_config",language.config)
    assert len(module_names)==7*config.num_hidden_layers and len(groups)==config.num_hidden_layers,(len(module_names),groups)
    tuned=get_peft_model(language,LoraConfig(r=16,lora_alpha=32,lora_dropout=.05,bias="none",
                    task_type="CAUSAL_LM",target_modules=module_names,init_lora_weights=True))
    if key=="deepseek": model.language_model=tuned
    tuned.config.use_cache=False
    tuned.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant":False})
    tuned.train()
    for m in frozen_interface.values(): m.eval()
    params=[p for p in model.parameters() if p.requires_grad]
    named=[n for n,p in model.named_parameters() if p.requires_grad]
    assert len(named)==2*len(module_names) and all(".lora_" in n for n in named),named
    assert all(p.dtype==torch.float32 for p in params)
    fixed_before=digest_state({n:p for n,p in model.named_parameters() if not p.requires_grad})
    adapter_before=digest_state(get_peft_model_state_dict(tuned))
    optimizer=torch.optim.AdamW(params,lr=5e-5 if key=="qwen3" else 1e-4,betas=(.9,.999),eps=1e-8,weight_decay=0)
    dest=ROOT/"adapters"/key
    dest.mkdir(parents=True,exist_ok=True)
    if resume:
        d=torch.load(dest/"resume.pt",map_location="cpu",weights_only=False)
        assert d["initial_sha"]==adapter_before and d["frozen_sha"]==fixed_before
        set_peft_model_state_dict(tuned,d["adapter"])
        assert digest_state(get_peft_model_state_dict(tuned))==d["adapter_sha"]
        optimizer.load_state_dict(d["optimizer"])
        torch.set_rng_state(d["cpu_rng"])
        torch.cuda.set_rng_state_all(d["cuda_rng"])
        random.setstate(d["python_rng"])
        np.random.set_state(d["numpy_rng"])
        first=d["step"]+1
    else:
        first=1
    write(dest/f"meta_{first}.json",dict(model=key,peft=peft.__version__,layers=config.num_hidden_layers,
          module_names=module_names,trainable_params=sum(p.numel() for p in params),
          init_sha=adapter_before,frozen_sha=fixed_before,start_step=first,resumed=resume))
    training=read(ROOT/"training.json")["training"]
    dtype_log=[]
    def check_pixel(_module,args):
        t=args[0]
        assert t.is_floating_point() and bool(t.isfinite().all())
        low,high=float(t.min()),float(t.max())
        assert -10<low<high<10
        dtype_log.append(dict(dtype=str(t.dtype),shape=list(t.shape),min=low,max=high))
    with ExitStack() as stack:
        if key=="qwen2":
            from vision_float_dtype import guard_float_input_dtype
            stack.enter_context(guard_float_input_dtype(vision))
        hook_module = vision if key=="deepseek" else vision.patch_embed
        handle=hook_module.register_forward_pre_hook(check_pixel)
        stack.callback(handle.remove)
        torch.cuda.reset_peak_memory_stats()
        for step in range(first,end_step+1):
            if time.time()>deadline-30: raise TimeoutError("Training budget exhausted")
            begin=time.monotonic()
            optimizer.zero_grad(set_to_none=True)
            losses=[]
            start_count=len(dtype_log)
            ordered=training[(step-1)*8:step*8]
            weights=coefficients(key,ordered)
            lengths=[]
            for example,weight in zip(ordered,weights):
                inputs,labels,info=encode(key,proc,cfg,example,open_rgb(example))
                inputs={k:t.cuda() for k,t in inputs.items()}
                labels=labels.cuda()
                if key=="deepseek":
                    from einops import rearrange
                    with torch.no_grad():
                        pixels=inputs["pixel_values"].to(torch.bfloat16)
                        imgs=rearrange(pixels,"b n c h w -> (b n) c h w")
                        embeds=model.aligner(vision(imgs))
                        embeds=rearrange(embeds,"(b n) t d -> b (n t) d",b=1)
                        text=tuned.get_input_embeddings()(inputs["input_ids"].clamp_min(0))
                        mask=inputs["images_seq_mask"].unsqueeze(-1).expand_as(text)
                        sources=embeds[rearrange(inputs["images_emb_mask"],"b n t -> b (n t)")].to(text.dtype)
                        joined=text.masked_scatter(mask,sources).detach()
                    out=tuned(inputs_embeds=joined,attention_mask=inputs["attention_mask"],labels=labels)
                else:
                    with torch.autocast("cuda",dtype=torch.bfloat16):
                        out=tuned(**inputs,labels=labels)
                loss=float(out.loss.detach())
                assert math.isfinite(loss)
                (out.loss*weight).backward()
                lengths.append(info['supervised'])
                losses.append(loss)
                del out
            norm=float(torch.nn.utils.clip_grad_norm_(params,1.0,error_if_nonfinite=True))
            assert norm>0 and any(p.grad is not None and bool(p.grad.ne(0).any()) for p in params)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            assert len(dtype_log)-start_count>=8
            stats=dict(model=key,step=step,loss=sum(losses)/8,grad_norm=norm,
                       weighted_loss=sum(x*w for x,w in zip(losses,weights)),
                       losses=losses,weights=weights,supervised_tokens=lengths,clipped_grad_norm=min(norm,1.0),
                       learning_rate=optimizer.param_groups[0]['lr'],optimizer_steps=step,images=[v["tile_uid"] for v in ordered],
                       visual=dtype_log[start_count:],peak_mib=torch.cuda.max_memory_allocated()/2**20,elapsed=time.monotonic()-begin)
            append(dest/"steps.jsonl",stats)
            print("UPDATE",key,step,stats["loss"],stats["peak_mib"],flush=True)
            if step in (1,6,12,18,24):
                adapted={n:t.detach().cpu().contiguous() for n,t in get_peft_model_state_dict(tuned).items()}
                h=digest_state(adapted)
                assert h!=adapter_before
                stable_fixed=digest_state({n:p for n,p in model.named_parameters() if not p.requires_grad})
                assert stable_fixed==fixed_before
                ck=dest/f"step{step:02d}"
                ck.mkdir(exist_ok=True)
                tuned.peft_config["default"].save_pretrained(ck)
                save_file(adapted,str(ck/"adapter_model.safetensors"),metadata={"format":"pt"})
                write(ck/"state.json",dict(step=step,adapter_sha=h,weight_file_sha=sha(ck/"adapter_model.safetensors"),frozen_sha=fixed_before))
                if step==1 or step==end_step:
                    temp=dest/"resume.pt.tmp"
                    torch.save(dict(adapter=adapted,optimizer=optimizer.state_dict(),step=step,initial_sha=adapter_before,
                               frozen_sha=fixed_before,adapter_sha=h,cpu_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all(),
                               python_rng=random.getstate(),numpy_rng=np.random.get_state()),temp)
                    temp.replace(dest/"resume.pt")
    print("TRAIN_DONE",key,end_step,flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("model",choices=MODELS)
    p.add_argument("--contract",action="store_true")
    p.add_argument("--end",type=int,default=1)
    p.add_argument("--resume",action="store_true")
    p.add_argument("--deadline",type=float,default=0)
    args=p.parse_args()
    cfg=setup(args.model)
    if args.contract: contract(args.model,cfg)
    else: fit(args.model,cfg,args.end,args.resume,args.deadline)

"""Run the paper's one- and two-stage prompting on original overhead photos."""

import argparse
from contextlib import contextmanager
import fcntl
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import torch
import transformers
from PIL import Image
from transformers import AutoConfig, AutoProcessor, Qwen2_5_VLForConditionalGeneration, StoppingCriteria

from prompts import FOOD_ANALYSIS, NUTRITION, ONE_STEP
from json_boundary import ANALYSIS, CONTROL, NUTRIENTS, response_end

HERE = Path(__file__).resolve().parent
VLM = HERE.parents[1]
sys.path.insert(0, str(VLM))
from scripts.predict import BASELINE, load_ids, save_metadata

CHECKPOINT = Path('/tmp/NutriScan_Qwen2.5-VL-72B-Instruct-AWQ')
MANIFEST = BASELINE / 'manifests/author_test_candidate.csv'
PHOTOS = BASELINE / 'data/nutrition5k_dataset/imagery/realsense_overhead'


def template(processor, text):
    messages = [{'role': 'user', 'content': [{'type': 'image'}, {'type': 'text', 'text': text}]}]
    return processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


@contextmanager
def shared_vision_features(model):
    """All three prompts in this batch see the same ordered images at native resolution."""
    original = model.visual.forward
    cached = None

    def vision_forward(pixels, grid_thw):
        nonlocal cached
        if cached is None:
            lengths = grid_thw.prod(dim=1).tolist()
            parts = pixels.split(lengths, dim=0)
            cached = torch.cat([original(part, grid_thw=grid.unsqueeze(0))
                                for grid, part in zip(grid_thw, parts, strict=True)], dim=0)
        return cached

    model.visual.forward = vision_forward
    try:
        yield
    finally:
        model.visual.forward = original


class CompleteResponse(StoppingCriteria):
    def __init__(self, tokenizer, width, rows, fields):
        self.tokenizer = tokenizer
        self.width = width
        self.fields = fields
        self.ends = [None] * rows
        self.tokens = tokenizer.convert_ids_to_tokens

    def __call__(self, input_ids, scores, **kwargs):
        # Check the whole decoded answer only when the latest token could close it.
        # Qwen's byte-level tokens leave these ASCII delimiter characters intact.
        last = self.tokens(input_ids[:, -1].tolist())
        for r, token in enumerate(last):
            if self.ends[r] is None and ('}' in token or '`' in token):
                text = self.tokenizer.decode(input_ids[r,self.width:], skip_special_tokens=True,
                                             clean_up_tokenization_spaces=False)
                end = response_end(text, self.fields)
                if end is not None:
                    self.ends[r] = (input_ids.shape[1] - self.width, end)
        return torch.tensor([s is not None for s in self.ends], dtype=torch.bool, device=input_ids.device)


def generate(model, processor, images, prompts, seed, fields):
    torch.manual_seed(seed)
    inputs = processor(text=[template(processor, p) for p in prompts], images=images,
                       padding=True, return_tensors='pt').to('cuda:0')
    boundary = CompleteResponse(processor.tokenizer, inputs.input_ids.shape[1], len(images), fields)
    generated = model.generate(**inputs, do_sample=True, temperature=0.5, top_p=1.0, top_k=0,
                               repetition_penalty=1.0, max_new_tokens=1024, use_cache=True,
                               stopping_criteria=[boundary])
    eos = set(model.generation_config.eos_token_id)
    rows = []
    for row, ids in enumerate(generated[:, inputs.input_ids.shape[1]:].tolist()):
        if boundary.ends[row] is not None:
            count, end = boundary.ends[row]
            text = processor.tokenizer.decode(ids[:count], skip_special_tokens=True, clean_up_tokenization_spaces=False)
            rows.append({'response':text[:end], 'ended_with_eos':False, 'tokens':count,
                         'finish_reason':'complete_json'})
            continue
        stop = next((i for i, token in enumerate(ids) if token in eos), None)
        tokens = ids if stop is None else ids[:stop]
        text = processor.tokenizer.decode(tokens, skip_special_tokens=True, clean_up_tokenization_spaces=False)
        rows.append({'response': text, 'ended_with_eos': stop is not None, 'tokens': len(tokens)+int(stop is not None),
                     'finish_reason':'eos' if stop is not None else 'max_tokens'})
    return rows


def checkpoint_stage(path, group, kernel, run):
    if path.exists():
        state = json.loads(path.read_text())
        if state['dishes'] != group or state['kernel'] != kernel:
            raise ValueError(f'Partial batch mismatch: {path}')
        return state['outputs']
    outputs = run()
    save_metadata(path, {'dishes':group, 'kernel':kernel, 'outputs':outputs})
    return outputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, default=CHECKPOINT)
    parser.add_argument('--output-dir', type=Path, default=HERE/'results')
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--batch-start', type=int, default=0)
    parser.add_argument('--batch-end', type=int)
    parser.add_argument('--limit', type=int)
    args = parser.parse_args()
    ids = load_ids(MANIFEST)[:args.limit]
    if not ids or args.batch_size < 1:
        raise ValueError('Need a nonempty dish set and positive batch size.')
    folder = args.output_dir / 'batches'
    folder.mkdir(parents=True, exist_ok=True)
    locks = args.output_dir / '.locks'
    locks.mkdir(exist_ok=True)
    partial = args.output_dir / '.partial'
    partial.mkdir(exist_ok=True)
    meta = {
        'model_id':'Qwen/Qwen2.5-VL-72B-Instruct-AWQ',
        'model_revision': 'c8b87d4b81f34b6a147577a310d7e75f0698f6c2',
        'model_config_sha256': hashlib.sha256((args.model/'config.json').read_bytes()).hexdigest(),
        'temperatures': [0.5]*3, 'max_new_tokens':1024, 'top_p':1.0, 'top_k':0,
        'seed':42, 'batch_size':args.batch_size, 'num_dishes':len(ids),
        'test_manifest_sha256':hashlib.sha256(MANIFEST.read_bytes()).hexdigest(),
        'transformers':transformers.__version__, 'torch':str(torch.__version__),
        'input_image':'original RGB, native Qwen2.5-VL processor',
        'prompts_sha256':hashlib.sha256((HERE/'prompts.py').read_bytes()).hexdigest(),
        'prompts':{'control':ONE_STEP,'stage1':FOOD_ANALYSIS,'stage2':NUTRITION},
        'source':'Khlaisamniang et al. CVPR Workshops 2025 Figure 4 and supplement Tables 6–8,12',
    }
    config_file = args.output_dir/'config.json'
    if config_file.exists() and json.loads(config_file.read_text())!=meta:
        raise ValueError('Configuration differs from existing run.')
    if not config_file.exists():
        save_metadata(config_file,meta)
    batches=[ids[n:n+args.batch_size] for n in range(0,len(ids),args.batch_size)]
    unfinished=[]
    for n,group in enumerate(batches):
        if n<args.batch_start or (args.batch_end is not None and n>=args.batch_end):
            continue
        fname=folder/f'{n:04d}.jsonl'
        if not fname.exists():
            unfinished.append((n,group,fname))
    if not unfinished:
        return
    torch.set_num_threads(2)
    processor=AutoProcessor.from_pretrained(args.model,local_files_only=True,use_fast=True)
    processor.tokenizer.padding_side='left'
    device_count=torch.cuda.device_count()
    if device_count not in (1,2):
        raise ValueError('Use either one 80 GB GPU or two 40 GB GPUs.')
    if device_count==1:
        placement={'':0}
    else:
        placement={'visual':0,'model.embed_tokens':0,'model.rotary_emb':0,'model.norm':1,'lm_head':1}
        placement.update({f'model.layers.{layer}':int(layer>=39) for layer in range(80)})
    with torch.inference_mode():
        config = AutoConfig.from_pretrained(args.model, local_files_only=True)
        # The official index contains a dense lm_head.weight, like the visual tower.
        # Transformers 4.51 otherwise creates an empty AWQ head when a skip list exists.
        config.quantization_config['modules_to_not_convert'] = ['visual', 'lm_head']
        model, load_info = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            args.model, config=config, local_files_only=True, device_map=placement, torch_dtype=torch.float16,
            attn_implementation='sdpa', output_loading_info=True)
        if any(load_info.values()):
            raise RuntimeError(f'Incomplete checkpoint load: {load_info}')
        model.eval()
        from awq.modules.linear.gemm import awq_ext
        kernel = 'autoawq_cuda_c7b0e88' if awq_ext is not None else 'autoawq_triton'
        # Autoregressive decoding only consumes the last logit at each step.
        model.lm_head.register_forward_pre_hook(lambda module, args: (args[0][:, -1:, :],))
        print('Loaded model; running',len(unfinished),'batches',flush=True)
        for n,group,fname in unfinished:
            lease = (locks / fname.stem).open('w')
            try:
                fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                lease.close()
                continue
            if fname.exists():
                lease.close()
                continue
            start=time.monotonic()
            imgs=[]
            for dish in group:
                with Image.open(PHOTOS/dish/'rgb.png') as image:
                    imgs.append(image.convert('RGB'))
            with shared_vision_features(model):
                control=checkpoint_stage(partial/f'{n:04d}_control.json',group,kernel,
                    lambda:generate(model,processor,imgs,[ONE_STEP]*len(group),42+n*3,CONTROL))
                print('Batch',n,'one-step max tokens',max(r['tokens'] for r in control),flush=True)
                first=checkpoint_stage(partial/f'{n:04d}_analysis.json',group,kernel,
                    lambda:generate(model,processor,imgs,[FOOD_ANALYSIS]*len(group),43+n*3,ANALYSIS))
                print('Batch',n,'food analysis max tokens',max(r['tokens'] for r in first),flush=True)
                detail=[NUTRITION.format(food_detail=row['response']) for row in first]
                second=generate(model,processor,imgs,detail,44+n*3,NUTRIENTS)
            tmp=fname.with_suffix('.tmp')
            with tmp.open('w') as handle:
                for dish,c,a,b in zip(group,control,first,second,strict=True):
                    handle.write(json.dumps({'dish_id':dish,'kernel':kernel,'one_step':c,'stage1':a,'stage2':b},ensure_ascii=False)+'\n')
            os.replace(tmp,fname)
            for phase in ('control','analysis'):
                (partial/f'{n:04d}_{phase}.json').unlink(missing_ok=True)
            lease.close()
            print('Batch',n,'dishes',len(group),'seconds',round(time.monotonic()-start,2),flush=True)

if __name__=='__main__':
    main()

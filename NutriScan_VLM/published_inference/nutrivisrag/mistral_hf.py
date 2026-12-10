"""Run NutriVisRAG-style prompts with the official Mistral Small 3.2 BF16 weights."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import gc
import json
import os
from types import SimpleNamespace
from pathlib import Path

import numpy as np
import torch
from mistral_common.protocol.instruct.request import ChatCompletionRequest
from mistral_common.tokens.tokenizers.mistral import MistralTokenizer
from transformers import Mistral3ForConditionalGeneration

from infer import MODES, messages, normalize
from inputs import FIELDS, RESULTS, annotations, query_ids, read_neighbors


def tokenize_example(dish, mode, refs, training, tokenizer):
    system, user = messages(dish, mode, refs, training)
    keys = ", ".join(FIELDS)
    if mode.endswith("item"):
        structure = f'Return a JSON object with key "items", a list of objects with fields food, {keys}, confidence, evidence.'
    else:
        structure = f"Return a JSON object with fields {keys}, confidence, evidence."
    parts = user["content"].split("[img]")
    content = []
    for i, picture in enumerate(user["images"]):
        content.extend([{"type": "text", "text": parts[i]},
                        {"type": "image_url", "image_url": {"url": "data:image/png;base64," + picture}}])
    content.append({"type": "text", "text": parts[-1] + "\n" + structure})
    return tokenizer.encode_chat_completion(ChatCompletionRequest(messages=[system, {"role": "user", "content": content}]))


def bound_vision_batch(model):
    # Pixtral masks attention between photographs. Encoding two at a time
    # avoids allocating a dense quadratic block mask over a whole retrieval batch.
    native = model.model.get_image_features
    def batched(pixel_values, image_sizes, **kwargs):
        feats = []
        for start in range(0, len(pixel_values), 2):
            encoded = native(pixel_values=pixel_values[start:start+2], image_sizes=image_sizes[start:start+2], **kwargs)
            feats.extend(encoded.pooler_output)
        return SimpleNamespace(pooler_output=feats)
    model.model.get_image_features = batched


def generate(examples, model, tokenizer, max_tokens, with_status=False):
    ts = [x.tokens for x in examples]
    width = max(map(len, ts))
    ids = torch.full((len(ts), width), 0, device="cuda", dtype=torch.long)
    mask = torch.zeros_like(ids)
    for i, t in enumerate(ts):
        ids[i, -len(t):] = torch.tensor(t, device="cuda")
        mask[i, -len(t):] = 1
    images = [im for ex in examples for im in ex.images]
    sizes = [tuple(im.shape[-2:]) for im in images]
    assert len(set(sizes)) == 1, "Image processor emitted multiple tensor sizes"
    pixels = torch.from_numpy(np.stack(images)).to(device="cuda", dtype=torch.bfloat16)
    with torch.inference_mode():
        outputs = model.generate(input_ids=ids, attention_mask=mask, pixel_values=pixels,
                                image_sizes=torch.tensor(sizes, device="cuda"), pad_token_id=0,
                                do_sample=False, max_new_tokens=max_tokens)
    results=[]
    for row in outputs[:,width:].tolist():
        count=row.index(2) if 2 in row else len(row)
        tokens=[int(t) for t in row[:count] if t!=0]
        text=tokenizer.decode(tokens)
        results.append((text,count,'eos' if 2 in row else 'length') if with_status else text)
    return results


def parse(raw, item):
    body = raw.strip()
    if body.startswith("```") and body.endswith("```"):
        body = body.split("\n", 1)[-1][:-3].strip()
    try:
        return normalize(json.loads(body), item)
    except (ValueError, TypeError, KeyError):
        return None


def generate_batch(examples, model, tokenizer, max_tokens, split_on_oom):
    try:
        return generate(examples,model,tokenizer,max_tokens,with_status=True)
    except torch.cuda.OutOfMemoryError:
        if not split_on_oom or len(examples)==1:
            raise
    # Leave the exception scope first so the failed forward's tensors can be freed.
    gc.collect()
    torch.cuda.empty_cache()
    mid=len(examples)//2
    print(f'Retrying a GPU-memory-limited batch of {len(examples)} as {mid} and {len(examples)-mid}',flush=True)
    return (generate_batch(examples[:mid],model,tokenizer,max_tokens,True)
            +generate_batch(examples[mid:],model,tokenizer,max_tokens,True))


def schedule(pending, batch_size, lengths=None, token_limit=None):
    if not token_limit:
        return [pending[i:i+batch_size] for i in range(0,len(pending),batch_size)]
    batches=[]
    current=[]
    width=0
    for d in pending:
        next_width=max(width,lengths[d])
        if current and (len(current)==batch_size or (len(current)+1)*next_width>token_limit):
            batches.append(current)
            current=[]
            next_width=lengths[d]
        current.append(d)
        width=next_width
    if current:batches.append(current)
    return batches


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--multi-gpu", action="store_true", help="Shard BF16 layers over two visible devices")
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--end", type=int)
    p.add_argument('--ids-file',type=Path,help='Optional newline-delimited disjoint assignment of query dish IDs')
    p.add_argument("--modes", nargs="+", choices=MODES, default=MODES)
    p.add_argument("--batch", type=int, default=12)
    p.add_argument("--max-tokens", type=int, default=1200)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--shards", type=int, default=1)
    p.add_argument("--repair", action="store_true", help="Only repeat failed responses at the selected token limit")
    p.add_argument("--only-truncated",action="store_true",help="For --repair, skip failed records marked as ending naturally")
    p.add_argument("--split-on-oom",action="store_true",help="Retry large prefills in smaller batches using identical prompts and decoding settings")
    p.add_argument("--input-cache",type=Path,help="Use verified, losslessly cached official item tokens and image arrays")
    p.add_argument("--bucket-reference-size",action="store_true",help="Group by reference annotation length without precomputing query tokens")
    p.add_argument("--bucket-prompt-length",action="store_true",help="Batch similarly sized retrieval prompts; input content is unchanged")
    p.add_argument('--rag-prefill-budget',type=int,help='Limit the product of batch size and prompt length, enabling larger batches for shorter retrieval prompts')
    args = p.parse_args()
    if args.rag_prefill_budget and (args.rag_prefill_budget<=0 or not args.bucket_prompt_length):
        p.error('--rag-prefill-budget needs a positive budget and --bucket-prompt-length')
    if args.only_truncated and not args.repair:p.error('--only-truncated requires --repair')
    dest = RESULTS / "mistral_bf16"
    dest.mkdir(exist_ok=True)
    tokenizer = MistralTokenizer.from_file(str(args.model / "tekken.json"))
    placement = {"device_map": {"":0}}
    if args.multi_gpu:
        assert torch.cuda.device_count() == 2
        placement = {"device_map":"balanced","max_memory":{0:"26GiB",1:"26GiB"}}
    model = Mistral3ForConditionalGeneration.from_pretrained(
        args.model, dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True, **placement).eval()
    if args.multi_gpu:
        assert all(device not in ("cpu","disk") for device in model.hf_device_map.values()), model.hf_device_map
    bound_vision_batch(model)
    ids = query_ids()
    selected=set(ids)
    if args.ids_file:
        wanted=args.ids_file.read_text().splitlines()
        selected=set(wanted)
        if len(selected)!=len(wanted) or not selected.issubset(ids):
            p.error('--ids-file contains duplicates or an unknown query ID')
    labels = annotations()
    if args.input_cache:
        from mistral_input_cache import read_example, signature
        checked=json.loads((args.input_cache/'verified.json').read_text())
        assert all(m in checked['modes'] for m in args.modes)
        assert checked['source_signature']==signature(args.model/'tekken.json',ids,read_neighbors(),labels)
    if args.bucket_prompt_length and not args.input_cache:
        p.error('--bucket-prompt-length requires --input-cache')
    for mode in args.modes:
        refs = read_neighbors() if mode.startswith("rag") else {}
        cache = dest / ("." + mode)
        cache.mkdir(exist_ok=True)
        pending = [d for i, d in enumerate(ids) if i % args.shards == args.shard][args.start:args.end]
        pending=[d for d in pending if d in selected]
        if args.repair:
            pending = [d for d in pending if (cache/(d+".json")).exists()
                       and json.loads((cache/(d+".json")).read_text())["prediction"] is None]
            if args.only_truncated:
                pending=[d for d in pending if json.loads((cache/(d+'.json')).read_text()).get('finish_reason','length')=='length']
        else:
            pending = [d for d in pending if not (cache/(d+".json")).exists()]
        if args.bucket_reference_size and mode.startswith("rag"):
            byte_counts={dish:len(json.dumps(entry,separators=(",",":"))) for dish,entry in labels.items()}
            pending.sort(key=lambda d:sum(byte_counts[r["dish_id"]] for r in refs[d]))
        lengths={}
        if args.bucket_prompt_length:
            # The retrieval text length is also a query-label-free scheduling proxy
            # for the number of items; it is never passed to the vanilla prompt.
            lengths={d:len(json.loads((args.input_cache/'rag_item'/f'{d}.json').read_text())['tokens']) for d in pending}
            pending.sort(key=lengths.get)
        budget=args.rag_prefill_budget if mode.startswith('rag') else None
        batch_size = min(8, args.batch) if mode.startswith('rag') and not budget else args.batch
        batches=schedule(pending,batch_size,lengths,budget)
        prefetch = ThreadPoolExecutor(max_workers=4) if args.input_cache else None
        def queue(dishes):
            return {d:prefetch.submit(read_example,args.input_cache,mode,d) for d in dishes} if prefetch else {}
        upcoming=queue(batches[0]) if batches else {}
        done=0
        for index,batch in enumerate(batches):
            ready=upcoming;upcoming=queue(batches[index+1]) if index+1<len(batches) else {}
            done+=len(batch)
            if not args.repair:
                batch = [d for d in batch if not (cache/(d+".json")).exists()]
                if not batch: continue
            examples = [ready[d].result() if prefetch else tokenize_example(d, mode, refs, labels, tokenizer) for d in batch]
            answers = generate_batch(examples,model,tokenizer,args.max_tokens,args.split_on_oom)
            for dish,(raw,count,reason) in zip(batch,answers):
                rec = {"dish_id": dish, "prediction": parse(raw, mode.endswith("item")), "response": raw,
                       'generated_tokens':count,'finish_reason':reason}
                if args.repair:
                    original = json.loads((cache / (dish + ".json")).read_text())
                    rec["initial_response"] = original.get("initial_response", original["response"])
                    rec["initial_generated_tokens"] = original.get("initial_generated_tokens",original.get("generated_tokens"))
                    rec["initial_finish_reason"] = original.get("initial_finish_reason",original.get("finish_reason"))
                    rec["retry_token_limit"] = args.max_tokens
                tmp = cache / (dish + f".{os.getpid()}.tmp")
                tmp.write_text(json.dumps(rec))
                tmp.replace(cache / (dish + ".json"))
            print(mode, done, "/", len(pending), flush=True)
        if prefetch:prefetch.shutdown()
        if all((cache / (dish + ".json")).is_file() for dish in ids):
            tmp = dest / (mode + f".{os.getpid()}.tmp")
            tmp.write_text("".join((cache / (d + ".json")).read_text() + "\n" for d in ids))
            tmp.replace(dest / (mode + ".jsonl"))


if __name__ == "__main__":
    main()

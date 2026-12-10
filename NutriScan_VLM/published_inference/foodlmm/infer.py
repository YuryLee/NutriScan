"""Run the public FoodLMM-Chat checkpoint's five whole-dish regression heads."""
import argparse
import csv
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parents[1]
BASELINE = PROJECT.parent / 'NutriScan_baseline'
sys.path.insert(0, str(ROOT / 'runtime'))
sys.path.insert(0, str(ROOT / 'upstream'))

import torch
from PIL import Image
from transformers import AutoTokenizer, CLIPImageProcessor
from model.LISA import LISAForCausalLM
from model.llava.mm_utils import tokenizer_image_token
from model.llava.model.language_model.llava_llama import LlavaConfig
from utils.conversation import conv_templates
from utils.nutrition5k_dataset import TOTAL_DETAILS_NUTRITION

PROMPT = 'Can you provide the total nutritional values for the whole dish?'
HEADS = {
    'mass_g': ('MASS', 'mass', 'mass'),
    'calories_kcal': ('CAL', 'calorie', 'calorie'),
    'fat_g': ('FAT', 'fat', 'fat'),
    'carb_g': ('CARB', 'carbohydrate', 'carb'),
    'protein_g': ('PRO', 'protein', 'protein'),
}
MANIFEST = BASELINE / 'manifests/author_test_candidate.csv'
IMAGES = BASELINE / 'data/nutrition5k_dataset/imagery/realsense_overhead'
OUT = ROOT / 'results'


def prompt_and_photo(img):
    state = conv_templates['conv_food_assistant'].copy()
    state.append_message(state.roles[0], (PROMPT + '\n<image>', img, 'Default'))
    state.append_message(state.roles[1], None)
    return state.get_prompt(), state.get_images(return_pil=True)[0]


def get_model():
    checkpoint = ROOT / 'checkpoint'
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, use_fast=False, local_files_only=True)
    tokenizer.pad_token = tokenizer.unk_token
    kwargs = {}
    for symbol, arg, _ in [('SEG','seg','seg'), *HEADS.values()]:
        total_token = '[SEG]' if symbol == 'SEG' else f'[{symbol}_TOTAL]'
        kwargs[arg+'_token_idx'] = tokenizer.convert_tokens_to_ids(total_token)
        for i in range(1,21):
            kwargs[f'{arg}_token_idx_{i}'] = tokenizer.convert_tokens_to_ids(f'[{symbol}{i}]')
    assert all(token != tokenizer.unk_token_id for token in kwargs.values())
    config = LlavaConfig.from_pretrained(checkpoint, local_files_only=True)
    config.mm_vision_tower = config.vision_tower = str(ROOT / 'clip')
    model, info = LISAForCausalLM.from_pretrained(
        checkpoint, config=config, output_loading_info=True, torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True, local_files_only=True, **kwargs
    )
    if info['missing_keys'] or info['mismatched_keys'] or info['error_msgs']:
        raise RuntimeError(f'Unloaded or mismatched official parameters: {info}')
    model.get_model().initialize_vision_modules(model.config)
    model.config.eos_token_id = tokenizer.eos_token_id
    model.config.bos_token_id = tokenizer.bos_token_id
    model.config.pad_token_id = tokenizer.pad_token_id
    model = model.to(device='cuda', dtype=torch.bfloat16).eval()
    processor = CLIPImageProcessor.from_pretrained(ROOT / 'clip',local_files_only=True)
    return model, tokenizer, processor


@torch.inference_mode()
def predict(model, tokenizer, processor, meals, new_tokens, native_generation=False, fixed_template=False, image_root=IMAGES):
    inputs = []
    for dish in meals:
        with Image.open(image_root / dish / 'rgb.png') as file:
            prompt, photo = prompt_and_photo(file.convert('RGB'))
        inputs.append(photo)
    pixels = processor(images=inputs, return_tensors='pt').pixel_values.cuda().bfloat16()
    prefix = tokenizer_image_token(prompt, tokenizer, return_tensors='pt').cuda()
    ids = prefix.unsqueeze(0).expand(len(inputs), -1).contiguous()
    if fixed_template:
        answer = TOTAL_DETAILS_NUTRITION[0].format(
            total_weight='[MASS_TOTAL]', total_calories='[CAL_TOTAL]', total_fat='[FAT_TOTAL]',
            total_carbo='[CARB_TOTAL]', total_protein='[PRO_TOTAL]')
        full = tokenizer_image_token(prompt+' '+answer+'</s>', tokenizer, return_tensors='pt').cuda()
        assert torch.equal(full[:prefix.numel()],prefix)
        output_ids = full.unsqueeze(0).expand(len(inputs), -1).contiguous()
    else:
        outputs = model.generate(
            images=pixels, input_ids=ids, attention_mask=torch.ones_like(ids),
            max_new_tokens=new_tokens, do_sample=False, num_beams=1, use_cache=not native_generation,
            output_hidden_states=native_generation, return_dict_in_generate=True,
            pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id,
            bos_token_id=tokenizer.bos_token_id,
        )
        output_ids = outputs.sequences
    # evaluate() reads the final full forward pass, excludes the last generated
    # token, expands the image into patches and selects by get_token_mask().
    # Replaying the generated sequence once supplies precisely that input while
    # permitting a KV cache in the text-generation loop.
    if native_generation and not fixed_template:
        positions = outputs.hidden_states[-1]
    else:
        replay = output_ids[:, :-1]
        positions = model(input_ids=replay, attention_mask=torch.ones_like(replay),
                          images=pixels, past_key_values=None, use_cache=False,
                          return_dict=True).hidden_states
    masks = model.get_token_mask(output_ids, positions.device, is_train=False)[1:6]
    assert positions.shape[:2] == masks[0].shape
    generated = output_ids[:, prefix.numel():]
    projected = model.model.text_hidden_fcs[0](positions)
    results = []
    for ix, dish in enumerate(meals):
        sequence = generated[ix]
        stops = (sequence==tokenizer.eos_token_id).nonzero(as_tuple=True)[0]
        length = int(stops[0])+1 if stops.numel() else sequence.numel()
        sequence = sequence[:length]
        totals, emitted = {}, {}
        for (field,(symbol,_,head)),mask in zip(HEADS.items(),masks):
            token_id = tokenizer.convert_tokens_to_ids(f'[{symbol}_TOTAL]')
            selected = projected[ix, mask[ix]]
            assert selected.shape[0] == (sequence==token_id).sum().item()
            values = getattr(model,'total_'+head+'_head')(selected).flatten().float().tolist()
            emitted[field] = values
            totals[field] = values[0] if len(values)==1 and math.isfinite(values[0]) else None
        results.append(dict(
            dish_id=dish, raw=tokenizer.decode(sequence,skip_special_tokens=False),
            head_values=emitted, predictions=totals, response_tokens=length,
            natural_eos=None if fixed_template else bool(stops.numel()),
        ))
    return results


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--rank', type=int, default=0)
    parser.add_argument('--world-size',type=int,default=1)
    parser.add_argument('--batch',type=int,default=8)
    parser.add_argument('--limit',type=int)
    parser.add_argument('--manifest',type=Path,default=MANIFEST)
    parser.add_argument('--image-root',type=Path,default=IMAGES)
    parser.add_argument('--output',type=Path)
    parser.add_argument('--max-new-tokens',type=int,default=256)
    parser.add_argument('--native-generation',action='store_true',help='Use uncached generation and the terminal hidden states as in upstream evaluate().')
    parser.add_argument('--check-native-first',action='store_true',help='Compare cached and upstream uncached generation on the first meal.')
    parser.add_argument('--fixed-template',action='store_true',help='Read all five heads with the author-supplied blank response template.')
    parser.add_argument('--extend-free',action='store_true',help='Regenerate only length-limited free answers with the demo limit of 512 tokens.')
    args=parser.parse_args()
    with args.manifest.open() as handle:
        dishes=[row['dish_id'] for row in csv.DictReader(handle)][:args.limit]
    selected=dishes[args.rank::args.world_size]
    output_dir = ROOT/'fixed_results' if args.fixed_template else OUT
    output_dir.mkdir(exist_ok=True)
    if args.extend_free:
        base = {row['dish_id']:row for file in OUT.glob('predictions_rank*.jsonl')
                for row in (json.loads(line) for line in file.read_text().splitlines())}
        if base.keys()!=set(dishes):
            raise ValueError('All initial free responses are required before extending')
        selected=[dish for dish in selected if not base[dish]['natural_eos']]
        args.output=OUT/'extended_512.jsonl'
        args.max_new_tokens=512
    out=args.output or output_dir / f'predictions_rank{args.rank}.jsonl'
    done=[json.loads(line)['dish_id'] for line in out.read_text().splitlines()] if out.exists() else []
    if done!=selected[:len(done)]:
        raise ValueError('Partial output does not match the test split')
    if len(done)==len(selected):
        return
    model, tokenizer, processor = get_model()
    if args.check_native_first:
        fast, = predict(model,tokenizer,processor,selected[:1],args.max_new_tokens,image_root=args.image_root)
        native, = predict(model,tokenizer,processor,selected[:1],args.max_new_tokens,True,image_root=args.image_root)
        comparison = dict(dish_id=selected[0], same_text=fast['raw']==native['raw'],
                          same_heads=fast['head_values']==native['head_values'],
                          cached=fast,native=native)
        (OUT/'native_check.json').write_text(json.dumps(comparison,indent=2,allow_nan=False)+'\n')
        print('native validation',comparison['same_text'],comparison['same_heads'],flush=True)
    with out.open('a') as handle:
        for offset in range(len(done),len(selected),args.batch):
            meals = selected[offset:offset+args.batch]
            # Retain the original batch width for the regenerated answers.
            batch = meals + [meals[-1]]*(args.batch-len(meals)) if args.extend_free else meals
            rows=predict(model, tokenizer, processor, batch, args.max_new_tokens, args.native_generation,
                         args.fixed_template, image_root=args.image_root)[:len(meals)]
            for row in rows:
                handle.write(json.dumps(row,allow_nan=False)+'\n')
            handle.flush()
            print('processed',offset+len(rows),'/',len(selected),flush=True)


if __name__=='__main__':
    main()

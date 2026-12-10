"""Cross-check persisted Ollama responses, query identity and coverage for both libraries."""
import json
import math
from collections import Counter
from statistics import mean, median

from infer import normalize, protocol_digest
from inputs import BASE, FIELDS, RESULTS, manifest, query_ids


def audit(mode, folder, ids, gold):
    records = [json.loads(line) for line in (folder/(mode+'.jsonl')).read_text().splitlines()]
    assert [r['dish_id'] for r in records] == ids and len(set(ids)) == len(ids)
    n_images = 1 if mode=='vanilla_meal' else 6
    config = json.loads((folder/(mode+'.config.json')).read_text())
    assert config['request_protocol_sha256']==protocol_digest() and config['queries']==ids
    assert config['truncate'] is False and config['shift'] is False
    for row in records:
        raw = json.loads(row['response'])
        assert normalize(raw,False) == row['prediction']
        assert len(row['prediction'])==5 and all(math.isfinite(v) for v in row['prediction'].values())
        assert row['image_count']==n_images and 0 < row['context_tokens'] < config['context']
        assert 0 < row['tokens'] <= config['max_tokens']
        assert isinstance(raw['evidence'],str)
    contexts = [r['context_tokens'] for r in records]
    stats = dict(count=len(records),five_values=len(records),image_count=n_images,
                 natural_stops=sum(r['finish']=='stop' for r in records),
                 context_tokens_min=min(contexts),context_tokens_median=median(contexts),context_tokens_max=max(contexts),
                 confidence_in_unit_interval=sum(0<=json.loads(r['response'])['confidence']<=1 for r in records),
                 nonempty_evidence=sum(bool(json.loads(r['response'])['evidence'].strip()) for r in records),
                 port_counts=dict(Counter(r['server_port'] for r in records)))
    rows = {r['dish_id']:r for r in records}
    stats['mae'] = errors(rows,ids,gold)
    return rows,stats


def errors(rows,ids,gold):
    return {field:mean(abs(rows[d]['prediction'][field]-gold[d][field]) for d in ids) for field in FIELDS}


def main():
    ids = query_ids()
    split = BASE/'data/nutrition5k_dataset/dish_ids/splits'
    official_test = set((split/'depth_test_ids.txt').read_text().split())
    strict_ids = [d for d in ids if d in official_test]
    assert len(ids)==649 and len(strict_ids)==90
    gold = {r['dish_id']:{f:float(r[col]) for f,col in FIELDS.items()} for r in manifest('test')}
    a,astats = audit('vanilla_meal',RESULTS,ids,gold)
    b,bstats = audit('rag_meal',RESULTS,ids,gold)
    strict = RESULTS/'ollama_official90'
    c,cstats = audit('rag_meal',strict,strict_ids,gold)
    full = json.loads((RESULTS/'neighbors.json').read_text())
    sub = json.loads((RESULTS/'neighbors_official90.json').read_text())
    assert set(sub)==set(strict_ids)
    equal=[d for d in strict_ids if [x['dish_id'] for x in sub[d]]==[x['dish_id'] for x in full[d]]]
    strict_reference = set((split/'depth_train_ids.txt').read_text().split()) & {r['dish_id'] for r in manifest('train')}
    assert len(strict_reference)==2182 and strict_reference.isdisjoint(strict_ids)
    assert all(len(refs)==5 and all(item['dish_id'] in strict_reference for item in refs) for refs in sub.values())
    obj={'vanilla_649':astats,'rag_649':bstats,'strict_rag_90':cstats,
         'same_90_vanilla_mae':errors(a,strict_ids,gold),'same_90_course_library_mae':errors(b,strict_ids,gold),
         'strict_queries_with_same_five_ordered_refs':len(equal),
         'same_five_exact_calorie_predictions':sum(b[k]['prediction']['calories_kcal']==c[k]['prediction']['calories_kcal'] for k in equal)}
    (RESULTS/'ollama_audit.json').write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')
    print(json.dumps(obj,indent=2,allow_nan=False))


if __name__=='__main__':
    main()

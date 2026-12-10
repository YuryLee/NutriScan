"""Reparse saved answers in generation order using the paper's range-midpoint rule."""
import argparse
import json
from pathlib import Path
from run import extracted


def audit(directory):
    f=directory/'predictions.jsonl';rows=list(map(json.loads,f.open()));changed=[]
    for r in rows:
        answers=[extracted(s) for s in r['responses']];i=next((i for i,x in enumerate(answers) if x is not None),None)
        final={'calories_kcal':answers[i]} if i is not None else None
        if final!=r['prediction']:changed.append({'dish_id':r['dish_id'],'before':r['prediction'],'after':final})
        r['prediction']=final;r['accepted_response']=i+1 if i is not None else None
        if i is None and not r.get('fallback_to_rgb') and len(r['responses'])<6:
            raise ValueError(f"Unresolved plate with remaining retries: {r['dish_id']}")
    tmp=f.with_suffix('.tmp');tmp.write_text(''.join(json.dumps(r,allow_nan=False)+'\n' for r in rows));tmp.replace(f)
    p=directory/'extraction_audit.json';previous=json.loads(p.read_text()) if p.exists() else []
    if isinstance(previous,dict):
        if changed:previous.setdefault('subsequent_updates',[]).extend(changed)
    else:previous+=changed
    if changed or not p.exists():p.write_text(json.dumps(previous,indent=2)+'\n')
    print(directory.name,'reparsed',len(rows),'updates',len(changed))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('directory',type=Path);audit(p.parse_args().directory)

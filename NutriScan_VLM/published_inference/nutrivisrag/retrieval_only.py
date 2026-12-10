"""NutriVisRAG paper's retrieval-only control and reference image audit."""
import json
from statistics import median
from inputs import RESULTS, annotations, read_neighbors

def main():
    labels = annotations()
    paths = [RESULTS/"neighbors.json", RESULTS/"neighbors_official90.json"]
    for path in paths:
        if not path.exists():
            continue
        nn = json.loads(path.read_text())
        rows = []
        for dish, refs in nn.items():
            weights = [r["cosine"] for r in refs]
            total = sum(weights)
            pred = {k: sum(w*labels[r["dish_id"]]["total"][k] for w,r in zip(weights,refs))/total
                    for k in labels[refs[0]["dish_id"]]["total"]}
            rows.append({"dish_id":dish, "prediction":pred})
        out = RESULTS/path.name.replace("neighbors", "retrieval_only").replace(".json", ".jsonl")
        out.write_text("".join(json.dumps(r)+"\n" for r in rows))
        sims = [refs[0]["cosine"] for refs in nn.values()]
        gaps = [abs(int(dish[5:])-int(refs[0]["dish_id"][5:])) for dish,refs in nn.items()]
        print(path.name,"n",len(rows),"median top similarity",median(sims),"nearest within 180 sec",sum(g<180 for g in gaps))

if __name__ == "__main__":
    main()

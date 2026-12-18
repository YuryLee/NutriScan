"""Exact name match, matched portion size, nutrient errors and clustered contrasts.

Scoring alone reads test item labels. No corrections from image IDs or test menus.
"""

import json
import argparse
from collections import Counter
from pathlib import Path
import numpy as np
from cohort import RUN, VLM, FIELDS, day, dump, read, save_csv, load
from items_protocol import EXP, PROMPT, truths
from predict_items import decode

SPLIT = RUN / "masked_joint/split"
SETS = ["cafe1", "cafe2", "dfood"]
DEN = json.loads((EXP / "densities.json").read_text())
assert list(FIELDS) == DEN["fields"]
TABLE = DEN["density"]
FALLBACK = DEN["unknown"]
Y = {
    s: {
        r["dish_id"]: np.array([float(r[k]) for k in FIELDS])
        for r in read(SPLIT / (s + ".csv"))
    }
    for s in SETS
}
SD = np.std([[float(r[k]) for k in FIELDS] for r in load("joint_train")], axis=0)
GROUP = {
    r["dish_id"]: r["participant_group"]
    for r in read(VLM / "chinese_external/groups.csv")
}
ASSIGN = {k: GROUP[k] if s == "dfood" else day(k) for s, lst in Y.items() for k in lst}
KEYS = set(ASSIGN)
assert (
    len(KEYS) == 1354
    and KEYS.isdisjoint({r["dish_id"] for r in load("joint_train")})
)


def direct_reference(workbook):
    """Load only the direct model comparator; it never participates in selection."""
    if workbook is None:
        values = {
            r["dish_id"]: np.array([float(r["visible_visible_" + k]) for k in FIELDS])
            for r in read(RUN / "masked_to_visible/cross_predictions.csv")
            if r["model"] == "qwen"
        }
    else:
        from openpyxl import load_workbook

        wb = load_workbook(workbook, read_only=True, data_only=True)
        values = {}
        truth = {key: y for group in Y.values() for key, y in group.items()}
        try:
            rows = wb["逐图预测"].values
            next(rows)
            next(rows)
            headers = next(rows)
            if not all(h.startswith("Qwen 直接") for h in headers[13:18]):
                raise ValueError("Unexpected workbook columns")
            for r in rows:
                key = r[1]
                if key in values:
                    raise ValueError(f"Duplicate image ID: {key}")
                np.testing.assert_allclose(r[3:8], truth[key], rtol=1e-11, atol=1e-12)
                values[key] = np.array(r[13:18], dtype=float)
        finally:
            wb.close()
    if set(values) != KEYS or not np.isfinite(list(values.values())).all():
        raise ValueError("Expected all 1,354 direct model predictions")
    return values


def total(items):
    return sum(g * np.array(TABLE.get(n, FALLBACK)) for n, g in items.items())


def estimate(s, answers, truth):
    y = Y[s]
    good = [i for i in y if answers[i]]
    if not good:
        raise ValueError(s)
    gt = np.stack([y[k] for k in good])
    pred = np.stack([total(answers[k]) for k in good])
    mae = abs(pred - gt).mean(axis=0)
    count = sum(len(answers[k]) for k in good)
    actual = sum(len(truth[k]) for k in good)
    match = [(k, n) for k in good for n in answers[k] if n in truth[k]]
    grams = [abs(answers[k][j] - truth[k][j]) for k, j in match]
    unknown = Counter(n for k in good for n in answers[k] if n not in TABLE)
    unknown_g = sum(g for k in good for n, g in answers[k].items() if n not in TABLE)
    return dict(
        domain=s,
        n=len(y),
        invalid=len(y) - len(good),
        score=float(np.mean(mae / SD)),
        **dict(zip(FIELDS, mae.tolist())),
        n_pred=count,
        n_gold=actual,
        n_hit=len(match),
        precision=len(match) / count,
        recall=len(match) / actual,
        f1=2 * len(match) / (count + actual),
        matched_g=float(np.mean(grams)) if grams else None,
        ood=sum(unknown.values()),
        ood_mass=unknown_g / pred[:, 1].sum(),
        exact_sets=sum(set(answers[k]) == set(truth[k]) for k in good) / len(good),
        matched_mae_median=float(np.median(grams)) if grams else None,
    )


def intervals(domain, ids, old, new):
    y = np.stack([Y[domain][k] for k in ids])
    delta = abs(np.stack([new[k] for k in ids]) - y) - abs(
        np.stack([old[k] for k in ids]) - y
    )
    gs, ix = np.unique([ASSIGN[k] for k in ids], return_inverse=True)
    tot = np.zeros((len(gs), len(FIELDS)))
    np.add.at(tot, ix, delta)
    rng = np.random.default_rng(42)
    w = rng.multinomial(len(gs), [1 / len(gs)] * len(gs), size=10000)
    stats = (w @ tot) / (w @ np.bincount(ix))[:, None]
    val = np.column_stack([stats, np.mean(stats / SD, axis=1)])
    lo, hi = np.quantile(val, [0.025, 0.975], axis=0)
    pred = np.column_stack([delta, np.mean(delta / SD, axis=1)])
    return [
        dict(
            domain=domain,
            n=len(ids),
            groups=len(gs),
            metric=f,
            delta=d,
            lo=low,
            hi=h,
            win=int((pred[:, j] < 0).sum()),
        )
        for j, (f, d, low, h) in enumerate(
            zip((*FIELDS, "SD-NMAE"), pred.mean(axis=0), lo, hi)
        )
    ]


def score(end, reference_workbook=None):
    gt_path = EXP / "eval/truth.json"
    if not gt_path.exists():
        truth = truths(sorted(KEYS), testing=True)
        assert all(all(n in TABLE for n in v) and len(v) > 0 for v in truth.values())
        dump(gt_path, truth)
    truth = json.loads(gt_path.read_text())
    oracle = [estimate(s, truth, truth) for s in SETS]
    save_csv(EXP / "eval/table_check.csv", oracle)
    if end == 0:
        for r in oracle:
            print(
                r["domain"], [round(r[k], 5) for k in ("score", *FIELDS)], r["n_gold"]
            )
        return
    rows = []
    rounds = []
    by_epoch = {}
    for ep in range(1, end + 1):
        rec = {}
        sha = set()
        for part in [0, 1]:
            obj = json.loads((EXP / f"predictions/{ep:02d}_{part}.json").read_text())
            assert (
                obj["prompt"] == PROMPT and obj["epoch"] == ep and obj["shard"] == part
            )
            sha.add(obj["sha256"])
            for raw in obj["predictions"]:
                k = raw["dish_id"]
                assert k not in rec
                ans, status = decode(raw)
                rec[k] = dict(**raw, status=status, items=ans)
        assert set(rec) == KEYS and len(sha) == 1
        predictions = {k: r["items"] for k, r in rec.items()}
        stats = [estimate(s, predictions, truth) for s in SETS]
        rows.extend([dict(epoch=ep, **r) for r in stats])
        by_epoch[ep] = rec
        rounds.append(
            dict(
                epoch=ep,
                score=float(np.mean([r["score"] for r in stats])),
                invalid=sum(r["invalid"] for r in stats),
                eligible=all(r["invalid"] <= 0.05 * r["n"] for r in stats),
                **{r["domain"]: r["score"] for r in stats},
                sha256=sha.pop(),
            )
        )
    save_csv(EXP / "eval/metrics.csv", rows)
    save_csv(EXP / "eval/epochs.csv", rounds)
    elig = [r for r in rounds if r["eligible"]]
    if not elig:
        print("No eligible rounds")
        return
    best = min(elig, key=lambda x: (x["score"], x["epoch"]))
    print("selected", best)
    if end == 15:
        dump(EXP / "selected.json", best)
    sel = best["epoch"]
    direct = direct_reference(reference_workbook)
    rec = by_epoch[sel]
    examples = []
    comp = []
    for s in SETS:
        stats = next(r for r in rows if r["epoch"] == sel and r["domain"] == s)
        print(
            s,
            "n",
            stats["n"],
            "invalid",
            stats["invalid"],
            "score/MAEs/P/R/F1/g/OOD",
            [
                round(stats[k], 4)
                for k in (
                    "score",
                    *FIELDS,
                    "precision",
                    "recall",
                    "f1",
                    "matched_g",
                    "ood_mass",
                )
            ],
        )
        ids = [k for k in Y[s] if rec[k]["items"]]
        implied = {k: total(rec[k]["items"]) for k in ids}
        comp.extend(intervals(s, ids, direct, implied))
        for k, y in Y[s].items():
            a = rec[k]
            row = dict(
                domain=s,
                dish_id=k,
                group=ASSIGN[k],
                status=a["status"],
                raw=a["raw"],
                truth_items=json.dumps(truth[k], ensure_ascii=False),
                pred_items=json.dumps(a["items"], ensure_ascii=False),
                unknown=json.dumps(
                    [n for n in (a["items"] or {}) if n not in TABLE],
                    ensure_ascii=False,
                ),
            )
            for name, z in [
                ("true", y),
                ("direct", direct[k]),
                ("lookup", implied.get(k, [None] * 5)),
                ("reference", total(truth[k])),
            ]:
                row.update({name + "_" + f: x for f, x in zip(FIELDS, z)})
            examples.append(row)
    save_csv(EXP / "eval/per_meal.csv", examples)
    save_csv(EXP / "eval/paired.csv", comp)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--through", type=int, default=15)
    p.add_argument("--reference-workbook", type=Path,
                   help="Use published direct predictions for paired comparisons.")
    args = p.parse_args()
    score(args.through, args.reference_workbook)

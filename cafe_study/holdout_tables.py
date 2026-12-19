"""Build tables directly from the locked predictions. Recompute every metric and selected epoch."""

import argparse
import json
from collections import defaultdict
import numpy as np
from holdout import (
    RUN,
    VLM,
    FIELDS,
    SPLIT,
    TESTS,
    SPECS,
    output,
    rows,
    scales,
    valid_splits,
)
from cohort import save_csv, digest, dump, read, manifest, day
from holdout_scores import val_path, test_path, test_splits
from criteria import matrix
from items_protocol import truths, EXP
from predict_items import decode

TITLES = {
    "r_mask": "ResNet-50 联合 · 遮挡",
    "q_mask": "Qwen D 联合 · 遮挡",
    "q_zero": "Qwen 9B 零样本",
    "r_raw": "ResNet-50 联合 · 原图",
    "q_raw": "Qwen D 联合 · 原图",
    "q_items": "Qwen D 查表 · 遮挡",
    "q_items_raw": "Qwen D 查表 · 原图",
    "r_rgb": "ResNet-50 单库",
    "q_a": "A 语言 LoRA",
    "q_b": "B 加连接层",
    "q_c": "C 再解冻末 4 层",
    "q_d": "D 完整视觉编码器",
    "q_depth": "D 双图 RGB-D",
    "q_d_paired": "D 单图 · 深度配对",
}
MAIN = ("r_mask", "q_zero", "q_mask")
JOINT = ("r_mask", "q_mask", "q_items", "r_raw", "q_raw", "q_items_raw")
SINGLE = ("r_rgb", "q_a", "q_b", "q_c", "q_d")
CROSS = ("df_test", "df_raw")
SITES = {
    "cafe1": "Café 1",
    "cafe2": "Café 2",
    "df_test": "DFood-TJ",
    "df_raw": "DFood-TJ",
    "blank1": "Café 1",
    "blank2": "Café 2",
    "val": "Café 1",
    "paired_val": "Café 1 配对",
    "df_val": "DFood-TJ",
}
SOURCE = {"df_raw": "df_test", "blank1": "cafe1", "blank2": "cafe2"}
PREVIOUS = {
    "released_resnet50": "ResNet-50 发布",
    "foodlmm_template": "FoodLMM-Chat 固定模板",
    "72b_two": "Qwen2.5-VL-72B 两步",
    "mistral_bf16_rag_meal": "Mistral 3.2 检索",
    "direct_3b_zero": "Qwen2.5-VL-3B 零样本",
    "direct_3b_lora": "Qwen2.5-VL-3B LoRA",
}


def get(path):
    return json.loads(path.read_text())


def close(a, b):
    np.testing.assert_allclose(a, b, rtol=1e-10, atol=1e-10)


def valid(pred):
    return np.isfinite(pred).all(axis=1)


def vector(y, p, keep=None):
    ok = valid(p)
    if keep is not None:
        ok &= keep
    err = np.abs(y[ok] - p[ok])
    assert len(err) > 0
    return err.mean(0), int(ok.sum())


def stats(y, p, sd, keep=None):
    err, n = vector(y, p, keep)
    return dict(
        valid=n, **dict(zip(FIELDS, err.tolist())), score=float(np.mean(err / sd))
    )


def cover(s):
    return (
        "遮挡"
        if s == "df_test"
        else (
            "原图"
            if s == "df_raw"
            else ("深度置黑" if s.startswith("blank") else "RGB")
        )
    )


def train_type(name):
    if name == "q_zero":
        return "零样本"
    if name in SINGLE or name in ("q_d_paired", "q_depth"):
        return "仅 Café 1"
    return "遮挡" if SPECS[name][2] else "原图"


def sd_for(name):
    return scales("rgb") if train_type(name) == "仅 Café 1" else scales()


def table_metrics(name, split, ep, y, p, common=None, note=""):
    report = stats(y, p, scales(), common)
    own = stats(y, p, sd_for(name), common)
    return dict(
        model=TITLES[name],
        train=train_type(name),
        site=SITES[split],
        view=cover(split),
        epoch=ep or "—",
        n=len(y),
        **report,
        own=own["score"],
        note=note,
    )


def eval_food(items, answers):
    counts = [set(a) & set(b) for a, b in zip(items, answers)]
    hit = sum(map(len, counts))
    n = sum(map(len, answers))
    m = sum(map(len, items))
    err = [
        abs(a[f] - b[f]) for a, b, z in zip(items, answers, counts) for f in sorted(z)
    ]
    exact = np.mean([set(a) == set(b) for a, b in zip(items, answers)])
    return dict(
        valid=len(items),
        hits=hit,
        estimated=n,
        truth=m,
        precision=hit / n,
        recall=hit / m,
        micro_f1=2 * hit / (n + m),
        exact=float(exact),
        matched_mae=float(np.mean(err)),
        matched_median=float(np.median(err)),
    )


def readouts():
    return {
        r["dish_id"]: r["participant_group"]
        for r in read(VLM / "chinese_external/groups_verified.csv")
    }


def get_key(name, s, ep, part):
    obj = get(val_path(name, s, ep) if part == "val" else test_path(name, s))
    src = SOURCE.get(s, s)
    assert obj["lock"] == digest(SPLIT / "lock.json") and obj[
        "sample_sha256"
    ] == digest(manifest(src))
    assert (obj["name"], obj["split"], obj["epoch"]) == (name, s, ep)
    assert obj["mask"] == (s == "df_test" or (s == "df_val" and SPECS[name][2]))
    pr = obj["predictions"]
    truth = rows(src)
    assert [q["dish_id"] for q in pr] == [q["dish_id"] for q in truth]
    if name.startswith("q_items"):
        den = get(EXP / "densities.json")
        for q in pr:
            items, status = decode(q)
            assert q["status"] == status and q["items"] == items
            if items:
                close(
                    [q[k] for k in FIELDS],
                    sum(
                        g * np.array(den["density"].get(f, den["unknown"]))
                        for f, g in items.items()
                    ),
                )
    rr = stats(matrix(truth), matrix(pr), sd_for(name))
    m = obj["metrics"]
    assert m["n"] == len(pr) and rr["valid"] == m["valid"]
    close([rr[k] for k in FIELDS], [m[k] for k in FIELDS])
    close(rr["score"], m["score"])
    close(stats(matrix(truth), matrix(pr), scales())["score"], m["joint_score"])
    return pr, rr, obj.get("weight_hash")


def verify(name, tables):
    out = output(name)
    task, mode, mask = SPECS[name]
    if name == "q_zero":
        return 0
    cfg = get(out / "config.json")
    assert cfg["protocol"] == "validation_only" and cfg["mask"] == mask
    assert cfg["training_sha256"] == digest(
        manifest("joint_train" if task == "joint" else "train")
    )
    assert cfg["split_lock"] == digest(SPLIT / "lock.json")
    assert cfg["batch"] == 32 and cfg["epochs"] == 15
    if mode == "full":
        norms = get(out / "vision_grad_norms.json")
        assert len(norms) == 30 and all(
            z > 0 and np.isfinite(z) for z in norms.values()
        )
    elif mode == "resnet":
        close([cfg["scale"][cfg["targets"].index(k)] for k in FIELDS], sd_for(name))
    tr = read(out / "training.csv")
    assert len(tr) == 15
    splits = valid_splits(task)
    scores = []
    for ep in range(1, 16):
        val = {s: get_key(name, s, ep, "val")[1] for s in splits}
        score = float(np.mean([v["score"] for v in val.values()]))
        scores.append(score)
        for s, v in val.items():
            tables["validation"].append(
                dict(
                    model=TITLES[name],
                    epoch=ep,
                    site=SITES[s],
                    loss=float(
                        tr[ep - 1].get("training_loss", tr[ep - 1].get("training_ce"))
                    ),
                    n=len(rows(s)),
                    **v,
                    aggregate=score,
                )
            )
    best = int(np.argmin(scores)) + 1
    sel = get(out / "selection.json")
    assert (
        sel["epoch"] == best
        and sel["criterion"] == "validation_only"
        and sel["splits"] == list(splits)
    )
    close(sel["score"], scores[best - 1])
    tables["selection"].append(
        dict(
            model=TITLES[name],
            train=train_type(name),
            size=len(rows("joint_train" if task == "joint" else "train")),
            val_count=sum(len(rows(s)) for s in splits),
            epoch=best,
            aggregate=scores[best - 1],
            criterion=" + ".join(SITES[s] for s in splits),
            loss=float(
                tr[best - 1].get("training_loss", tr[best - 1].get("training_ce"))
            ),
            scope="联合训练集" if task == "joint" else "Café 1 训练集",
        )
    )
    return best


def paired(y, p, q, groups, label, site, keep=None):
    good = valid(p) & valid(q)
    if keep is not None:
        good &= keep
    diff = (np.abs(p - y) - np.abs(q - y))[good]
    diff = np.c_[diff, (diff / scales()).mean(1)]
    _, ix = np.unique(np.array(groups)[good], return_inverse=True)
    n = int(ix.max()) + 1
    sums = np.zeros((n, 6))
    np.add.at(sums, ix, diff)
    counts = np.bincount(ix)
    rng = np.random.default_rng(20261218)
    bag = rng.multinomial(n, np.ones(n) / n, size=10000)
    boot = bag @ sums / (bag @ counts)[:, None]
    lo, hi = np.percentile(boot, [2.5, 97.5], axis=0)
    return [
        dict(
            contrast=label,
            site=site,
            valid=len(diff),
            groups=n,
            target=k,
            delta=float(a),
            low=float(lower),
            high=float(h),
        )
        for k, a, lower, h in zip(
            ("热量 kcal", "重量 g", "蛋白质 g", "碳水 g", "脂肪 g", "SD-NMAE"),
            diff.mean(0),
            lo,
            hi,
        )
    ]


def compile_tables(partial):
    tables = defaultdict(list)
    people = readouts()
    available = [
        m
        for m in list(MAIN)
        + ["r_raw", "q_raw", "q_items", "q_items_raw"]
        + list(SINGLE)
        + ["q_depth"]
        if (
            output(m) / ("completed.json" if m.startswith("r_") else "evaluated.json")
        ).exists()
    ]
    if not partial:
        assert set(available) == set(SPECS), set(SPECS) - set(available)
    epochs = {n: verify(n, tables) for n in available}
    pred = {}
    records = {}
    y = {s: matrix(rows(SOURCE.get(s, s))) for s in SITES}
    ids = {s: [r["dish_id"] for r in rows(SOURCE.get(s, s))] for s in SITES}
    group = {
        s: [people[k] if k.startswith("dfood_") else day(k) for k in keys]
        for s, keys in ids.items()
    }
    for n in available:
        ep = epochs[n]
        for s in test_splits(SPECS[n][0]):
            raw, _, h = get_key(n, s, ep, "test")
            if n.startswith("q_") and ep:
                assert h == get(output(n) / "evaluated.json")["sha256"]
                for v in valid_splits(SPECS[n][0]):
                    assert get(val_path(n, v, ep))["weight_hash"] == h
            pred[n, s] = matrix(raw)
            records[n, s] = raw
            data = pred[n, s]
            t = table_metrics(n, s, ep, y[s], data)
            if n == "q_depth":
                if s in CROSS:
                    t["note"] = "无实测深度，第二张全黑"
                elif s.startswith("blank"):
                    t["note"] = "同一权重，实测深度置黑"
                else:
                    t["view"] = "RGB-D"
            tables["all"].append(t)
            if s in TESTS and n in MAIN:
                tables["main"].append(t)
            if s in TESTS and n in SINGLE:
                tables["single"].append(t)
            if s in CROSS and (n in JOINT or n == "q_zero"):
                tables["cross"].append(t)
            if s in TESTS and n == "q_items":
                tables["extension"].append(t)
            if n == "q_depth":
                tables["depth"].append(t)
            for j, z in enumerate(raw):
                ok = bool(np.isfinite(data[j]).all())
                record = dict(
                    model=TITLES[n],
                    site=SITES[s],
                    view=t["view"],
                    epoch=ep or "—",
                    id=z["dish_id"],
                    status=z.get("status", "数值回归"),
                    **{"true_" + k: float(y[s][j, i]) for i, k in enumerate(FIELDS)},
                    **{"pred_" + k: z[k] for k in FIELDS},
                    row_score=float((abs(data[j] - y[s][j]) / scales()).mean())
                    if ok
                    else None,
                )
                tables["per_image"].append(record)
                if not ok:
                    tables["invalid"].append(
                        dict(
                            model=TITLES[n],
                            site=SITES[s],
                            view=t["view"],
                            id=z["dish_id"],
                            status=z["status"],
                            text=z.get("raw", "")[:850],
                        )
                    )
                if n.startswith("q_items"):
                    tables["item_raw"].append(
                        dict(
                            model=TITLES[n],
                            site=SITES[s],
                            view=t["view"],
                            id=z["dish_id"],
                            status=z["status"],
                            text=z["raw"],
                        )
                    )
        if n != "q_depth":
            for cn in CROSS:
                subset = ["cafe1", "cafe2", cn]
                m = [stats(y[s], pred[n, s], scales()) for s in subset]
                tables["macro"].append(
                    dict(
                        model=TITLES[n],
                        train=train_type(n),
                        view=cover(cn),
                        epoch=ep or "—",
                        valid=sum(t["valid"] for t in m),
                        cafe1=m[0]["score"],
                        cafe2=m[1]["score"],
                        cn=m[2]["score"],
                        score=float(np.mean([t["score"] for t in m])),
                    )
                )
    main = [n for n in MAIN if n in available]
    for s in TESTS:
        shared = np.logical_and.reduce([valid(pred[n, s]) for n in main])
        for n in main:
            tables["matched"].append(
                table_metrics(n, s, epochs[n], y[s], pred[n, s], shared)
            )
    for name in main:
        same = [r for r in tables["matched"] if r["model"] == TITLES[name]]
        assert [r["site"] for r in same] == [SITES[s] for s in TESTS]
        tables["fair_macro"].append(
            dict(
                model=TITLES[name],
                epoch=epochs[name] or "—",
                valid=sum(r["valid"] for r in same),
                cafe1=same[0]["score"],
                cafe2=same[1]["score"],
                cn=same[2]["score"],
                score=float(np.mean([r["score"] for r in same])),
            )
        )
    # Hold the test IDs fixed when changing the training data or the Qwen tuning scope.
    for key, family in [
        ("transfer", ("r_rgb", "r_mask", "q_d", "q_mask")),
        ("tuning", ("q_a", "q_b", "q_c", "q_d")),
    ]:
        if not all(n in available for n in family):
            continue
        for s in TESTS:
            same = np.logical_and.reduce([valid(pred[n, s]) for n in family])
            for n in family:
                tables[key].append(
                    table_metrics(n, s, epochs[n], y[s], pred[n, s], same, "同图比较")
                )
    for family in [
        ("r_mask", "r_raw", "q_mask", "q_raw"),
        ("q_items", "q_items_raw"),
        ("q_zero",),
    ]:
        if not all(n in available for n in family):
            continue
        support = np.logical_and.reduce(
            [valid(pred[n, s]) for n in family for s in CROSS]
        )
        for n in family:
            for s in CROSS:
                tables["cross_matched"].append(
                    table_metrics(
                        n,
                        s,
                        epochs[n],
                        y[s],
                        pred[n, s],
                        support,
                        "双模型八组同图"
                        if len(family) == 4
                        else ("查表四组同图" if len(family) == 2 else "零样本两组同图"),
                    )
                )
    for a, b in [
        ("q_mask", "r_mask"),
        ("q_mask", "q_zero"),
        ("q_items", "q_mask"),
        ("q_mask", "q_d"),
        ("r_mask", "r_rgb"),
        ("q_d", "q_a"),
        ("q_mask", "q_raw"),
        ("r_mask", "r_raw"),
    ]:
        if a in available and b in available:
            for s in TESTS:
                tables["paired"].extend(
                    paired(
                        y[s],
                        pred[a, s],
                        pred[b, s],
                        group[s],
                        TITLES[a] + " − " + TITLES[b],
                        SITES[s],
                    )
                )
    for n in JOINT + ("q_zero",):
        if n in available:
            tables["paired"].extend(
                paired(
                    y["df_test"],
                    pred[n, "df_test"],
                    pred[n, "df_raw"],
                    group["df_test"],
                    TITLES[n] + " · 测试遮挡减原图",
                    "DFood-TJ",
                )
            )
    if "q_items" in available or "q_items_raw" in available:
        truth = truths(set(k for s in TESTS for k in ids[s]), testing=True)
        table = get(EXP / "densities.json")["density"]
        # Diagnostics only. These rows use ground truth after locked-model testing.
        for s in TESTS:
            reconstructed = np.asarray(
                [
                    sum(w * np.asarray(table[f]) for f, w in truth[k].items())
                    for k in ids[s]
                ]
            )
            tables["diagnostics"].append(
                dict(
                    model="真实名称与克数查表",
                    site=SITES[s],
                    view="仅标注",
                    n=len(y[s]),
                    **stats(y[s], reconstructed, scales()),
                    note="核对标注与营养密度表",
                )
            )
        for n, base in [("q_items", "q_mask"), ("q_items_raw", "q_raw")]:
            if n not in available:
                continue
            for s in (*TESTS, "df_raw"):
                ok = valid(pred[n, s])
                p = pred[n, s]
                assert (p[ok, 1] > 0).all()
                corrected = p.copy()
                corrected[ok] *= y[s][ok, 1:2] / p[ok, 1:2]
                corrected[ok, 1] = y[s][ok, 1]
                for val, note in [
                    (p, "原始预测"),
                    (corrected, "用真实总重等比例校正各项克数"),
                ]:
                    tables["diagnostics"].append(
                        dict(
                            model=TITLES[n],
                            site=SITES[s],
                            view=cover(s),
                            n=len(y[s]),
                            **stats(y[s], val, scales()),
                            note=note,
                        )
                    )
                targets = [truth[k] for k, good in zip(ids[s], ok) if good]
                items = [r["items"] for r, good in zip(records[n, s], ok) if good]
                extra = [v for p in items for k, v in p.items() if k not in table]
                tables["food"].append(
                    dict(
                        model=TITLES[n],
                        site=SITES[s],
                        view=cover(s),
                        **eval_food(targets, items),
                        missing=len(extra),
                        unknown=float(sum(extra) / sum(sum(p.values()) for p in items)),
                    )
                )
                if base not in available:
                    continue
                shared = ok & valid(pred[base, s])
                single = np.array([len(truth[k]) == 1 for k in ids[s]])
                for note, sel in [
                    ("全体有效", shared),
                    ("单项标注", single & shared),
                    ("多项标注", (~single) & shared),
                ]:
                    for method in (base, n):
                        r = table_metrics(
                            method, s, epochs[method], y[s], pred[method, s], sel, note
                        )
                        if note != "全体有效":
                            r["n"] = int(
                                (single if note == "单项标注" else ~single).sum()
                            )
                        tables["lookup"].append(r)
    if "q_d" in available and "q_depth" in available:
        sel = get(output("q_d") / "paired_selection.json")
        e = sel["epoch"]
        paired_scores = []
        for ep in range(1, 16):
            _, metrics, _ = get_key("q_d", "paired_val", ep, "val")
            paired_scores.append(metrics["score"])
            loss = next(
                r["loss"]
                for r in tables["validation"]
                if r["model"] == TITLES["q_d"] and r["epoch"] == ep
            )
            tables["validation"].append(
                dict(
                    model=TITLES["q_d_paired"],
                    epoch=ep,
                    site=SITES["paired_val"],
                    loss=loss,
                    n=323,
                    **metrics,
                    aggregate=metrics["score"],
                )
            )
        assert int(np.argmin(paired_scores)) + 1 == e
        close(sel["score"], paired_scores[e - 1])
        for s in ("cafe1", "cafe2"):
            if e == epochs["q_d"]:
                pr = pred["q_d", s]
            else:
                chk = get(output("q_d") / "paired_test" / (s + ".json"))
                assert (
                    chk["epoch"] == e
                    and [x["dish_id"] for x in chk["predictions"]] == ids[s]
                )
                pr = matrix(chk["predictions"])
            ok = valid(pr) & valid(pred["q_depth", s])
            tables["depth"].append(
                table_metrics(
                    "q_d_paired", s, e, y[s], pr, ok, "同图比较，按配对验证集选轮"
                )
            )
            more = table_metrics(
                "q_depth",
                s,
                epochs["q_depth"],
                y[s],
                pred["q_depth", s],
                ok,
                "同图比较，按配对验证集选轮",
            )
            more["view"] = "RGB-D"
            tables["depth"].append(more)
            tables["paired"].extend(
                paired(
                    y[s],
                    pred["q_depth", s],
                    pr,
                    group[s],
                    "RGB-D 减 RGB · 配对",
                    SITES[s],
                )
            )
    # The released ResNet and previous published methods only have a clean
    # intersection of 90 IDs with both the reconstructed and the official test split.
    hist = VLM / "published_inference/comparison/per_meal.csv"
    if hist.exists():
        history = defaultdict(dict)
        keys = ["calories_kcal", "mass_g", "protein_g", "carb_g", "fat_g"]
        for r in read(hist):
            if r["model"] in PREVIOUS and r["dish_id"] in set(ids["cafe1"]):
                history[r["model"]][r["dish_id"]] = [
                    float(r["pred_" + f]) for f in keys
                ]
        common = set.intersection(*(set(history[m]) for m in PREVIOUS))
        assert len(common) == 90
        sub = [j for j, k in enumerate(ids["cafe1"]) if k in common]
        preds = {
            PREVIOUS[n]: np.array([history[n][ids["cafe1"][j]] for j in sub])
            for n in PREVIOUS
        }
        preds.update(
            {
                TITLES[n]: pred[n, "cafe1"][sub]
                for n in available
                if n in MAIN or n in ("q_items", "r_rgb", "q_d")
            }
        )
        same = np.logical_and.reduce([valid(a) for a in preds.values()])
        for label, pr in preds.items():
            tables["archive"].append(
                dict(
                    model=label,
                    n=len(sub),
                    **stats(y["cafe1"][sub], pr, scales(), same),
                    note="既有推理，限共同留出子集"
                    if label in PREVIOUS.values()
                    else "本轮推理",
                )
            )
    for name, src in [("联合训练集", "joint_train"), ("Café 1 训练集", "train")]:
        values = matrix(rows(src))
        for kind, row in [("均值", values.mean(0)), ("总体标准差", values.std(0))]:
            tables["scale"].append(
                dict(
                    scope=name,
                    n=len(values),
                    note=kind,
                    **dict(zip(FIELDS, row.tolist())),
                )
            )
    tables["roster"] = read(SPLIT / "roster.csv")
    dest = RUN / ("interim" if partial else "summary")
    dest.mkdir(exist_ok=True)
    for k, v in tables.items():
        if v:
            save_csv(dest / (k + ".csv"), v)
    dump(dest / "tables.json", dict(tables))
    print(
        "Verified",
        len(available),
        available,
        "tables",
        len(tables),
        "predictions",
        len(tables["per_image"]),
    )
    for r in tables["macro"]:
        if r["view"] == "遮挡":
            print(r["model"], r["valid"], round(r["score"], 5))
    return tables


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--partial", action="store_true")
    compile_tables(ap.parse_args().partial)

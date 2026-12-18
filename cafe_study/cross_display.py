"""Joint RGB models with the scale display visible or hidden at train and test time."""

from itertools import product
import statistics
import numpy as np

from cohort import FIELDS, RUN, read, digest, save_csv, dump
from criteria import read_json, matrix
from masked_inputs import PAIRS, N
from summarize import parse, paired

BASE = RUN / "masked_joint"
OUT = RUN / "masked_to_visible"
VIS, HID = "visible", "masked"
FLAGS = (VIS, HID)
MODELS = ("resnet", "qwen")
DOMAINS = ("dfood", "cafe1", "cafe2")
TEST = {d: read(BASE / "split" / (d + ".csv")) for d in DOMAINS}
PRIOR = BASE / "analysis"
TRAIN = read(BASE / "split/joint_train.csv")
SD = np.array([statistics.pstdev(float(r[k]) for r in TRAIN) for k in FIELDS])
SELECTED = {(r["model"], r["train"]): r for r in read(PRIOR / "selected.csv")}
KEYS = (*FIELDS, "score")


def unpack(records, truth):
    assert [r["dish_id"] for r in records] == [r["dish_id"] for r in truth]
    z = matrix(records)
    assert np.isfinite(z).all()
    if "raw" in records[0]:
        np.testing.assert_array_equal(z, [parse(r["raw"]) for r in records])
    return z


def cross(m, train, test, ep, sha):
    records = []
    for s in PAIRS["dfood"]:
        packet = read_json(BASE / "controls" / f"{m}_{train}_{test}_{s}.json")
        assert (packet["model"], packet["train"], packet["test"], packet["epoch"]) == (
            m,
            train,
            test,
            ep,
        )
        assert packet["sha256"] == sha and packet["lock"] == digest(
            BASE / "split/lock.json"
        )
        assert packet["manifest"] == digest(RUN / "balanced/split" / (s + ".csv"))
        records.extend(packet["predictions"])
    return unpack(records, TEST["dfood"])


def check_inputs():
    seen = {r["dish_id"] for r in TRAIN}
    assert len(seen) == len(TRAIN) == 4258
    for d, truth in TEST.items():
        original = [
            r for s in PAIRS[d] for r in read(RUN / "balanced/split" / (s + ".csv"))
        ]
        ids = {r["dish_id"] for r in truth}
        assert (
            len(ids) == len(truth) == N[d]
            and ids.isdisjoint(seen)
            and truth == original
        )
        seen.update(ids)
    assert len(seen) == 5612
    for k, v in zip(FIELDS, SD):
        assert abs(read_json(PRIOR / "selection.json")["sd"][k] - v) < 1e-9
    info = read(BASE / "split/pixels.csv")
    assert sum(int(r["masked"]) for r in info if r["fold"] != "df_train") == 476
    assert sum(int(r["masked"]) for r in info if r["fold"] == "df_train") == 1141
    return {r["dish_id"]: r for r in info}


def summarize():
    info = check_inputs()
    refs = {
        (r["model"], r["domain"], r["dish_id"]): r
        for r in read(PRIOR / "predictions.csv")
    }
    old = {(r["model"], r["train"], r["test"]): r for r in read(PRIOR / "controls.csv")}
    tables = {}
    diagnostics = []
    pred = {}
    errors = {}
    verified = []
    for m, tr in product(MODELS, FLAGS):
        src = RUN / "visible_retest" if tr == VIS else OUT
        ep = int(SELECTED[m, tr]["epoch"])
        shas = set()
        for d in DOMAINS:
            obj = read_json(src / f"{m}_{d}.json")
            assert (
                not obj["masked"]
                and obj["model"] == m
                and obj["epoch"] == ep
                and obj["domain"] == d
            )
            assert obj.get("train", VIS) == tr
            sha = obj["checkpoint_sha256"]
            shas.add(sha)
            truth = TEST[d]
            raw = unpack(obj["predictions"], truth)
            if d == "dfood":
                from_original = cross(m, tr, VIS, ep, sha)
                np.testing.assert_array_equal(from_original, raw)
                hidden = cross(m, tr, HID, ep, sha)
            else:
                # Both Café domains use the exact same RGB inputs for either test setting.
                hidden = raw
            for te, z in [(VIS, raw), (HID, hidden)]:
                tag = (
                    tr
                    if d != "dfood" or te == tr
                    else "test_only"
                    if tr == VIS
                    else "restore"
                )
                before = np.array(
                    [
                        [float(refs[m, d, r["dish_id"]][tag + "_" + k]) for k in FIELDS]
                        for r in truth
                    ]
                )
                np.testing.assert_array_equal(z, before)
                y = matrix(truth)
                ae = np.abs(z - y)
                full = np.column_stack([ae, (ae / SD).mean(1)])
                avg = full.mean(0)
                key = m, tr, te, d
                pred[key] = z
                errors[key] = full
                row = dict(
                    model=m,
                    train=tr,
                    test=te,
                    epoch=ep,
                    domain=d,
                    n=len(y),
                    **dict(zip(KEYS, avg)),
                )
                tables[key] = row
                if d == "dfood":
                    previous = old[m, tr, te]
                    np.testing.assert_allclose(
                        avg, [float(previous[k]) for k in KEYS], rtol=0, atol=1e-10
                    )
                    diagnostics.append(
                        dict(
                            **row,
                            exact_g=int((ae[:, 1] < 1e-6).sum()),
                            median_g=float(np.median(ae[:, 1])),
                            p90_g=float(np.quantile(ae[:, 1], 0.9)),
                            median_kcal=float(np.median(ae[:, 0])),
                            p90_kcal=float(np.quantile(ae[:, 0], 0.9)),
                            bias_kcal=float((z[:, 0] - y[:, 0]).mean()),
                            large_kcal=int((ae[:, 0] > 300).sum()),
                            high_carb=int(
                                ((z[:, 3] >= z[:, 1] * 0.9) & (z[:, 1] > 0)).sum()
                            ),
                        )
                    )
            verified.append(
                dict(
                    model=m,
                    train=tr,
                    epoch=ep,
                    domain=d,
                    n=len(truth),
                    sha256=sha,
                    identical=len(truth),
                )
            )
        assert len(shas) == 1
    for m, tr, te in product(MODELS, FLAGS, FLAGS):
        macro = statistics.fmean(tables[m, tr, te, d]["score"] for d in DOMAINS)
        if tr == te:
            assert abs(macro - float(SELECTED[m, tr]["score"])) < 1e-10
        for d in DOMAINS:
            tables[m, tr, te, d]["macro"] = macro
    for row in diagnostics:
        row["macro"] = tables[row["model"], row["train"], row["test"], "dfood"]["macro"]
    people = [info[r["dish_id"]]["participant_group"] for r in TEST["dfood"]]
    contrasts = []
    for m in MODELS:
        for name, left, right in [
            ("restore_after_masked_training", (HID, HID), (HID, VIS)),
            ("hide_after_visible_training", (VIS, VIS), (VIS, HID)),
            ("compare_train_on_visible", (VIS, VIS), (HID, VIS)),
            ("compare_train_on_masked", (VIS, HID), (HID, HID)),
        ]:
            a = errors[(m, *left, "dfood")]
            b = errors[(m, *right, "dfood")]
            groups, (lo, hi) = paired(b - a, people)
            assert groups == 10
            for j, k in enumerate(KEYS):
                contrasts.append(
                    dict(
                        model=m,
                        contrast=name,
                        metric=k,
                        before=a[:, j].mean(),
                        after=b[:, j].mean(),
                        change=(b - a)[:, j].mean(),
                        lo=lo[j],
                        hi=hi[j],
                        lower=int((b[:, j] < a[:, j]).sum()),
                        tie=int((b[:, j] == a[:, j]).sum()),
                    )
                )
    samples = []
    for m, d in product(MODELS, DOMAINS):
        for i, r in enumerate(TEST[d]):
            item = dict(
                model=m,
                domain=d,
                dish_id=r["dish_id"],
                **{k: float(r[k]) for k in FIELDS},
            )
            for tr, te in product(FLAGS, FLAGS):
                item.update(
                    {
                        tr + "_" + te + "_" + k: float(v)
                        for k, v in zip(FIELDS, pred[m, tr, te, d][i])
                    }
                )
            samples.append(item)
    assert len(samples) == 2708 and len(verified) == 12
    save_csv(
        OUT / "cross_metrics.csv",
        [tables[m, a, b, d] for d, m, a, b in product(DOMAINS, MODELS, FLAGS, FLAGS)],
    )
    save_csv(OUT / "diagnostics.csv", diagnostics)
    save_csv(OUT / "paired.csv", contrasts)
    save_csv(OUT / "cross_predictions.csv", samples)
    dump(
        OUT / "cross_audit.json",
        dict(
            sd=SD.tolist(),
            predictions=verified,
            DFood_control_rows=8 * 477,
            model_dish_view_pairs=4 * (649 + 228 + 477 + 476),
        ),
    )
    print("All per-dish predictions match the earlier experiment.")
    for r in diagnostics:
        print(
            r["model"],
            r["train"],
            r["test"],
            [round(float(r[k]), 5) for k in (*KEYS, "macro")],
        )
    return tables, diagnostics, contrasts, samples


if __name__ == "__main__":
    summarize()

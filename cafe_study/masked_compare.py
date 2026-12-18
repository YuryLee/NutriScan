"""Re-pool all six prediction shards, verify per-meal pairs, and rank by 15 equal terms."""

import argparse
import numpy as np
from cohort import RUN, FIELDS, read, save_csv, digest, dump, day
from criteria import EPOCHS, scale_for, metrics, matrix, combine, read_json
from extensions import rows, path_of, MASKED, EXT
from masked_inputs import PAIRS, N, check_lock
from summarize import paired, parse

VIS = "visible"
MASK = "masked"
MODEL = {"resnet": "joint_resnet_rank", "qwen": "joint"}
HOMES = {VIS: RUN / "balanced", MASK: RUN / "masked_joint"}
OUT = HOMES[MASK] / "analysis"
TERMS = (*FIELDS, "score")
SOURCES = {s: rows(s) for pair in PAIRS.values() for s in pair}
TRUE = {name: sum((SOURCES[s] for s in pair), []) for name, pair in PAIRS.items()}
SCALES = scale_for("joint")
PEOPLE = {r["dish_id"]: r["participant_group"] for r in read(path_of("groups"))}
GROUPS = {
    name: np.array([PEOPLE.get(r["dish_id"]) or day(r["dish_id"]) for r in records])
    for name, records in TRUE.items()
}


def raw_check(truth, pred):
    assert [r["dish_id"] for r in truth] == [r["dish_id"] for r in pred]
    z = matrix(pred)
    if "raw" in pred[0]:
        repro = np.array([parse(r["raw"]) for r in pred])
        np.testing.assert_allclose(repro, z, rtol=0, atol=0, equal_nan=True)
    return z


def get_epoch(model, folder, ep):
    arrays = {}
    sha = set()
    if model == "resnet":
        p = [
            r for part in ("val", "test") for r in read(folder / f"{part}_{ep:02d}.csv")
        ]
        assert len(p) == sum(N.values()) and all(int(r["epoch"]) == ep for r in p)
    for s, y in SOURCES.items():
        if model == "resnet":
            arr = [r for r in p if r["split"] == s]
        else:
            obj = read_json(folder / f"{s}_{ep:02d}.json")
            assert (
                obj["task"] == "joint"
                and obj["mode"] == "full"
                and obj["epoch"] == ep
                and not obj["blank"]
            )
            assert obj["manifest"] == digest(path_of(s)) and obj["batch"] == 42
            sha.add(obj["sha256"])
            arr = obj["predictions"]
        arrays[s] = raw_check(y, arr)
        if model == "qwen":
            sc = metrics(y, arrays[s], SCALES)
            for k, v in sc.items():
                assert abs(v - obj["metrics"][k]) < 1e-10
    assert len(sha) == int(model == "qwen")
    return {d: np.vstack([arrays[k] for k in pair]) for d, pair in PAIRS.items()}


def train_info(model, cond):
    folder = HOMES[cond] / MODEL[model]
    cfg = read_json(folder / "config.json")
    assert cfg["training_sha256"] == digest(path_of("joint_train"))
    assert cfg["seed"] == 42 and cfg["epochs"] == 15 and cfg["batch"] == 32
    same = read_json(HOMES[VIS] / MODEL[model] / "config.json")
    for k in same.keys() - {
        "split_lock",
        "validation",
        "selection_test",
        "cache_relative_error",
    }:
        assert cfg[k] == same[k], k
    if cond == MASK:
        assert cfg["split_lock"] == check_lock()
    done = read_json(folder / "completed.json")
    assert done["exposures"] == 63870 and done["steps"] == 2010
    hist = read(folder / "training.csv")
    assert len(hist) == 15
    assert [int(r["epoch"]) for r in hist] == list(range(1, 16))
    assert {int(r["steps"]) for r in hist} == {134}
    if model == "qwen":
        assert {int(r["tokens"]) for r in hist} == {226503}
    return folder, hist


def select(model, cond):
    folder, hist = train_info(model, cond)
    data = {}
    scores = []
    detail = []
    for ep in range(1, EPOCHS + 1):
        z = get_epoch(model, folder, ep)
        data[ep] = z
        per = {d: metrics(TRUE[d], a, SCALES) for d, a in z.items()}
        total = combine(per)
        risk = float(
            np.mean(
                [row[k] / sd for row in per.values() for k, sd in zip(FIELDS, SCALES)]
            )
        )
        assert abs(total - risk) < 1e-12
        if model == "resnet" and cond == MASK:
            assert abs(total - float(hist[ep - 1]["score"])) < 1e-12
        training = float(
            hist[ep - 1]["training_loss" if model == "resnet" else "training_ce"]
        )
        scores.append(
            dict(
                model=model,
                train=cond,
                epoch=ep,
                loss=training,
                score=total,
                **{d: per[d]["score"] for d in PAIRS},
                invalid=sum(x["invalid"] for x in per.values()),
            )
        )
        for d in PAIRS:
            detail.append(dict(model=model, train=cond, epoch=ep, domain=d, **per[d]))
    best = min(scores, key=lambda r: (r["score"], r["epoch"]))
    if model == "resnet" and cond == MASK:
        choice = read_json(folder / "test_selection.json")
        assert choice["epoch"] == best["epoch"]
        assert digest(folder / "best.pt") == choice["sha256"]
        selected = read(folder / "test.csv")
        for d, pair in PAIRS.items():
            a = raw_check(TRUE[d], [r for r in selected if r["split"] in pair])
            np.testing.assert_allclose(a, data[best["epoch"]][d], rtol=1e-6, atol=1e-5)
    print(
        model,
        cond,
        best["epoch"],
        "score",
        round(best["score"], 6),
        "invalid-selected",
        best["invalid"],
        flush=True,
    )
    return data, scores, detail, best


def fixed(model, cond, ep):
    results = {}
    for test in HOMES:
        arr = []
        for s in PAIRS["dfood"]:
            obj = read_json(EXT / "controls" / f"{model}_{cond}_{test}_{s}.json")
            assert obj["epoch"] == ep and obj["train"] == cond and obj["test"] == test
            assert obj["lock"] == check_lock() and obj["manifest"] == digest(path_of(s))
            folder = HOMES[cond] / MODEL[model]
            sha = read_json(
                folder
                / ("test_selection.json" if model == "resnet" else f"{s}_{ep:02d}.json")
            )["sha256"]
            assert sha == obj["sha256"]
            arr.append(raw_check(SOURCES[s], obj["predictions"]))
        results[test] = np.vstack(arr)
    return results


def errors(d, a):
    raw = np.abs(a - matrix(TRUE[d]))
    return np.column_stack([raw, (raw / SCALES).mean(1)])


def delta(tag, model, d, x, y):
    a = errors(d, x)
    b = errors(d, y)
    ok = np.isfinite(a).all(1) & np.isfinite(b).all(1)
    diff = (b - a)[ok]
    n, (lo, hi) = paired(diff, GROUPS[d][ok])
    return [
        dict(
            type=tag,
            model=model,
            domain=d,
            metric=k,
            paired=int(ok.sum()),
            groups=n,
            before=a[ok, j].mean(),
            after=b[ok, j].mean(),
            change=diff[:, j].mean(),
            lo=lo[j],
            hi=hi[j],
            wins=int((diff[:, j] < 0).sum()),
            ties=int((diff[:, j] == 0).sum()),
        )
        for j, k in enumerate(TERMS)
    ]


def save_control_rows(model, train, ep, z, pred):
    ctr = fixed(model, train, ep)
    same = ctr[train]
    matched = np.all(np.isclose(same, z, atol=1e-5, rtol=1e-6, equal_nan=True), axis=1)
    print(
        model,
        train,
        "fixed repeatability",
        int(matched.sum()),
        "/",
        len(same),
        flush=True,
    )
    for test, arr in ctr.items():
        ae = errors("dfood", arr)
        ok = np.isfinite(ae).all(1)
        grams = ae[ok, FIELDS.index("mass")]
        pred.append(
            dict(
                model=model,
                train=train,
                test=test,
                epoch=ep,
                repeat=int(matched.sum()),
                exact=int((grams < 1e-6).sum()),
                median=float(np.median(grams)),
                p90=float(np.quantile(grams, 0.9)),
                **metrics(TRUE["dfood"], arr, SCALES),
            )
        )
    return ctr


def compare(models, skip_controls=False):
    assert MASKED
    lock = check_lock()
    for d in PAIRS:
        assert read(EXT / "split" / (d + ".csv")) == TRUE[d]
        assert len({r["dish_id"] for r in TRUE[d]}) == N[d]
    allids = [r["dish_id"] for d in PAIRS for r in TRUE[d]]
    assert len(set(allids)) == len(allids) == 1354
    assert not set(allids) & {r["dish_id"] for r in rows("joint_train")}
    out = OUT if len(models) == 2 and not skip_controls else EXT / "prelim"
    (
        scores,
        detail,
        picked,
        highlights,
        intervals,
        checks,
        meals,
        sens,
        paired_epochs,
    ) = [], [], [], [], [], [], [], [], []
    bymodel = {}
    for model in models:
        arrays = {}
        best = {}
        controls = {}
        for cond in HOMES:
            data, s, dt, choice = select(model, cond)
            scores.extend(s)
            detail.extend(dt)
            picked.append(choice)
            best[cond] = ep = choice["epoch"]
            arrays[cond] = data
            highlights.extend(r for r in dt if r["epoch"] == ep)
            if not skip_controls:
                controls[cond] = save_control_rows(
                    model, cond, ep, data[ep]["dfood"], checks
                )
        v = arrays[VIS][best[VIS]]
        m = arrays[MASK][best[MASK]]
        bymodel[model] = {VIS: v, MASK: m}
        if controls:
            for name, a, b in [
                ("remove_at_test", controls[VIS][VIS], controls[VIS][MASK]),
                ("train_after_removal", controls[VIS][MASK], controls[MASK][MASK]),
                ("restore_at_test", controls[MASK][MASK], controls[MASK][VIS]),
            ]:
                intervals += delta(name, model, "dfood", a, b)
        for d in PAIRS:
            intervals += delta("retrain", model, d, v[d], m[d])
            for ep in range(1, 16):
                a = arrays[VIS][ep][d]
                b = arrays[MASK][ep][d]
                ok = np.isfinite(a).all(1) & np.isfinite(b).all(1)
                e0, e1 = errors(d, a)[ok].mean(0), errors(d, b)[ok].mean(0)
                paired_epochs.append(
                    dict(
                        model=model,
                        domain=d,
                        epoch=ep,
                        n=int(ok.sum()),
                        **dict(zip(TERMS, e1 - e0)),
                    )
                )
                if ep in {best[VIS], best[MASK], 15}:
                    for j, k in enumerate(TERMS):
                        sens.append(
                            dict(
                                model=model,
                                domain=d,
                                epoch=ep,
                                metric=k,
                                n=int(ok.sum()),
                                before=e0[j],
                                after=e1[j],
                                change=e1[j] - e0[j],
                            )
                        )
            for i, r in enumerate(TRUE[d]):
                row = dict(
                    model=model, domain=d, dish_id=r["dish_id"], group=GROUPS[d][i]
                )
                for name, a in [
                    ("true", matrix([r])[0]),
                    (VIS, v[d][i]),
                    (MASK, m[d][i]),
                    (
                        "test_only",
                        controls[VIS][MASK][i]
                        if d == "dfood" and controls
                        else [None] * 5,
                    ),
                    (
                        "restore",
                        controls[MASK][VIS][i]
                        if d == "dfood" and controls
                        else [None] * 5,
                    ),
                ]:
                    row.update(
                        {
                            name + "_" + k: (
                                float(val)
                                if val is not None and np.isfinite(val)
                                else ""
                            )
                            for k, val in zip(FIELDS, a)
                        }
                    )
                meals.append(row)
    if len(models) == 2:
        for cond in HOMES:
            for d in PAIRS:
                intervals += delta(
                    "qwen_minus_resnet",
                    cond,
                    d,
                    bymodel["resnet"][cond][d],
                    bymodel["qwen"][cond][d],
                )
    tables = dict(
        epochs=scores,
        all_metrics=detail,
        selected=picked,
        metrics=highlights,
        paired_intervals=intervals,
        controls=checks,
        predictions=meals,
        sensitivity=sens,
        paired_epochs=paired_epochs,
    )
    for name, tbl in tables.items():
        if tbl:
            save_csv(out / (name + ".csv"), tbl)
    dump(
        out / "selection.json",
        dict(
            rule="min mean over three pooled test domains and five training-SD scaled MAEs, then earlier epoch",
            lock=lock,
            sd=dict(zip(FIELDS, SCALES)),
            selection=picked,
            merged=N,
            hashes={k: digest(out / (k + ".csv")) for k, v in tables.items() if v},
        ),
    )


def visible_only(models):
    """Pool the original images without requiring a second training run."""
    if MASKED:
        raise ValueError("Unset NUTRI_MASK_STUDY to score the unmasked runs.")
    keys = [r["dish_id"] for d in PAIRS for r in TRUE[d]]
    assert len(keys) == len(set(keys)) == 1354
    assert all(len(TRUE[d]) == N[d] for d in PAIRS)
    assert set(keys).isdisjoint(r["dish_id"] for r in rows("joint_train"))
    chosen, epochs, metrics = [], [], []
    for model in models:
        _, history, detail, best = select(model, VIS)
        chosen.append(best)
        epochs.extend(history)
        metrics.extend(r for r in detail if r["epoch"] == best["epoch"])
    dest = RUN / "visible_joint"
    save_csv(dest / "selected.csv", chosen)
    save_csv(dest / "epochs.csv", epochs)
    save_csv(dest / "metrics.csv", metrics)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", choices=list(MODEL), default=list(MODEL))
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--skip-controls", action="store_true")
    mode.add_argument("--visible-only", action="store_true")
    a = ap.parse_args()
    if a.visible_only:
        visible_only(a.models)
    else:
        compare(a.models, a.skip_controls)

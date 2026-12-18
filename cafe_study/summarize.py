"""Rebuild exploratory test selection and a separate validation selection sensitivity analysis."""

import argparse
import json
import math
import itertools
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from cohort import FIELDS, SEED, day, dump, save_csv, read, digest
from criteria import locations, read_json, matrix, scale_for, combine, metrics, MODES
from extensions import EXT, rows, VAL, TEST, RANK, path_of, train_path

OUT = EXT / "summary"
KEYS = ("calories_kcal", "mass_g", "protein_g", "carb_g", "fat_g")
DOMAINS = TEST["joint"]
SINGLE = ("train_only",) + MODES
NAMES = {
    "train_only": "ResNet-50 · 单库",
    "language": "A · 语言 LoRA",
    "merger": "B · 加连接层",
    "top4": "C · 加视觉末四层",
    "full": "D · 全视觉编码器",
    "paired_rgb": "Qwen · 单图 RGB",
    "sensor": "Qwen · RGB-D",
    "blank": "RGB-D · 测试遮深度",
    "joint_resnet": "ResNet-50 · 联合",
    "joint": "Qwen · 联合",
}
AREAS = {
    "cafe1": "Café 1",
    "cafe2": "Café 2",
    "df_test": "DFood-TJ",
    "val": "Café 1 验证",
    "cafe2_val": "Café 2 验证",
    "df_val": "DFood-TJ 验证",
    "paired_val": "Café 1 配对验证",
    "df_train": "DFood-TJ 训练",
    "train": "Café 1 训练",
}


def parse(raw):
    if raw.strip().startswith("```"):
        raw = "\n".join(raw.strip().splitlines()[1:-1])

    def unique(items):
        if len(dict(items)) != len(items):
            raise ValueError("repeated field")
        return dict(items)

    try:
        d = json.loads(raw, object_pairs_hook=unique)
        assert isinstance(d, dict) and set(d) == set(KEYS)
        assert all(type(x) in (int, float) and math.isfinite(x) for x in d.values())
        return [float(d[k]) for k in KEYS]
    except (ValueError, AssertionError, OverflowError):
        return [np.nan] * 5


def paired(delta, groups):
    labels, idx = np.unique(groups, return_inverse=True)
    sizes = np.bincount(idx)
    totals = np.zeros((len(labels), delta.shape[1]))
    np.add.at(totals, idx, delta)
    n = len(labels)
    rng = np.random.default_rng(20261210)
    f = rng.multinomial(n, np.full(n, 1 / n), size=10000)
    ci = np.quantile(f @ totals / (f @ sizes)[:, None], [0.025, 0.975], axis=0)
    return n, ci


class Study:
    def __init__(self, by_test=True, ckpts=None):
        self.by_test = by_test
        self.ranking = RANK if by_test else VAL
        self.criterion = "test" if by_test else "validation"
        self.y = {k: rows(k) for k in AREAS}
        self.ids = {k: [t["dish_id"] for t in rr] for k, rr in self.y.items()}
        self.people = {
            r["dish_id"]: r["participant_group"] for r in read(path_of("groups"))
        }
        self.tables = {
            k: []
            for k in (
                "metrics",
                "curves",
                "selection_scores",
                "paired",
                "predictions",
                "strata",
                "common",
            )
        }
        self.selection = {}
        self.errors = {}
        self.sds = {task: scale_for(task) for task in TEST}
        self.ckpts = {} if ckpts is None else ckpts

    def group(self, d):
        return self.people[d] if d.startswith("dfood_") else day(d)

    def valrow(self, model, ep, task, loss, values):
        scores = {}
        for s in self.ranking[task]:
            sc = metrics(self.y[s], values(s), self.sds[task])
            self.tables["selection_scores"].append(
                dict(model=model, epoch=ep, split=s, **sc)
            )
            scores[s] = sc
        avg = combine(scores)
        self.tables["curves"].append(
            dict(
                model=model,
                epoch=ep,
                training_loss=loss,
                score=avg,
                invalid=sum(t["invalid"] for t in scores.values()),
            )
        )
        return avg

    def confirm(self, m, task, history, record):
        assert len(history) == 15
        score, ep = min((v, i) for i, v in enumerate(history, 1))
        assert ep == record["epoch"] and abs(score - record["score"]) < 1e-9
        assert record["criterion"] == self.criterion
        assert record["splits"] == list(self.ranking[task])
        self.selection[m] = dict(
            epoch=ep,
            score=score,
            task=task,
            scales=dict(zip(FIELDS, self.sds[task])),
            splits=record["splits"],
        )

    def testrow(self, m, s, values):
        ep = self.selection[m]["epoch"]
        sd = self.sds[self.selection[m]["task"]]
        sc = metrics(self.y[s], values, sd)
        y = matrix(self.y[s])
        diff = values - y
        self.errors[m, s] = np.abs(diff)
        valid = np.isfinite(diff).all(1)
        self.tables["metrics"].append(
            dict(
                model=m,
                epoch=ep,
                split=s,
                n=len(y),
                score=sc["score"],
                role="test" if s in DOMAINS else "validation",
                invalid=sc["invalid"],
                **{k: sc[k] for k in FIELDS},
                kcal_bias=float(diff[valid, 0].mean()),
                mass_bias=float(diff[valid, 1].mean()),
            )
        )
        for k, mask in [("lt400", y[:, 0] < 400), ("ge400", y[:, 0] >= 400)]:
            keep = valid & mask
            self.tables["strata"].append(
                dict(
                    model=m,
                    split=s,
                    group=k,
                    n=int(keep.sum()),
                    mae=float(abs(diff[keep, 0]).mean()),
                    bias=float(diff[keep, 0].mean()),
                    mass_bias=float(diff[keep, 1].mean()),
                )
            )
        for i, key in enumerate(self.ids[s]):
            self.tables["predictions"].append(
                dict(
                    model=m,
                    epoch=ep,
                    split=s,
                    dish_id=key,
                    group=self.group(key),
                    **{"true_" + k: y[i, j] for j, k in enumerate(FIELDS)},
                    **{
                        "pred_" + k: values[i, j] if valid[i] else ""
                        for j, k in enumerate(FIELDS)
                    },
                )
            )

    def rn(self, task):
        path = EXT / (task + "_resnet_rank")
        m = "train_only" if task == "rgb" else "joint_resnet"
        cfg = read_json(path / "config.json")
        assert cfg["training_sha256"] == digest(train_path(task))
        assert cfg["n"] == (2595 if task == "rgb" else 4258)
        assert np.allclose(
            [cfg["scale"][cfg["targets"].index(f)] for f in FIELDS], self.sds[task]
        )

        def values(s):
            selected = [r for r in tab if r["split"] == s]
            assert self.ids[s] == [t["dish_id"] for t in selected]
            return matrix(selected)

        history = []
        for ep, row in enumerate(read(path / "training.csv"), 1):
            key = "test" if self.by_test else "val"
            tab = read(path / f"{key}_{ep:02d}.csv")
            sc = self.valrow(m, ep, task, float(row["training_loss"]), values)
            assert (
                abs(sc - float(row["score" if self.by_test else "validation_score"]))
                < 1e-9
            )
            history.append(sc)
        self.confirm(
            m,
            task,
            history,
            read_json(
                path / ("test_selection.json" if self.by_test else "selection.json")
            ),
        )
        ep = self.selection[m]["epoch"]
        tab = read(path / f"test_{ep:02d}.csv") + read(path / f"val_{ep:02d}.csv")
        assert {int(r["epoch"]) for r in tab} == {self.selection[m]["epoch"]}
        for s in DOMAINS + VAL[task]:
            self.testrow(m, s, values(s))

    def qwen(self, m, task, mode, paired_rgb=False, blank=False, hash_weights=False):
        weights, path = locations(task, mode)
        rt = weights if task == "rgb" else path
        cfg = read_json(rt / "config.json")
        assert (
            cfg["seed"] == SEED
            and cfg["batch"] == 32
            and cfg["epochs"] == 15
            and cfg["optimizer"] == "Adam"
        )
        assert cfg["training_sha256"] == digest(train_path(task))
        assert cfg["mode"] == mode
        batch_steps = math.ceil((4258 if task == "joint" else 2595) / 32)
        assert read_json(rt / "completed.json")["steps"] == batch_steps * 15
        assert all(v > 0 for v in read_json(rt / "initial_grad_norms.json").values())
        h = read(rt / "training.csv")
        assert len(h) == 15 and all(int(v["steps"]) == batch_steps for v in h)
        if hash_weights and str(weights) not in self.ckpts:

            def verify_sha(ep):
                return digest(weights / f"epoch_{ep:02d}.pt")

            with ThreadPoolExecutor(3) as pool:
                self.ckpts[str(weights)] = dict(
                    enumerate(pool.map(verify_sha, range(1, 16)), 1)
                )
        cr = self.ckpts.setdefault(str(weights), {})

        def get(s):
            ss = "val" if paired_rgb and s == "paired_val" else s
            prefix = "blank_" if blank and s in DOMAINS else ""
            record = read_json(path / f"{prefix}{ss}_{ep:02d}.json")
            assert (
                record["epoch"] == ep
                and record["mode"] == mode
                and record["task"] == task
                and record["blank"] == blank
            )
            assert record["manifest"] == digest(path_of(ss))
            assert record["sha256"] == cr.setdefault(ep, record["sha256"])
            pred = record["predictions"]
            assert [r["dish_id"] for r in pred] == self.ids[ss]
            arr = np.array([parse(r["raw"]) for r in pred])
            assert np.allclose(arr, matrix(pred), equal_nan=True)
            if ss != s:
                used = set(self.ids[s])
                mask = [d in used for d in self.ids[ss]]
                assert [d for d in self.ids[ss] if d in used] == self.ids[s]
                arr = arr[mask]
            return arr

        if not blank:
            history = []
            checktask = "sensor" if paired_rgb else task
            for ep, line in enumerate(h, 1):
                assert int(line["epoch"]) == ep
                history.append(
                    self.valrow(m, ep, checktask, float(line["training_ce"]), get)
                )
            self.confirm(
                m,
                checktask,
                history,
                read_json(
                    path
                    / (
                        "test_selection.json"
                        if self.by_test
                        else "paired_selection.json"
                        if paired_rgb
                        else "selection.json"
                    )
                ),
            )
        else:
            self.selection[m] = dict(self.selection["sensor"])
        ep = self.selection[m]["epoch"]
        self.selection[m].update(
            mode=mode, parameters=sum(cfg["counts"].values()), sha256=cr[ep]
        )
        eval_task = "sensor" if paired_rgb else task
        for s in TEST[eval_task] + (() if blank else VAL[eval_task]):
            self.testrow(m, s, get(s))

    def compare(self, a, b, s):
        if (a, s) not in self.errors or (b, s) not in self.errors:
            return
        delta = self.errors[a, s] - self.errors[b, s]
        valid = np.isfinite(delta).all(1)
        groups = np.array([self.group(t) for t in self.ids[s]])
        n, ci = paired(delta[valid], groups[valid])
        for j, f in enumerate(FIELDS):
            self.tables["paired"].append(
                dict(
                    model=a,
                    reference=b,
                    split=s,
                    metric=f,
                    n=int(valid.sum()),
                    groups=n,
                    difference=float(delta[valid, j].mean()),
                    low=float(ci[0, j]),
                    high=float(ci[1, j]),
                )
            )

    def export(self, folder, winner=None):
        for s in DOMAINS:
            preds = {m: v for (m, split), v in self.errors.items() if split == s}
            keep = np.logical_and.reduce(
                [np.isfinite(v).all(1) for v in preds.values()]
            )
            for m, errors in preds.items():
                avg = errors[keep].mean(0)
                self.tables["common"].append(
                    dict(model=m, split=s, n=int(keep.sum()), **dict(zip(FIELDS, avg)))
                )
        checks = [(b, a) for a, b in itertools.combinations(SINGLE, 2)]
        checks += [
            ("joint_resnet", "train_only"),
            ("sensor", "paired_rgb"),
            ("sensor", "blank"),
            ("joint", "joint_resnet"),
            ("joint", winner),
            ("joint", "train_only"),
        ]
        for a, b in checks:
            for s in DOMAINS:
                self.compare(a, b, s)
        for name, records in self.tables.items():
            if records:
                save_csv(folder / (name + ".csv"), records)
        save_csv(
            folder / "split_ids.csv",
            [
                dict(dish_id=d, split=k, cluster=self.group(d))
                for k in AREAS
                if k != "paired_val"
                for d in self.ids[k]
            ],
        )
        dump(
            folder / "selection.json",
            dict(
                models=self.selection,
                strategy=winner,
                criterion=self.criterion,
                extension_mode=self.selection.get("joint", {}).get("mode"),
                rule="mean of per-domain means of five MAEs divided by the training target population standard deviations",
                locked=read_json(EXT / "split/lock.json"),
            ),
        )
        for r in self.tables["metrics"]:
            if r["role"] != "test":
                continue
            print(
                r["model"],
                r["epoch"],
                r["split"],
                r["invalid"],
                *[round(r[f], 3) for f in FIELDS],
            )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=("resnet", "rgb", "all"), default="all")
    ap.add_argument("--hash-weights", action="store_true")
    args = ap.parse_args()
    ckpts = {}
    for by_test in (True, False):
        study = Study(by_test, ckpts)
        for task in ("rgb", "joint"):
            study.rn(task)
        winner = None
        if args.stage != "resnet":
            for mode in MODES:
                study.qwen(mode, "rgb", mode, hash_weights=args.hash_weights)
            winner = min(MODES, key=lambda m: study.selection[m]["score"])
            filename = "strategy.json" if by_test else "validation_strategy.json"
            assert winner == read_json(EXT / filename)["mode"]
        if args.stage == "all":
            scope = read_json(EXT / "strategy.json")["mode"]
            study.qwen("paired_rgb", "rgb", scope, paired_rgb=True)
            study.qwen("sensor", "sensor", scope, hash_weights=args.hash_weights)
            ep = study.selection["sensor"]["epoch"]
            if by_test and all(
                (EXT / "sensor" / f"blank_{s}_{ep:02d}.json").exists()
                for s in TEST["sensor"]
            ):
                study.qwen("blank", "sensor", scope, blank=True)
            study.qwen("joint", "joint", scope, hash_weights=args.hash_weights)
        suffix = "" if args.stage == "all" else "_" + args.stage
        print("Selected by", study.criterion, "best Qwen", winner)
        study.export(
            EXT / ("summary" + suffix + ("" if by_test else "_validation")), winner
        )

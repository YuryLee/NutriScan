"""Verify fresh visible-only RGB inference against the earlier merged-test predictions."""

import math
import statistics
import numpy as np
from openpyxl import Workbook, load_workbook
from cohort import RUN, DATA, read, FIELDS, dump, save_csv
from criteria import read_json, matrix
from masked_inputs import PAIRS, N
from summarize import parse
from workbook import add, append_notes, KEYS

ORIGINAL = RUN / "masked_joint" / "analysis"
ROOT = RUN / "visible_retest"
DOMAINS = {"dfood": "DFood-TJ", "cafe1": "Café 1", "cafe2": "Café 2"}
MODELS = {"resnet": "ResNet-50", "qwen": "Qwen3.5-9B D"}


def main():
    train = read(RUN / "balanced/split/joint_train.csv")
    assert len(train) == 4258
    seen = {r["dish_id"] for r in train}
    sd = [statistics.pstdev(float(r[k]) for r in train) for k in FIELDS]
    old = {
        (r["model"], r["domain"], r["dish_id"]): r
        for r in read(ORIGINAL / "predictions.csv")
    }
    picked = {
        r["model"]: r
        for r in read(ORIGINAL / "selected.csv")
        if r["train"] == "visible"
    }
    scores = []
    details = {m: [] for m in MODELS}
    exact = {}
    records = []
    for d, area in DOMAINS.items():
        truth = [
            r for s in PAIRS[d] for r in read(RUN / "balanced/split" / (s + ".csv"))
        ]
        ids = [r["dish_id"] for r in truth]
        assert len(set(ids)) == len(ids) == N[d] and seen.isdisjoint(ids)
        seen.update(ids)
        y = matrix(truth)
        for m, name in MODELS.items():
            raw = read_json(ROOT / f"{m}_{d}.json")
            assert (
                not raw["masked"]
                and raw["model"] == m
                and raw["domain"] == d
                and raw["epoch"] == int(picked[m]["epoch"])
            )
            p = raw["predictions"]
            assert [r["dish_id"] for r in p] == ids
            z = matrix(p)
            if m == "qwen":
                np.testing.assert_allclose(
                    z,
                    np.array([parse(r["raw"]) for r in p]),
                    atol=0,
                    rtol=0,
                    equal_nan=True,
                )
            prior = np.array(
                [[float(old[m, d, i]["visible_" + k]) for k in FIELDS] for i in ids]
            )
            valid = np.isfinite(z).all(1)
            same = np.all(prior == z, axis=1)
            err = np.abs(y - z)
            mae = err[valid].mean(0)
            score = statistics.fmean(mae / sd)
            assert abs(score - raw["metrics"]["score"]) < 1e-10
            if d == "dfood":
                exact[m] = int((err[valid, 1] < 1e-6).sum())
            scores.append(
                [
                    area,
                    name,
                    raw["epoch"],
                    len(y),
                    int(valid.sum()),
                    *mae.tolist(),
                    score,
                    int(same.sum()),
                ]
            )
            row = dict(
                domain=d,
                model=m,
                epoch=raw["epoch"],
                samples=len(y),
                valid=int(valid.sum()),
                **dict(zip(FIELDS, mae)),
                score=score,
                identical=int(same.sum()),
                max_delta=float(np.nanmax(np.abs(z - prior))),
            )
            records.append(row)
            print(
                d,
                m,
                *[round(float(x), 5) for x in [*mae, score]],
                row["identical"],
                row["max_delta"],
            )
            for i, key in enumerate(ids):
                details[m].append(
                    [
                        area,
                        key,
                        *y[i].tolist(),
                        *z[i].tolist(),
                        *err[i].tolist(),
                        "一致" if same[i] else "有差异",
                    ]
                )
    assert len(seen) == 5612
    overall = {
        m: statistics.fmean(r["score"] for r in records if r["model"] == m)
        for m in MODELS
    }
    dump(
        ROOT / "audit.json",
        dict(
            test_n=1354,
            training_n=4258,
            exact_grams_dfood=exact,
            overall=overall,
            metrics=records,
        ),
    )
    save_csv(ROOT / "metrics.csv", records)
    print(overall, exact)
    book = Workbook()
    book.remove(book.active)
    hi = set()
    for i in (0, 2, 4):
        for j in range(5, 11):
            if scores[i][j] != scores[i + 1][j]:
                hi.add((i + 2 + int(scores[i][j] > scores[i + 1][j]), j + 1))
    tab = add(
        book,
        "原图复测",
        [
            "测试集",
            "联合模型",
            "轮次",
            "餐数",
            "有效数",
            *KEYS,
            "标准化均值",
            "与上次相同",
        ],
        [16, 21, 10, 10, 10, 15, 13, 15, 13, 13, 16, 16],
        scores,
        "C2",
        hi,
        False,
    )
    for i in range(2, 8):
        tab.cell(i, 11).number_format = "0.00000"
    append_notes(
        tab,
        [
            "训练和测试都使用未人工遮挡的原始 RGB 图。Café 1 与 DFood-TJ 联合训练 4,258 餐，测试包含已合并的原验证集。浅绿色标出同一测试集内较低的误差。",
            f"三域等权综合分为 ResNet-50 {overall['resnet']:.5f}、Qwen3.5-9B D {overall['qwen']:.5f}。每域取五项 MAE 除以联合训练集对应标准差后的平均值，均越小越好。",
            "复测固定上次按三个合并测试集选出的权重，未再选轮。沿用测试集择优的结果可能偏乐观。最后一列统计五项输出与上次完全相同的餐数。",
            f"在 DFood-TJ 的 477 餐中，Qwen D 的预测重量和标签相差小于 0.000001 g 的有 {exact['qwen']} 餐。原图可能含电子秤读数。",
        ],
    )
    tab.sheet_view.zoomScale = 85
    for m, desc in MODELS.items():
        sheet = add(
            book,
            desc + " 逐餐",
            [
                "测试集",
                "餐食编号",
                *[
                    prefix + " · " + k
                    for prefix in ["真值", "预测", "绝对误差"]
                    for k in KEYS
                ],
                "与上次比较",
            ],
            [16, 24] + [23] * 15 + [16],
            details[m],
            "C2",
        )
        sheet.sheet_view.zoomScale = 80
    out = DATA / "NutriScan_deliverables/NutriScan-visible-retest.xlsx"
    book.save(out)
    copy = load_workbook(out, read_only=True, data_only=True)
    assert all(s.max_row == 1355 for s in copy.worksheets[1:])
    for row, ref in zip(list(copy.worksheets[0].values)[1:7], scores, strict=True):
        for x, v in zip(row[2:], ref[2:], strict=True):
            assert math.isclose(x, v, abs_tol=1e-12)
    copy.close()
    print(out, out.stat().st_size)


if __name__ == "__main__":
    main()

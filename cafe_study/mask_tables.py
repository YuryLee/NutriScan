"""Formatting shared by the Chinese report and the analysis workbook."""

from cohort import FIELDS, RUN, DATA, read
from criteria import read_json
from masked_inputs import N

ROOT = RUN / "masked_joint"
OUT = ROOT / "analysis"
DEST = DATA / "NutriScan_deliverables"
TITLE = "NutriScan-masked-joint"
MODELS = {"resnet": "ResNet-50", "qwen": "Qwen D"}
SETS = {"cafe1": "Café 1", "cafe2": "Café 2", "dfood": "DFood-TJ"}
NAMES = {"visible": "原图", "masked": "遮挡"}
TERMS = (*FIELDS, "score")
HEAD = ["热量 kcal", "重量 g", "蛋白质 g", "碳水 g", "脂肪 g", "域分"]
FIELD = dict(zip(TERMS, HEAD))
CHANGES = {
    "retrain": "遮挡重训 − 未遮挡",
    "remove_at_test": "仅测试遮挡 − 未遮挡",
    "train_after_removal": "遮挡重训 − 仅测试遮挡",
    "restore_at_test": "遮挡训练后恢复原图 − 遮挡重训",
    "qwen_minus_resnet": "Qwen D − ResNet-50",
}
NOTES = [
    "训练集共 4,258 餐，含 Café 1 的 2,595 餐和 DFood-TJ 的 1,663 餐。两个模型均直接从一张 RGB 图估计整餐五项数值。",
    "原验证集全部并入对应测试集。Café 1 共 649 餐，Café 2 共 228 餐，DFood-TJ 共 477 餐。中餐测试涉及 10 位参与者，与训练参与者无重叠。",
    "逐餐汇总绝对误差。每域取五项 MAE 除以联合训练集对应标准差后的等权平均，三域等权平均得到综合分。误差和分数均越小越好。",
    "每个模型和条件独立从 15 轮中取测试综合分最低的一轮，平局选较早轮。测试参与选轮，结果可能偏乐观，仅作探索性比较。",
    "遮挡组在原始分辨率下覆盖可见的秤屏或局部显示区，再按各模型原流程缩放。原图组使用已有逐轮预测，按本次合并口径重新选轮。",
    "差值按未四舍五入的数值计算。负值表示误差降低。配对区间以采集日或参与者为单位重采样，不含选轮和不同训练种子的影响。",
]


def as_number(value):
    if value == "":
        return None
    try:
        return int(value)
    except ValueError:
        try:
            return float(value)
        except ValueError:
            return value


def table(name):
    return [
        {
            k: as_number(v)
            if k
            not in (
                "dish_id",
                "group",
                "model",
                "domain",
                "train",
                "test",
                "metric",
                "type",
            )
            else v
            for k, v in r.items()
        }
        for r in read(OUT / (name + ".csv"))
    ]


def index(records, *keys):
    out = {tuple(r[k] for k in keys): r for r in records}
    assert len(out) == len(records)
    return out


def values(r):
    return [r[k] for k in TERMS]


class Study:
    def __init__(self):
        self.selection = read_json(OUT / "selection.json")
        self.best = index(table("selected"), "model", "train")
        self.vals = index(table("metrics"), "model", "domain", "train")
        self.controls = index(table("controls"), "model", "train", "test")
        self.pairs = index(
            table("paired_intervals"), "type", "model", "domain", "metric"
        )
        self.curves = index(table("epochs"), "model", "train", "epoch")
        self.audit = read_json(ROOT / "mask_checks.json")
        assert len(self.vals) == 12 and len(self.best) == 4 and len(self.controls) == 8
        assert self.audit["mask_lock"] == self.selection["lock"]
        assert N == self.selection["merged"]

    def coverage(self):
        return sum(r["n"] - r["invalid"] for r in self.vals.values()), sum(
            r["n"] for r in self.vals.values()
        )

    def changes(self, model, domain):
        return [
            self.vals[model, domain, "masked"][k]
            - self.vals[model, domain, "visible"][k]
            for k in TERMS
        ]

    def control_rows(self):
        for model in MODELS:
            for train, test in [
                ("visible", "visible"),
                ("visible", "masked"),
                ("masked", "masked"),
                ("masked", "visible"),
            ]:
                yield self.controls[model, train, test]

    def match(self, model, field, domain="dfood"):
        rows = [
            r
            for r in table("paired_epochs")
            if r["model"] == model and r["domain"] == domain
        ]
        assert len(rows) == 15
        return sum(r[field] < 0 for r in rows)

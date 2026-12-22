"""Fetch only the artifacts needed for the local NutriScan mode, with integrity checks."""

import argparse
import hashlib
import json
from pathlib import Path
from typing import NamedTuple

from runtime_paths import DATA, REPO, ROOT, RUN

HUB_REPO = "Lemma456/NutriScan"
HUB_REVISION = "a9b012fada2bf5d04e60a8e4a1d04039d6ea42d9"
BASE_DIR = "NutriScan_VLM/ingredient_qwen35"


class Resource(NamedTuple):
    repo: str
    revision: str
    root: Path
    name: str
    size: int
    digest: str

    @property
    def path(self):
        return self.root / self.name

    def verify(self, path):
        if path.stat().st_size != self.size:
            raise ValueError(f"文件大小不符，已停止加载 {path}")
        if len(self.digest) == 64:
            check = hashlib.sha256()
        else:
            # Qwen's non-LFS metadata uses Git blob identifiers.
            check = hashlib.sha1(f"blob {self.size}\0".encode(), usedforsecurity=False)
        with path.open("rb") as f:
            for chunk in iter(lambda: f.read(8 << 20), b""):
                check.update(chunk)
        if check.hexdigest() != self.digest:
            raise ValueError(f"文件校验失败，未覆盖原文件。请检查 {path}")


def resources(full):
    team = json.loads((ROOT / "weights_manifest.json").read_text(encoding="utf-8"))
    for name, spec in team.items():
        if full or name.startswith(("models/r_mask/", "joint_items/")):
            yield Resource(HUB_REPO, HUB_REVISION, RUN, name, spec["size"], spec["sha256"])
    if full:
        manifest = REPO / BASE_DIR / "source_manifest.json"
        base = json.loads(manifest.read_text(encoding="utf-8"))
        for f in base["files"]:
            if f["name"] in (".gitattributes", "README.md"):
                continue
            yield Resource(
                base["repository"], base["revision"], DATA / BASE_DIR / "base_model",
                f["name"], f["bytes"], f.get("sha256") or f["git_blob_sha1"],
            )


def fetch(spec):
    from huggingface_hub import hf_hub_download
    from huggingface_hub.errors import HfHubHTTPError

    # Use a separate directory until the downloaded bytes match the project manifest.
    # Keeping staging on the destination filesystem avoids a second 19 GB base copy.
    stage = spec.root / ".nutriscan-download"
    try:
        path = Path(hf_hub_download(
            repo_id=spec.repo,
            revision=spec.revision,
            filename=spec.name,
            local_dir=stage,
            token=False,
        ))
    except HfHubHTTPError as error:
        if error.response is not None and error.response.status_code in (401, 403, 404):
            raise RuntimeError(
                f"无法下载 {spec.repo}/{spec.name}。请检查是否可访问 Hugging Face 官方站点，"
                "或按部署说明手动下载模型。"
            ) from error
        raise
    spec.verify(path)
    spec.path.parent.mkdir(parents=True, exist_ok=True)
    if spec.path.exists():
        spec.verify(spec.path)
    else:
        path.replace(spec.path)


def prepare(full, offline=False):
    needed = list(resources(full))
    missing = [r for r in needed if not r.path.exists()]
    if offline and missing:
        raise FileNotFoundError("离线启动缺少 " + str(missing[0].path))
    if missing:
        mb = sum(r.size for r in missing) / 1e6
        print(f"将从 Hugging Face 下载 {len(missing)} 个文件，合计 {mb:,.1f} MB。", flush=True)
    for i, spec in enumerate(needed, 1):
        if spec.path.exists():
            print(f"[{i}/{len(needed)}] 校验 {spec.name}", flush=True)
            spec.verify(spec.path)
        else:
            print(f"[{i}/{len(needed)}] 下载 {spec.repo} / {spec.name}", flush=True)
            fetch(spec)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--full", action="store_true", help="同时准备两组 Qwen 权重及官方基座")
    p.add_argument("--offline", action="store_true", help="只检查本机文件，跳过网络访问")
    args = p.parse_args()
    prepare(args.full, args.offline)

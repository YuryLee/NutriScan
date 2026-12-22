"""Launch NutriScan on this computer. Default to CPU; the full GPU mode is opt-in."""

import argparse
import hashlib
import os
from pathlib import Path
import socket
import subprocess
import sys
import threading
import time
import venv
import webbrowser

ROOT = Path(__file__).resolve().parent
APP = ROOT / "nutriscan"


def bootstrap(opts):
    if not (3, 10) <= sys.version_info[:2] <= (3, 12):
        raise RuntimeError("请使用 64 位 Python 3.10 至 3.12，推荐 Python 3.11。")
    profile = "full" if opts.full else "cpu"
    env = APP / (".venv-" + profile)
    py = env / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    packages = APP / ("requirements-server.txt" if opts.full else "requirements-local.txt")
    deps = ROOT / "requirements-qwen.txt" if opts.full else APP / "requirements.txt"
    sign = hashlib.sha256(packages.read_bytes() + deps.read_bytes()).hexdigest()
    stamp = env / ".nutriscan-requirements"
    if not py.exists() or not stamp.exists() or stamp.read_text().strip() != sign:
        if opts.offline:
            raise RuntimeError("尚未完成依赖安装。请先在联网状态下启动一次。")
        print("首次使用，正在为本项目创建独立环境并安装依赖。", flush=True)
        if not py.exists():
            venv.create(env, with_pip=True)
        pip = [str(py), "-m", "pip", "install", "--disable-pip-version-check"]
        # Older bundled pip versions can reject valid wheel names on the PyTorch index.
        subprocess.run(pip + ["pip>=25.1"], check=True)
        if opts.full:
            subprocess.run(pip + ["torch==2.10.0", "torchvision==0.25.0",
                                   "--index-url", "https://download.pytorch.org/whl/cu128"], check=True)
        elif sys.platform in ("linux", "win32"):
            subprocess.run(pip + ["torch==2.8.0", "torchvision==0.23.0",
                                   "--index-url", "https://download.pytorch.org/whl/cpu"], check=True)
        subprocess.run(pip + ["-r", str(packages)], check=True)
        stamp.write_text(sign)
    return subprocess.call([str(py), "-B", "-u", str(Path(__file__).resolve()),
                            "--current-env", *sys.argv[1:]])


def prepare_baselines(offline):
    import shutil
    from regions import load_detector
    from resnet import weights_for

    model_dir = APP / ".model"
    author, detector = model_dir / "weights.pth", model_dir / "food.onnx"
    if offline and not (author.is_file() and detector.is_file()):
        raise FileNotFoundError("本机缺少 ResNet-50 作者权重或 YOLO 权重，请先联网准备模型。")
    model_dir.mkdir(exist_ok=True)
    if not author.is_file():
        tmp = author.with_suffix(".part")
        shutil.copyfile(weights_for(None), tmp)
        weights_for(tmp)
        tmp.replace(author)
    else:
        weights_for(author)
    load_detector()


def open_browser(url):
    from urllib.request import build_opener, ProxyHandler

    client = build_opener(ProxyHandler({}))
    for _ in range(200):
        try:
            with client.open(url + "api/status", timeout=1) as r:
                if r.status == 200:
                    webbrowser.open(url)
                    return
        except OSError:
            pass
        time.sleep(0.25)


def main():
    p = argparse.ArgumentParser(description="NutriScan 本地餐食分析")
    modes = p.add_mutually_exclusive_group()
    modes.add_argument("--full", action="store_true", help="启用五模型服务，需 Linux 和 NVIDIA GPU")
    modes.add_argument("--author-only", action="store_true", help="只使用公开的 ResNet-50 作者模型")
    p.add_argument("--offline", action="store_true", help="只使用本机安装的环境与权重")
    p.add_argument("--prepare-only", action="store_true", help="准备并检查文件后退出")
    p.add_argument("--current-env", action="store_true", help="使用当前 Python 环境，跳过依赖安装")
    p.add_argument("--no-browser", action="store_true", help="关闭自动打开浏览器")
    p.add_argument("--port", type=int, default=8765, help="本地端口，默认 8765")
    opts = p.parse_args()
    if opts.full and not opts.prepare_only and (
        sys.platform != "linux" or not Path("/usr/bin/nvidia-smi").exists()
    ):
        p.error("五模型服务需要 Linux 和 NVIDIA 驱动。普通电脑请去掉 --full。")
    if not 1 <= opts.port <= 65535:
        p.error("端口号超出范围。")
    if not opts.prepare_only:
        with socket.socket() as probe:
            try:
                probe.bind(("127.0.0.1", opts.port))
            except OSError:
                p.error(f"本地端口 {opts.port} 不可用。若已有服务请直接打开网页，或用 --port 换一个端口。")
    if not opts.current_env:
        return bootstrap(opts)
    sys.path[:0] = [str(APP), str(ROOT)]
    if os.getenv("NUTRISCAN_VENDOR"):
        sys.path.insert(0, os.environ["NUTRISCAN_VENDOR"])
    os.environ.update(NUTRISCAN_CPU_ONLY="0" if opts.full else "1",
                      NUTRISCAN_BIND="127.0.0.1", NUTRISCAN_PORT=str(opts.port))
    if opts.offline:
        os.environ["HF_HUB_OFFLINE"] = "1"
    if not opts.author_only:
        from fetch_models import prepare
        prepare(opts.full, offline=opts.offline)
    print("正在准备 ResNet-50 作者权重和 YOLO 检测模型。", flush=True)
    prepare_baselines(opts.offline)
    if opts.prepare_only:
        print("所有文件已通过校验。")
        return 0

    url = f"http://127.0.0.1:{opts.port}/"
    print(f"请在浏览器中打开 {url} ，使用期间保留此窗口。按 Ctrl+C 退出。", flush=True)
    if not opts.no_browser:
        threading.Thread(target=open_browser, args=(url,), daemon=True).start()
    if opts.author_only:
        import runpy
        # This launcher always runs on the user's computer.
        os.environ.pop("NUTRISCAN_ENDPOINT", None)
        runpy.run_path(str(APP / "server.py"), run_name="__main__")
    else:
        import serve
        serve.run(serve.build_app())
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit(130)
    except (RuntimeError, OSError, ValueError, ImportError, subprocess.CalledProcessError) as exc:
        print(f"启动未完成。{exc}", file=sys.stderr)
        sys.exit(1)

"""Serialize requests on one GPU. Release it when classroom demos are idle."""

import asyncio
import json
import os
from pathlib import Path
import sys
import time

IDLE_SECS = 1200


class WorkerError(Exception):
    pass


async def available_gpu():
    proc = await asyncio.create_subprocess_exec(
        "/usr/bin/nvidia-smi",
        "--query-gpu=uuid,memory.free,compute_cap",
        "--format=csv,noheader,nounits",
        stdout=asyncio.subprocess.PIPE,
    )
    try:
        out, _ = await asyncio.wait_for(proc.communicate(), timeout=10)
    except asyncio.TimeoutError:
        proc.kill()
        await proc.wait()
        raise
    cards = []
    for row in out.decode().splitlines():
        try:
            uuid, free, cap = (s.strip() for s in row.split(","))
            if uuid.startswith("GPU-") and float(cap) >= 8 and int(free) >= 28000:
                cards.append((int(free), uuid))
        except ValueError:
            continue
    if not cards:
        raise WorkerError("Qwen 暂无可用显卡，请稍后重试或选择 ResNet-50。")
    return max(cards)[1]


class Worker:
    def __init__(self):
        self.lock = asyncio.Lock()
        self.proc = None
        self.last_use = 0
        self.ready = False

    async def start(self):
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=await available_gpu())
        self.proc = await asyncio.create_subprocess_exec(
            sys.executable,
            "-I",
            "-B",
            "-u",
            str(Path(__file__).with_name("qwen_worker.py")),
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            env=env,
        )
        self.ready = False

    async def stop(self):
        self.ready = False
        p, self.proc = self.proc, None
        if not p or p.returncode is not None:
            return
        try:
            p.terminate()
        except ProcessLookupError:
            pass
        try:
            await asyncio.wait_for(p.wait(), timeout=8)
        except asyncio.TimeoutError:
            p.kill()
            await p.wait()

    async def monitor_idle(self):
        while True:
            await asyncio.sleep(30)
            if self.proc and not self.lock.locked():
                async with self.lock:
                    if (
                        self.proc.returncode is not None
                        or time.monotonic() - self.last_use >= IDLE_SECS
                    ):
                        await self.stop()

    async def exchange(self, key, raw):
        if self.proc is None or self.proc.returncode is not None:
            await self.start()
        self.proc.stdin.write(f"{key} {len(raw)}\n".encode("ascii"))
        self.proc.stdin.write(raw)
        await self.proc.stdin.drain()
        line = await self.proc.stdout.readline()
        if not line:
            raise WorkerError("Qwen 暂时无法完成推理，请重试或选择 ResNet-50。")
        self.ready = True
        return json.loads(line)

    async def predict(self, key, raw):
        if key not in ("q_mask", "q_zero", "q_items"):
            raise ValueError("Unknown Qwen variant")
        async with self.lock:
            try:
                return await asyncio.wait_for(self.exchange(key, raw), timeout=240)
            except BaseException:
                # A cancelled or failed exchange must never leave an unread
                # prediction that could be delivered to another visitor.
                await self.stop()
                raise
            finally:
                self.last_use = time.monotonic()

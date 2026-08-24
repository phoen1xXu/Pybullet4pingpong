#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""共享内存状态发布工具(双进程渲染的物理侧)。

物理进程(pybullet DIRECT)把机器人各 link 与球的**世界位姿**写入一段共享内存,
Open3D 查看器进程(不打 pybullet)每帧读取最新状态并弹窗渲染。

协议(自描述, 定长 4096 字节 / 1024 个 float32, Windows 上 create/attach 必须同长):
  [0 : n_links*7]        每个 link 的 pos3+quat4(按发布侧给定的 link 顺序)
  [n_links*7 : n_links*7+7)  球 pos3+quat4
  [-3]  n_links
  [-2]  frame_id(单调递增, 检测更新)
  [-1]  step(物理步序号)

单写多读、无锁 last-writer-wins: 只有创建方写, 读者只读; 读侧用
"读 frame_id → 读数据 → 再读 frame_id" 双读校验避免撕裂。

用法(任意 pybullet DIRECT 进程):
    from state_publisher import SharedStateWriter
    w = SharedStateWriter(n_links=16)
    w.write_link(i, pos3, quat4)
    w.write_ball(pos3, quat4)
    w.bump(step)            # step 递增帧版本
    ...
    w.unlink()              # 物理进程退出时清理(仅创建方)

查看器侧:
    r = SharedStateReader()   # name 不存在会重试
    r.frame_id, r.link_pos(i), ...

自测:
    python tools/state_publisher.py --selftest
"""
import argparse
import multiprocessing as mp
import multiprocessing.shared_memory as sm
import sys
import time

import numpy as np

_DFLT_NAME = "pp_viewer_state"
_PROTO_FLOATS = 1024            # 4096 字节定长, create/attach 两边一致(Windows 约束)


class SharedStateWriter:
    """创建(或接管)共享内存并写入状态。"""

    def __init__(self, name=_DFLT_NAME, n_links=None):
        self.name = name
        self._created = False
        self._n = int(n_links) if n_links is not None else None
        try:
            if self._n is None:
                raise FileExistsError        # 未给 n_links 时只允许接管已有缓冲
            self._shm = sm.SharedMemory(name=name, create=True,
                                        size=_PROTO_FLOATS * 4)
            self._created = True
        except FileExistsError:
            self._shm = sm.SharedMemory(name=name)
        self.buf = np.ndarray(_PROTO_FLOATS, dtype=np.float32, buffer=self._shm.buf)
        if self._created:
            self.buf.fill(0.0)
            self.buf[-3] = float(self._n)
            self.buf[-2] = 0.0               # frame_id 从 0 起
            self.buf[-1] = 0.0               # step

    @property
    def n_links(self):
        return int(self.buf[-3])

    def write_link(self, i, pos, quat):
        assert (int(i) + 1) * 7 <= self.n_links * 7 <= _PROTO_FLOATS - 10
        self.buf[i * 7:(i + 1) * 7] = (pos[0], pos[1], pos[2], quat[0], quat[1], quat[2], quat[3])

    def write_ball(self, pos, quat):
        off = self.n_links * 7
        assert off + 7 + 3 <= _PROTO_FLOATS
        self.buf[off:off + 7] = (pos[0], pos[1], pos[2], quat[0], quat[1], quat[2], quat[3])

    def bump(self, step=None):
        """发布一帧完成: frame_id+1(必填 step 时同时写物理步序号)。"""
        self.buf[-2] += 1.0
        if step is not None:
            self.buf[-1] = float(step)

    def unlink(self):
        if self._created:
            try:
                self._shm.unlink()
            except Exception:
                pass
        try:
            self._shm.close()
        except Exception:
            pass


class SharedStateReader:
    """只读订阅者。name 尚不存在时按 retry 节奏重试。"""

    def __init__(self, name=_DFLT_NAME, retries=-1, retry_delay=1.0, on_retry=None):
        self.name = name
        self._retries = retries
        self._retry_delay = retry_delay
        self._on_retry = on_retry
        self._shm = None
        self.buf = None
        while self._shm is None:
            try:
                self._shm = sm.SharedMemory(name=name)
                self.buf = np.ndarray(_PROTO_FLOATS, dtype=np.float32,
                                      buffer=self._shm.buf)
            except FileNotFoundError:
                msg = (f"[viewer] 共享内存 '{name}' 尚未存在(物理进程没启动?), "
                       f"{self._retry_delay}s 后重试...")
                if self._on_retry:
                    self._on_retry(msg)
                else:
                    print(msg, flush=True)
                if retries == 0:
                    raise
                if retries > 0:
                    self._retries -= 1
                time.sleep(self._retry_delay)

    @property
    def n_links(self):
        return int(self.buf[-3])

    @staticmethod
    def _pose(buf, i):
        s = buf[i * 7:(i + 1) * 7]
        return tuple(s[:3]), tuple(s[3:7])

    def snapshot(self):
        """读最新一帧(双读 frame_id 防撕裂)。返回 (frame_id, step, poses)。

        poses: list[(pos3,quat4)] 长度为 n_links, 最后一项为球的位姿。
        """
        while True:
            f0 = float(self.buf[-2])
            poses = [self._pose(self.buf, i) for i in range(self.n_links)]
            poses.append(self._pose(self.buf, self.n_links))   # 球在 robot 之后
            f1 = float(self.buf[-2])
            if f0 == f1:
                return int(f0), int(self.buf[-1]), poses

    def close(self):
        try:
            self._shm.close()
        except Exception:
            pass


def _selftest_child(name, n_links, pipe, go_event):
    """子进程: 等父进程写完 → 读取并校验 → 通过 pipe 返回结果。"""
    try:
        if not go_event.wait(10.0):
            pipe.send(("exc", "parent timeout")); return
        r = SharedStateReader(name, retries=30, retry_delay=0.1)
        fid, step, poses = r.snapshot()
        ok = fid == 7 and step == 42
        for i in range(n_links):
            p, q = poses[i]
            if not (p[0] == i * 10 and q[1] == i):
                ok = False
        bp, _ = poses[-1]
        ok = ok and bp == (3.0, 4.0, 5.0)
        pipe.send(ok)
        r.close()
    except Exception as e:                      # noqa: BLE001
        import traceback
        pipe.send(("exc", repr(e) + "\n" + traceback.format_exc()))


def selftest():
    n_links = 16
    w = SharedStateWriter(n_links=n_links)
    go = mp.Event()
    recv_p, send_p = mp.Pipe(duplex=False)
    child = mp.Process(target=_selftest_child,
                       args=(w.name, n_links, send_p, go), daemon=True)
    child.start()
    try:
        for i in range(n_links):
            w.write_link(i, [i * 10.0, 0.0, 0.0], [1.0, float(i), 0.0, 0.0])
        w.write_ball([3.0, 4.0, 5.0], [1.0, 0.0, 0.0, 0.0])
        for _ in range(7):
            w.bump(42)
        go.set()
        ok = recv_p.recv()
        child.join(15.0)
        if ok is True:
            print("selftest OK", flush=True)
            return 0
        print(f"selftest FAILED: {ok!r}", flush=True)
        return 1
    finally:
        w.unlink()
        if child.is_alive():
            child.terminate()


def main():
    ap = argparse.ArgumentParser(description="共享内存状态发布工具(自测/独立调试)")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--n-links", type=int, default=16)
    args = ap.parse_args()
    if args.selftest:
        sys.exit(selftest())
    # 调试模式: 原地转圈发布球位(可与 viewer 联调)
    w = SharedStateWriter(n_links=args.n_links)
    t0 = time.monotonic()
    try:
        while True:
            t = (time.monotonic() - t0) * 2.0
            x, y, z = 0.8 * np.sin(t), 0.5 * np.cos(t), 1.0 + 0.2 * np.sin(3 * t)
            w.write_ball([x, y, z], [1.0, 0.0, 0.0, 0.0])
            w.bump(0)
            time.sleep(1.0 / 40.0)
    except KeyboardInterrupt:
        pass
    finally:
        w.unlink()
        print("[state_publisher] 已退出并清理共享内存", flush=True)


if __name__ == "__main__":
    main()
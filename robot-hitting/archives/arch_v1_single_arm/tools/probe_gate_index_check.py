#!/usr/bin/env python
# tools/probe_gate_index_check.py
"""腕部奇异门控索引(旧 q[5] / 新 q[6])对步 0 各项可达性结论的影响。只读测量。

存在的理由: `probe_hit_kinematics` 里的奇异门控一度读 `q[5]`, 而 6×6 雅可比最小
奇异值实测定死真正的奇异轴是 **joint6**(q[6]):
    只扫 joint6 → sigma_min = 0.00000 @ 0
    只扫 joint5 → 全程 0.083–0.114, 无异常
2026-09-12 用户决议: 老类 `FidelitySwingController.singularity_margin` 与其测试
保持原样(留一个已知偏差), **探针与新层用正确索引**。本脚本就是那次切换的对照,
用来回答"换对索引之后, 步 0 有哪些结论要改"。

四节:
  1) 重测 roll 论证: 同一目标换 roll, 同时读 joint5 与 joint6 裕度
     → 原注释"最小旋转的 roll 落在腕奇异上"被推翻(roll=0 处 joint6 裕度 79°)
  2) 门控索引 × roll 档数 的可达率对照(150 点 × 3 法向)
  3) 门控索引 × 滑轨档数 的可达率对照
  4) 动作盒真实分布采样 300 组(位置均匀 × 法向盒均匀), 复测"要不要重画动作盒"

用法:
  ../../.venv311/Scripts/python.exe tools/probe_gate_index_check.py

注意: 第 3 节的滑轨档位靠**替掉 `_rail_candidates` 函数**生效, 不能改写
`RAIL_OFFSETS` —— 它是默认参数, 定义时已绑定。
"""
import math
import os
import sys
import time

import numpy as np
import pybullet as p

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import probe_hit_kinematics as K  # noqa: E402


def margin_at(q8, k):
    a = abs(float(q8[k])) % math.pi
    return min(a, math.pi - a)


def main():
    cid, body, idx, lo, hi, face, base_y0, red = K.setup()

    # ---- 1) 重测 docstring 那条 roll 论断 ----
    print('=== 1) 目标 (0,-1.75,1.15) 正前法向, 只换 roll ===')
    print('  roll   pos_res   nrm_err   j5裕度   j6裕度')
    for d in (0, 30, 60, 90, 180):
        orn = K.normal_to_quat(np.array([0.0, 1.0, 0.0]), (0.0, 0.0, 1.0),
                               roll=math.radians(d))
        ok, diag = K.try_reach(
            cid, body, idx, lo, hi, face, base_y0, np.array([0.0, -1.75, 1.15]),
            orn, K.make_seed_bank(lo, hi, 8, 0), 0.55, margin_min=0.0)
        q8 = np.concatenate([diag['rail'], diag['q6']])
        print('  %4d  %8.5f  %8.5f  %6.1f°  %6.1f°' % (
            d, diag['pos_res'], math.degrees(diag['normal_err']),
            math.degrees(margin_at(q8, 5)), math.degrees(margin_at(q8, 6))))

    # ---- 2) 门控索引 × roll 档数 的可达率对照 ----
    rng = np.random.default_rng(0)
    n = 150
    pts = K.sample_points(n, False, rng)
    normals = [np.array(v, float) / np.linalg.norm(v) for v in K.DEFAULT_NORMALS]
    seeds = K.make_seed_bank(lo, hi, 8, 0)
    print('\n=== 2) 可达率(150 点 × 3 法向): 门控索引 × roll 档数 ===')
    print('  门控        roll=1     roll=4     roll=12')
    orig = K.wrist_margin
    try:
        for gate in (5, 6):
            K.wrist_margin = lambda q8, _k=gate: margin_at(q8, _k)
            cells = []
            for nr in (1, 4, 12):
                t0 = time.perf_counter()
                hit = tot = 0
                for nm in normals:
                    for pt in pts:
                        ok, _d, _r = K.try_reach_with_roll(
                            cid, body, idx, lo, hi, face, base_y0, pt, nm,
                            seeds, 0.55, max_rolls=nr)
                        hit += bool(ok)
                        tot += 1
                cells.append('%5.1f%%(%4.0fs)' % (100 * hit / tot,
                                                  time.perf_counter() - t0))
            print('  q[%d](%s)  %s' % (gate, '旧' if gate == 5 else '新',
                                       '  '.join(cells)))
    finally:
        K.wrist_margin = orig

    # ---- 3) 门控 × 滑轨档 的可达率 ----
    # 注意: _rail_candidates 的 offsets 是**默认参数**, 定义时就绑定了原元组,
    # 直接改 K.RAIL_OFFSETS 无效 —— 必须替掉函数本身。
    print('\n=== 3) 可达率(同 150 点 × 3 法向): 门控 × 滑轨档 (roll=1 / roll=12) ===')
    orig_rc = K._rail_candidates
    plans = [('只规则', (0.0,)), ('±0.3', (0.0, 0.3, -0.3)),
             ('±0.6', (0.0, 0.3, -0.3, 0.6, -0.6))]
    try:
        for gate in (5, 6):
            K.wrist_margin = lambda q8, _k=gate: margin_at(q8, _k)
            for label, offs in plans:
                K._rail_candidates = (
                    lambda pt, b, f, _o=offs: orig_rc(pt, b, f, _o))
                cells = []
                for nr in (1, 12):
                    t0 = time.perf_counter()
                    hit = tot = 0
                    for nm in normals:
                        for pt in pts:
                            ok, _d, _r = K.try_reach_with_roll(
                                cid, body, idx, lo, hi, face, base_y0, pt, nm,
                                seeds, 0.55, max_rolls=nr)
                            hit += bool(ok)
                            tot += 1
                    cells.append('%5.1f%%(%3.0fs)' % (
                        100 * hit / tot, time.perf_counter() - t0))
                print('  门控 q[%d](%s)  滑轨 %-6s  roll=1: %s   roll=12: %s' % (
                    gate, '旧' if gate == 5 else '新', label, cells[0], cells[1]))
    finally:
        K._rail_candidates = orig_rc
        K.wrist_margin = orig

    # ---- 4) 复测"动作盒可达率"头条数字(位置均匀 × 法向盒均匀) ----
    # 法向盒取自 hitting_env_base 的动作盒(normal_low/high)。
    print('\n=== 4) 动作盒真实分布采样 300 组(位置均匀 × 法向盒均匀, 门控 q[6]) ===')
    nlo = np.array([-1.0, 0.1, 0.0])
    nhi = np.array([1.0, 1.0, 1.0])
    rng4 = np.random.default_rng(1234)
    p4 = rng4.uniform(K.HIT_LO, K.HIT_HI, size=(300, 3))
    n4 = rng4.uniform(nlo, nhi, size=(300, 3))
    n4 /= np.linalg.norm(n4, axis=1, keepdims=True)
    for gate in (5, 6):
        K.wrist_margin = lambda q8, _k=gate: margin_at(q8, _k)
        hit = 0
        bad = []
        for pt, nm in zip(p4, n4):
            ok, d, _r = K.try_reach_with_roll(
                cid, body, idx, lo, hi, face, base_y0, pt, nm, seeds, 0.55)
            hit += bool(ok)
            if not ok:
                bad.append(pt)
        bad = np.array(bad) if bad else np.zeros((0, 3))
        print('  门控 q[%d](%s)  可达 %5.1f%%  (%d/300)' % (
            gate, '旧' if gate == 5 else '新', 100 * hit / 300, hit))
        if len(bad):
            print('     失败点 y 范围 [%.2f, %.2f]  z 范围 [%.2f, %.2f]  '
                  'y>-0.85 的占比 %.0f%%  z>1.30 的占比 %.0f%%' % (
                      bad[:, 1].min(), bad[:, 1].max(), bad[:, 2].min(),
                      bad[:, 2].max(), 100 * (bad[:, 1] > -0.85).mean(),
                      100 * (bad[:, 2] > 1.30).mean()))
    K.wrist_margin = orig
    p.disconnect(physicsClientId=cid)


if __name__ == '__main__':
    main()

#!/usr/bin/env python
# tools/v5_p2_carry_over.py
"""V5 权重搬运(V5_PLAN §6.2): 4B(SAC 10D) → 零门控 OBS_DIM 维策略。

- 主干权重(latent_pi/mu/log_std/qf*)按 state_dict 同名同形直拷;
- 新增编码器与门保持构造时零初始化 → 门零时新策略与 4B 逐位一致;
- 观测统计: 前 BALL_DIM 维继承 4B(用户决议 2026-08-29, 记录于 V5_PLAN §6.2),
  其余维保持 identity(mean 0 / var 1);
- 纯 torch 逐点校验(不启动 pybullet), max_diff 写入 manifest。

幂等可复跑: 读 4B → 构造 → 搬运 → 校验 → 落盘 runs/v5_warmstart_p3/。
用法: .venv311/Scripts/python.exe tools/v5_p2_carry_over.py [--out-dir runs/v5_warmstart_p3]
"""
import argparse
import json
import os
import pickle
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch as th
import gymnasium
from gymnasium import spaces
from stable_baselines3 import SAC
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from src.envs.competitive_rally_env import CompetitiveRallyEnv  # 仅类常量, 不实例化
from src.obs_layout import (BALL_DIM, GAP_DIM, LEGACY_DIM, OBS_DIM,
                            TRAJ_SAMPLE_TIMES)
from src.policies.zero_gated import ZeroGatedSACPolicy

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC_MODEL = os.path.join(_ROOT, 'runs/sac_stage4b_spread/final_model.zip')
SRC_VECNORM = os.path.join(_ROOT, 'runs/sac_stage4b_spread/vec_normalize.pkl')
NET_ARCH = [256, 256]
GAP_NET_ARCH = [128]
# replay buffer 容量: 热启动后训练侧走 SAC.load, 容量取自本 zip 的超参(训练脚本的
# sac_kwargs 在加载路径上不生效), 故必须在此显式定值。对齐 V5_PLAN §8 的 300k;
# 不传则取 SB3 的 SAC 默认值 100 万, checkpoint 体积会从约 94MB 涨到约 312MB。
# 体积 = 传入 buffer_size × (2×obs + act + 3) × 4B —— 与 n_envs 无关: SB3 内部把
# buffer_size 按 n_envs 均分(实测 300k/4 环境存出 (75000, 4, ...) 共 92.4MB,
# 1M/2 环境存出 (500000, 2, ...) 共 312MB, 两条都逐字节对上)。
BUFFER_SIZE = 300_000
WARMSTART_VERSION = 2        # 2 = 观测加入轨迹/有效期/残差块(54D)


def _git_sha():
    try:
        out = subprocess.run(['git', 'rev-parse', 'HEAD'], capture_output=True,
                             text=True, timeout=5)
        return out.stdout.strip() if out.returncode == 0 else None
    except Exception:
        return None


def make_stub_env():
    """最小桩 env: 只提供 OBS_DIM 维观测空间与 9D 动作空间(值同 HittingEnvBase), 不起物理。

    继承 gymnasium.Env 以通过 SB3 的类型检查; SAC 构造只读 space, 不调用 reset/step。
    """
    hit_pos_low = np.array([-1.0, -1.8, 0.85], dtype=np.float32)
    normal_low = np.array([-1.0, 0.1, 0.0], dtype=np.float32)
    swing_low = np.array([-3.0, 1.0, -1.0], dtype=np.float32)
    act_low = np.concatenate([hit_pos_low, normal_low, swing_low]).astype(np.float32)
    hit_pos_high = np.array([1.0, -0.5, 1.50], dtype=np.float32)
    normal_high = np.array([1.0, 1.0, 1.0], dtype=np.float32)
    swing_high = np.array([3.0, 6.0, 3.0], dtype=np.float32)
    act_high = np.concatenate([hit_pos_high, normal_high, swing_high]).astype(np.float32)

    class _Stub(gymnasium.Env):
        observation_space = spaces.Box(low=CompetitiveRallyEnv.OBS_LOW,
                                       high=CompetitiveRallyEnv.OBS_HIGH,
                                       shape=(OBS_DIM,), dtype=np.float32)
        action_space = spaces.Box(low=act_low, high=act_high,
                                  shape=(9,), dtype=np.float32)

        def reset(self, *args, **kwargs):
            raise NotImplementedError

        def step(self, *args, **kwargs):
            raise NotImplementedError

    return _Stub()


def carry_over():
    """构造零门控策略并直拷 4B 主干权重; 返回 (model, max_diff)。"""
    stub = make_stub_env()
    model = SAC(ZeroGatedSACPolicy, env=stub, buffer_size=BUFFER_SIZE,
                policy_kwargs=dict(
                    net_arch=NET_ARCH, ball_dim=BALL_DIM, gap_net_arch=GAP_NET_ARCH))
    model4 = SAC.load(SRC_MODEL)  # 10D 老模型, 无需 env/物理

    sd4 = model4.policy.state_dict()
    new_sd = model.policy.state_dict()
    carried = []
    for k, v in sd4.items():
        if k in new_sd and tuple(new_sd[k].shape) == tuple(v.shape):
            new_sd[k] = v.clone()
            carried.append(k)
    # 剩余键(gap_encoder/gate 与门控组件)保持构造时零初始化, 不拷贝
    model.policy.load_state_dict(new_sd, strict=True)

    # 门必须还是零(搬运未污染); 编码器是随机初始化, 本就不为零
    gate_keys = [k for k in model.policy.state_dict() if 'gate.' in k]
    gate_max = max(float(model.policy.state_dict()[k].abs().max())
                   for k in gate_keys)
    assert gate_max == 0.0, f'门被污染: gate_max={gate_max}'

    max_diff = verify_pointwise(model4, model)
    return model, carried, gate_max, max_diff


def verify_pointwise(model4, model):
    """门零逐点一致: mean/log_std/deterministic 动作/双 Q 全对比(纯 torch)。

    含一条追加式布局的前缀语义验证: 新增块置零时输出仍须与 4B 逐位一致,
    这样后续再加观测块也不必重搬主干。
    """
    new_actor, old_actor = model.policy.actor, model4.policy.actor
    new_critic, old_critic = model.policy.critic, model4.policy.critic
    rng = np.random.default_rng(0)
    low = CompetitiveRallyEnv.OBS_LOW.astype(np.float64)
    high = CompetitiveRallyEnv.OBS_HIGH.astype(np.float64)
    acts = rng.uniform(-1.0, 1.0, size=(4096, 9)).astype(np.float32)
    legacy_zero = np.concatenate([
        rng.uniform(low[:LEGACY_DIM], high[:LEGACY_DIM], size=(256, LEGACY_DIM)),
        np.zeros((256, OBS_DIM - LEGACY_DIM))], axis=1).astype(np.float32)
    inputs = [
        rng.uniform(low, high, size=(4096, OBS_DIM)).astype(np.float32),
        np.zeros((1, OBS_DIM), dtype=np.float32),
        np.expand_dims(low, 0).astype(np.float32),
        np.expand_dims(high, 0).astype(np.float32),
        legacy_zero,
    ]
    max_diff = 0.0
    with th.no_grad():
        for x in inputs:
            t = th.as_tensor(x)
            n, ln, _ = new_actor.get_action_dist_params(t)
            o, lo, _ = old_actor.get_action_dist_params(t[:, :BALL_DIM])
            for name, a, b in (('mean', n, o), ('log_std', ln, lo)):
                max_diff = max(max_diff, float((a - b).abs().max()))
            a_new = new_actor(t, deterministic=True)
            a_old = old_actor(t[:, :BALL_DIM], deterministic=True)
            max_diff = max(max_diff, float((a_new - a_old).abs().max()))
            for j in range(2):
                qn = new_critic(t, th.as_tensor(acts[:t.shape[0]]))[j]
                qo = old_critic(t[:, :BALL_DIM], th.as_tensor(acts[:t.shape[0]]))[j]
                max_diff = max(max_diff, float((qn - qo).abs().max()))
    return max_diff


def extend_vecnormalize(out_dir):
    """观测统计: 前 BALL_DIM 维继承 4B 的 running 统计, 其余维保持 identity。"""
    venv = DummyVecEnv([lambda: make_stub_env()])
    vn = VecNormalize(venv, norm_obs=True, norm_reward=False, clip_obs=10.0)
    with open(SRC_VECNORM, 'rb') as f:
        vn4 = pickle.load(f)  # 10D 老统计
    vn4_obs_rms = vn4.obs_rms
    vn.obs_rms.mean[:BALL_DIM] = vn4_obs_rms.mean
    vn.obs_rms.var[:BALL_DIM] = vn4_obs_rms.var
    vn.obs_rms.count = vn4_obs_rms.count
    # 新增 23D 保持构造默认 identity(mean 0 / var 1)
    # 保存时剥离 venv 引用(局部桩类不可 pickle); load 时由 set_venv 重新 attach
    vn.venv = None
    vn.save(os.path.join(out_dir, 'vec_normalize.pkl'))
    return vn


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out-dir', default=os.path.join('runs', 'v5_warmstart_p3'))
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    model, carried, gate_max, max_diff = carry_over()
    model.save(os.path.join(args.out_dir, 'warmstart_model.zip'))
    extend_vecnormalize(args.out_dir)
    manifest = {
        'version': WARMSTART_VERSION,
        'git_sha': _git_sha(),
        'src_model': SRC_MODEL,
        'src_vecnorm': SRC_VECNORM,
        'obs_dim': OBS_DIM, 'ball_dim': BALL_DIM, 'gap_dim': GAP_DIM,
        'net_arch': NET_ARCH, 'gap_net_arch': GAP_NET_ARCH,
        'traj_sample_times': list(TRAJ_SAMPLE_TIMES),
        'buffer_size': BUFFER_SIZE,
        'n_carried': len(carried),
        'gate_max_abs': float(gate_max),
        'pointwise_max_diff': float(max_diff),
        'vn_policy': f'obs[:{BALL_DIM}] 继承 4B 统计, 其余 identity(用户决议 2026-08-29)',
    }
    with open(os.path.join(args.out_dir, 'carry_over_manifest.json'), 'w',
              encoding='utf-8') as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
    print(f'carry_over n_carried={len(carried)} gate_max={gate_max:.3e} '
          f'pointwise_max_diff={max_diff:.3e} > out={args.out_dir}')
    assert max_diff < 1e-5, f'逐点校验失败: max_diff={max_diff} ≥ 1e-5'
    print('CARRY_OVER_PASS pointwise == 4B')


if __name__ == '__main__':
    main()
"""env 基类抽取回归测试(REFACTOR_PLAN §3.4 / V5_PLAN P1 门禁)。

覆盖: 垫片血缘解析、vec_normalize pickle 血缘、v4 reset(options) 契约、
OBS 常量单一化。运行: archives 根下 `../../.venv311/Scripts/python.exe -m pytest src/tests/test_env_base_refactor.py -q`
"""
import os
import pickle
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import numpy as np
import pybullet

from src.envs.hitting_env_base import MirrorTransform
from src.envs.single_arm_hitting_env import SingleArmHittingEnv
from src.envs.dual_arm_rally_env import DualArmRallyEnv
from src.envs.competitive_rally_env import CompetitiveRallyEnv


def _degrees_rad(v):
    return v * 180.0 / np.pi


class _SwingWatchEnv(SingleArmHittingEnv):
    """真实子类: 全程记录挥拍期 arm 关节峰值速度。"""

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.peak_arm_speed_dps = 0.0

    def _sim_step(self):
        super()._sim_step()
        ctrl = self.robot_controller
        for j in ctrl.controllable_joint_indices:
            v = abs(pybullet.getJointState(
                ctrl.robot_id, j,
                physicsClientId=self.physics_client_id)[1])
            self.peak_arm_speed_dps = max(self.peak_arm_speed_dps,
                                          _degrees_rad(v))


def test_single_arm_swing_not_frozen():
    """附录A 回归: 单臂挥拍期关节必须真实运动, 不被闲置臂回位冻结。

    2330522 抽取后基类 _execute_joint_interp 每步 _hold_ready('B') 覆盖同一
    本体挥拍目标 → 单臂挥拍峰值 0°/s; 修复后应回到抽取前行为(数百°/s)。
    """
    env = _SwingWatchEnv(render_mode=None, verbose=False)
    try:
        env.reset()
        traj = getattr(env, 'predicted_trajectory', None)
        if traj is not None and len(traj):
            mid = np.array(traj[len(traj) // 2], dtype=float)
        else:
            mid = np.array([0.0, 0.5, 0.05])
        action = np.concatenate([mid, [0.0, 1.0, 0.1], [0.0, -6.0, 0.0]])
        env.step(action)
        assert env.peak_arm_speed_dps >= 200.0, (
            f"单臂挥拍疑似被冻结: 峰值仅 {env.peak_arm_speed_dps:.0f}°/s")
    finally:
        env.close()


def test_shim_module_paths_resolve():
    """历史模块路径必须仍能解析到重构后的类(血缘垫片)。"""
    from src.hitting_env_v3 import HittingEnvV3
    from src.hitting_env_v4_selfplay import HittingEnvV4SelfPlay
    assert HittingEnvV3 is SingleArmHittingEnv
    assert HittingEnvV4SelfPlay is DualArmRallyEnv


def test_vec_normalize_pickle_bloodline():
    """V5 §5.5 pickle 验收: 最强权重 vec_normalize.pkl 可反序列化。"""
    path = os.path.join('runs', 'sac_stage4b_spread', 'vec_normalize.pkl')
    if not os.path.exists(path):
        import pytest
        pytest.skip(f'{path} 不在仓库')
    with open(path, 'rb') as f:
        obj = pickle.load(f)
    assert 'VecNormalize' in type(obj).__name__


def test_obs_bound_single_source():
    """OBS_LOW/HIGH 单一常量: 两个派生环境空间必须一致(以 v4 的 2.1 为准)。"""
    assert np.array_equal(SingleArmHittingEnv.OBS_LOW, DualArmRallyEnv.OBS_LOW)
    assert np.array_equal(SingleArmHittingEnv.OBS_HIGH, DualArmRallyEnv.OBS_HIGH)
    assert DualArmRallyEnv.OBS_HIGH[2] == 2.1


def test_mirror_transform_self_inverse():
    pos = np.array([0.3, -0.7, 1.2], dtype=np.float32)
    vec = np.array([0.5, 3.0, -1.0], dtype=np.float32)
    assert np.allclose(MirrorTransform.pos(MirrorTransform.pos(pos)), pos, atol=1e-5)
    assert np.allclose(MirrorTransform.vec(MirrorTransform.vec(vec)), vec, atol=1e-5)
    assert np.allclose(MirrorTransform.pos(pos)[:2], [-0.3, 0.7], atol=1e-5)


def test_dual_arm_reset_options_target_contract():
    """v4(现 DualArmRallyEnv)reset 补读 options: 目标维必须落到观测与属性。"""
    env = DualArmRallyEnv(render_mode=None, verbose=False)
    try:
        env.reset(seed=7)
        obs0, _ = env.reset(seed=7, options={'return_target_2d': [0.25, 0.85]})
        tgt = np.array([0.25, 0.85, env.TABLE_HEIGHT], dtype=np.float32)
        assert np.allclose(obs0[7:10], tgt, atol=1e-4), obs0[7:10]
        assert np.allclose(env.return_target_2d, [0.25, 0.85], atol=1e-5)
        # 无 options 时回到随机采样
        obs1, _ = env.reset(seed=8)
        assert not np.allclose(obs1[7:9], obs0[7:9], atol=1e-3)
    finally:
        env.close()


def test_v3_v4_differ_only_in_knobs():
    """行为差异必须只通过可覆写常量表达(v3 不裁观测/容差 0.20)。"""
    assert SingleArmHittingEnv.CLIP_OBS is False
    assert DualArmRallyEnv.CLIP_OBS is True
    assert SingleArmHittingEnv.CONTACT_MAX_DIST == 0.20
    assert DualArmRallyEnv.CONTACT_MAX_DIST == 0.12
    assert SingleArmHittingEnv.RANDOMIZE_TARGET is False
    assert DualArmRallyEnv.RANDOMIZE_TARGET is True
    # 超容差取消挥拍是 v3/v4 的历史行为, 不得被 V5 的改动带跑
    assert SingleArmHittingEnv.FAR_ABORTS_SWING is True
    assert DualArmRallyEnv.FAR_ABORTS_SWING is True
    assert CompetitiveRallyEnv.FAR_ABORTS_SWING is False
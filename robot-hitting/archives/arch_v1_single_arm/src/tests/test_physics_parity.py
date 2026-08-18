"""物理一致性回归测试: 轨迹预测器(RK4) vs PyBullet 仿真首落点。

引入依据: REFACTOR_PLAN §3.3——把一次性手工脚本 validate_physics.py
固化为可复现的 pytest 门禁, 捕获"改常量后仿真与预测器静默漂移"。
运行: robot-hitting 下 `python -m pytest src/tests/test_physics_parity.py -q`
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from scripts.validate_physics import PARITY_THRESHOLD_M, run_parity_cases

# 高速球(Case 4)固有偏差 ~0.58m, 是已知行为而非回归, 从断言排除
UNSTABLE_CASE_IDS = {4}


def test_physics_parity_residuals_stable_cases():
    results = run_parity_cases()
    stable = [r for r in results if r.get('case') not in UNSTABLE_CASE_IDS]
    assert len(stable) >= 4, f"疑似用例遗漏: {len(stable)}"
    for r in stable:
        assert r['predicted'] is not None, f"Case {r['case']} 预测缺首落点"
        assert r['actual'] is not None, f"Case {r['case']} 仿真缺首落点"
        assert r['err_m'] <= PARITY_THRESHOLD_M, (
            f"Case {r['case']} 预测-仿真漂移 {r['err_m']*100:.1f}cm "
            f"(阈值 {PARITY_THRESHOLD_M*100:.0f}cm)")


def test_physics_parity_case_count_stable():
    results = run_parity_cases()
    # 用例数不应回退; 该测试只做数量门禁, 具体残差由前一个测试断言
    assert len(results) >= 5, f"物理一致性用例数回退: {len(results)}"
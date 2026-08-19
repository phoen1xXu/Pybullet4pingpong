# src/v2/domain_random.py
"""域随机化(SPEC §7, REF §16.2 Table VIII Tuned 列): 台面/拍面恢复系数 episode 级采样。

论文 `±` 标注项 → 每 episode 开头高斯采样一次、整集固定(与延迟 τ 同构);
无 `±` 的固定参数(摩擦/质量)与随机项同一 config, 一并 changeDynamics 落地。
rest 采样 clamp ≥0(负恢复系数无物理意义); >1 允许(论文分布未截断)。
"""
import numpy as np
import yaml


class DomainRandomizer:
    def __init__(self, cfg_path, pb, table_id, robot_id=None, cid=None, enabled=True):
        with open(cfg_path, encoding='utf-8') as f:
            cfg = yaml.safe_load(f)
        self._rand = cfg['randomize']        # {obj: {param: {mean, std}}}
        self._fixed = cfg['fixed']           # {obj: {param: value}}
        self.enabled = enabled
        self._pb = pb
        self._cid = cid
        self._kw = {'physicsClientId': cid} if cid is not None else {}
        self._table_id = table_id
        self._robot_id = robot_id
        self._table_links = self._find_links(table_id, lambda n: n.startswith('table_link'))
        assert len(self._table_links) == 2, f'台面链必须恰 2 个: {self._table_links}'
        self._net_links = self._find_links(table_id, lambda n: n == 'net_link')
        assert len(self._net_links) == 1, f'网链必须恰 1 个: {self._net_links}'
        # 拍面 = 双面胶(red/black rubber_link); ee_link 是拍骨架不算胶面
        self._paddle_links = (self._find_links(robot_id, lambda n: 'rubber_link' in n)
                              if robot_id is not None else [])
        assert not self._paddle_links or len(self._paddle_links) == 2
        self.params = {}
        self._frozen = {obj: {k: p['mean'] for k, p in params.items()}
                        for obj, params in self._rand.items()}

    def _find_links(self, body_id, pred):
        out = []
        for i in range(self._pb.getNumJoints(body_id, **self._kw)):
            name = self._pb.getJointInfo(body_id, i, **self._kw)[12].decode()
            if pred(name):
                out.append(i)
        return out

    def resample(self):
        """episode 开始: 随机项高斯重采(clamp ≥0 且 ≤1: 恢复系数>1 能量增益);
        固定项原样进 params。关随机化(disabled) = 应用随机项均值(Table VIII 基线),
        保持"论文默认物理"而非 URDF 原值(URDF 台面无 restitution=0, 会消零反弹)。"""
        self.params = {}
        for obj, params in self._rand.items():
            if self.enabled:
                self.params[obj] = {k: float(np.clip(np.random.normal(p['mean'], p['std']), 0.0, 1.0))
                                    for k, p in params.items()}
            else:
                self.params[obj] = dict(self._frozen[obj])
        for obj, params in self._fixed.items():
            self.params.setdefault(obj, {}).update(params)
        return self.params

    def apply(self):
        """把当前 params 写进物理体(disabled 时亦应用: params=随机项均值, 保持论文基线物理)。"""
        self._apply_to(self._table_id, self._table_links, 'table')
        self._apply_to(self._table_id, self._net_links, 'net')
        if self._robot_id is not None:
            self._apply_to(self._robot_id, self._paddle_links, 'paddle')

    def _apply_to(self, body_id, link_ids, obj):
        for i in link_ids:
            self._pb.changeDynamics(body_id, i, **self.params[obj], **self._kw)
# src/v2/referee.py
"""仿真内"裁判"(论文 REF §5.3 / 附录 F): 从接触流形产出高置信球事件。

- 事件: TABLE_ARM / TABLE_OPP / PADDLE_ARM / NET / GROUND / ROBOT_BODY
  (ROBOT_BODY = 球触机器人非拍部位, 对应论文附录 F 的 TABLE/STAND 失败事件, 合并实现)
- 单步多接触时按 PADDLE > ROBOT_BODY > NET > TABLE > GROUND 优先级取一个事件
- 上升沿锁存(latch): 同一种接触连续保持期间只发一次, 接触断开后重置 →
  单次反弹只产生一个事件, 双弹(断开再接触)产生两个事件, 供状态机判"漏接双弹"
- 表侧分类按链路名: table_link_1(世界 +y 半台)=TABLE_OPP, table_link_2(−y 半台)=TABLE_ARM;
  球同触两半台(压中线)时优先 TABLE_ARM(确定性, 不依赖接触列表顺序)
- 穿网问题由 env 的 1/1000 子步 + CCD 缓解(见 env.py); 此处只负责判定
"""

from src.v2.ball import TABLE_TOP_Z


class Referee:
    def __init__(self, pb, table_id, plane_id, robot_id=None, robot_links=None, cid=None):
        self.pb = pb
        self.cid = cid
        self.table_id = table_id
        self.plane_id = plane_id
        self.robot_id = robot_id
        # 机器人拍面链路: 名称含 ee_link / rubber_link 的 link(与 V1 语义一致)
        self.paddle_links = set()
        if robot_id is not None and robot_links is None:
            for i in range(pb.getNumJoints(robot_id, physicsClientId=cid)):
                name = pb.getJointInfo(robot_id, i, physicsClientId=cid)[12].decode().lower()
                if 'ee_link' in name or 'rubber_link' in name:
                    self.paddle_links.add(i)
        elif robot_links is not None:
            self.paddle_links = set(robot_links)
        self.net_links = set()
        # 半台 link → 事件(几何源自 URDF: joint rpy 90° 旋转后 table_link_1=世界 y∈[0,1.37],
        # table_link_2=y∈[-1.37,0], 与 src/config.py 注释的 +y/−y 半台划分一致)
        self._table_side_kind = {}
        for i in range(pb.getNumJoints(table_id, physicsClientId=cid)):
            name = pb.getJointInfo(table_id, i, physicsClientId=cid)[12].decode().lower()
            if 'net' in name:
                self.net_links.add(i)
            elif name == 'table_link_1':
                self._table_side_kind[i] = 'TABLE_OPP'
            elif name == 'table_link_2':
                self._table_side_kind[i] = 'TABLE_ARM'
        self._hold = {k: 0 for k in ('TABLE_ARM', 'TABLE_OPP', 'PADDLE_ARM', 'NET', 'GROUND', 'ROBOT_BODY')}

    def reset(self):
        self._hold = {k: 0 for k in self._hold}

    def _K(self, **kw):
        if self.cid is not None:
            kw['physicsClientId'] = self.cid
        return kw

    def step(self, ball_id, search_z=None):
        """返回本步触发的事件列表(通常 0 或 1 个)。

        search_z: 高于"台面+该高度"的球跳过接触查询(微优化); 默认 None=不过滤——
        拍面在 z≈1.5(高于台面 0.3), 过滤会误杀 PADDLE_ARM。
        """
        if search_z is not None:
            pos, _ = self.pb.getBasePositionAndOrientation(ball_id, **self._K())
            if pos[2] > TABLE_TOP_Z + search_z:
                return []
        kinds = self._raw_kinds(ball_id)
        fired = []
        for kind in kinds:
            self._hold[kind] += 1
            if self._hold[kind] == 1:       # 上升沿
                fired.append(kind)
        for kind in self._hold:
            if kind not in kinds:
                self._hold[kind] = 0
        return fired

    def _raw_kinds(self, ball_id):
        """归一化各接触对 (bodyA/linkA, bodyB/linkB) → 分类列表(优先级降序)。"""
        result = []
        contacts = self.pb.getContactPoints(ball_id, **self._K())
        # GROUND
        if any(self.plane_id in (c[1], c[2]) for c in contacts):
            result.append('GROUND')
        # 台面(含网): 按链路名分类(半台 link 名 → 事件; 压中线同触两半 → 优先本侧)
        table_contacts = [c for c in contacts if self.table_id in (c[1], c[2])]
        if table_contacts:
            net_hit = False
            sides = set()
            for c in table_contacts:
                link = c[3] if c[1] == self.table_id else c[4]
                if link in self.net_links:
                    net_hit = True
                else:
                    kind = self._table_side_kind.get(link)
                    if kind is not None:
                        sides.add(kind)
            if net_hit:
                result.append('NET')
            elif 'TABLE_ARM' in sides or 'TABLE_OPP' in sides:
                result.append('TABLE_ARM' if 'TABLE_ARM' in sides else 'TABLE_OPP')
        # 机器人: 拍面=PADDLE_ARM, 其余部位=ROBOT_BODY(失败事件)
        if self.robot_id is not None:
            for c in contacts:
                if c[1] == self.robot_id:
                    kind = 'PADDLE_ARM' if c[3] in self.paddle_links else 'ROBOT_BODY'
                    result.append(kind)
                    break
                if c[2] == self.robot_id:
                    kind = 'PADDLE_ARM' if c[4] in self.paddle_links else 'ROBOT_BODY'
                    result.append(kind)
                    break
        # 优先级: PADDLE > ROBOT_BODY > NET > TABLE > GROUND(与 V1 命中优先语义一致)
        prio = ['PADDLE_ARM', 'ROBOT_BODY', 'NET', 'TABLE_ARM', 'TABLE_OPP', 'GROUND']
        return [k for k in prio if k in result]
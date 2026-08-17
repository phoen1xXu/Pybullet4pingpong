#src/config.py
class PhysicsConstants:

    BALL_MASS = 0.0027  # 2.7g
    BALL_RADIUS = 0.020  # 20mm
    #反弹系数
    BALL_RESTITUTION = 0.93
    TABLE_RESTITUTION = 0.90
    GROUND_RESTITUTION = 0.35
    #线性摩擦
    BALL_LATERAL_FRICTION = 0.35
    TABLE_LATERAL_FRICTION = 0.35
    #旋转摩擦
    BALL_SPINNING_FRICTION = 0.035
    TABLE_SPINNING_FRICTION = 0.035
    #滚动摩擦
    BALL_ROLLING_FRICTION = 0.01
    TABLE_ROLLING_FRICTION = 0.02
    ROBOT_LATERAL_FRICTION = 0.8

    AIR_DENSITY = 1.225  # 标准大气密度
    DRAG_COEFFICIENT = 0.47  # 球体阻力系数 （原0.47）
    MAGNUS_COEFFICIENT = 1.0e-6 # 马格努斯效应系数

    # 【新增】球网的物理系数
    NET_RESTITUTION = 0.2  # 非常低
    NET_LATERAL_FRICTION = 0.5  # 球网摩擦力高
    NET_SPINNING_FRICTION = 0.1

    # 【新增】桌面弹跳的切向速度保留系数（预测器用，经验校准）
    # 1.0 = 完全无损失；0.85 = 每次弹跳水平速度损失 15%
    TABLE_TANGENTIAL_RETENTION = 0.76
class PhysicsConstants_caculate(PhysicsConstants):
    """
        轨迹预测器专用常量。
        默认完全继承仿真常量，保证 train/predict 物理一致。
        如需为预测器做特殊近似，在此重写字段。
        """
    pass

class TableConstants:
    TABLE_LENGTH = 2.74  # 沿 Y 轴
    TABLE_WIDTH = 1.525  # 沿 X 轴
    TABLE_HEIGHT = 0.76  # 沿 Z 轴
    NET_HEIGHT = 0.1525
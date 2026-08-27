# 状态机全路径表(表 5-1 素材, test_state_machine.py 提取)

## 胜利序列(2)

| # | 语义 | 事件序列 |
|---|---|---|
| 1 | 直接命中 | TABLE_ARM → PADDLE_ARM → TABLE_OPP → GROUND |
| 2 | 先网后台 | TABLE_ARM → PADDLE_ARM → NET → TABLE_OPP → NET |

## 失利序列(13)

| # | 语义 | 事件序列 |
|---|---|---|
| 1 | 发球落地 | GROUND |
| 2 | 发球撞网 | NET |
| 3 | 发球落对方半台 | TABLE_OPP |
| 4 | 发球直接打拍(坏球) | PADDLE_ARM |
| 5 | 本侧台双弹(漏接) | TABLE_ARM → TABLE_ARM |
| 6 | 弹起后未被击 | TABLE_ARM → TABLE_OPP |
| 7 | 回球落本侧(短球) | TABLE_ARM → PADDLE_ARM → TABLE_ARM |
| 8 | 回球落地 | TABLE_ARM → PADDLE_ARM → GROUND |
| 9 | 触网后二次触网未过 | TABLE_ARM → PADDLE_ARM → NET → NET |
| 10 | 触网后落回本侧 | TABLE_ARM → PADDLE_ARM → NET → TABLE_ARM |
| 11 | 触网后落地 | TABLE_ARM → PADDLE_ARM → NET → GROUND |
| 12 | 发球打机器人身体 | ROBOT_BODY |
| 13 | 回球误打身体 | TABLE_ARM → PADDLE_ARM → ROBOT_BODY |

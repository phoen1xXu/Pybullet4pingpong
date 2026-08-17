import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from src.hitting_env_v4_selfplay import HittingEnvV4SelfPlay

HittingEnvV4SelfPlay.TARGET_X_RANGE = (-0.40, 0.40)
HittingEnvV4SelfPlay.TARGET_Y_RANGE = (0.55, 1.25)

env = HittingEnvV4SelfPlay(verbose=False)
print('obs_dim =', env.observation_space.shape)
print('target 相关属性 =', [k for k in vars(env) if 'target' in k.lower()])

for s in range(5):
    obs, info = env.reset(seed=s)
    tgt = np.atleast_1d(env.current_target_2d)          # 环境实际属性名
    hits = [i for i, v in enumerate(obs)
            for t in tgt if abs(v - t) < 1e-6]
    print(f'seed={s} target={np.round(tgt,4)} 匹配下标={hits}')
    print('  obs =', np.round(obs, 4))

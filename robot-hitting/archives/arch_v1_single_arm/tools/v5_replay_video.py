#!/usr/bin/env python
# tools/v5_replay_video.py
"""V5 训练复盘录像: 分屏对比两组权重在完全相同发球流下的行为。

用法:
    .venv311/Scripts/python.exe tools/v5_replay_video.py
    .venv311/Scripts/python.exe tools/v5_replay_video.py --eps 8 --out runs/xxx/replay/ab.mp4

默认对比 = 热启动权重(runs/v5_warmstart_p3/) vs --b-model 指定的 checkpoint。
注: 观测扩到 54D 后, P3 之前(33D)的 ckpt 与 vn 无法加载(SB3 形状校验会报错),
需显式指定新 run 的产物。
两侧各建一个 pybullet DIRECT client, 逐回合交替录制: A 录第 k 集 -> B 录第 k 集
-> 合成本集 -> 释放, 峰值内存只压一集。同 seed 且逐集同步推进, 两侧面对的发球
序列完全一致, 因此画面差异只来自策略本身。

编码用本机第三方软件附带的 ffmpeg(见 --ffmpeg)。取帧走 getCameraImage 离屏渲染,
不依赖任何新增依赖。
"""
import argparse
import glob
import os
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pybullet as p
from PIL import Image, ImageDraw, ImageFont
from stable_baselines3 import SAC
from stable_baselines3.common.vec_env import DummyVecEnv

from src.envs.competitive_rally_env import make_env
from src.policies.snapshot_pool import SnapshotPolicy, BALL_DIM
from src.policies.zero_gated import ZeroGatedSACPolicy
from src.training.sb3_training import setup_vecnormalize, seed_vec_env
from train_v5_selfplay import CFG, MODEL_4B, VECNORM_4B

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_FFMPEG = r'D:\Solidworks\SOLIDWORKS\FloXpress\bin\ffmpeg.exe'

# 相机: 侧视抬高, 两只机械臂与整张球台入画(侦察期四组机位比较后定型)
CAM_EYE = [3.9, 0.0, 2.45]
CAM_TARGET = [0.0, 0.0, 0.35]
CAM_FOV = 47.0

BAR_TOP, BAR_BOTTOM = 62, 48
BG = (26, 26, 31)
FG = (238, 238, 242)
DIM = (150, 150, 160)
ACCENT = (255, 138, 76)
GOOD = (110, 210, 140)
WARN = (240, 196, 90)

# outcome 词表 -> 中文短标签(V5 词表 = OUTCOME_KEYS 的 8 键 + 裁判事件 + 挥拍失败)
OUTCOME_CN = {
    'missed_far_from_traj': '击球点远离预测轨迹',
    'missed_insufficient_time': '来不及挥拍',
    'missed': '挥空未触球',
    'hit_but_net': '触网',
    'hit_but_out': '出界',
    'hit_but_land_self': '落己方台面',
    'hit_but_no_land': '未落台',
    'hit_and_land_opponent': '落对方台面',
    'double_bounce': '己方二跳',
    'no_return': '未回击',
    'volley': '违例截击',
    'truncated': '超过回合上限',
}

FAR_KEY = 'missed_far_from_traj'


def _font(size, bold=False):
    """中文字体; 找不到就退到 PIL 内置位图字体(英文可读, 中文会缺字)。"""
    names = (['msyhbd.ttc', 'msyh.ttc', 'simhei.ttf'] if bold
             else ['msyh.ttc', 'simhei.ttf'])
    for n in names:
        try:
            return ImageFont.truetype(os.path.join(r'C:\Windows\Fonts', n), size)
        except OSError:
            continue
    return ImageFont.load_default()


class Recorder:
    """一侧: env + 权重, 逐物理步取帧。"""

    def __init__(self, label, sub, model_path, vn_path, width, height, stride,
                 seed=0, deterministic=False):
        self.label, self.sub = label, sub
        self.deterministic = deterministic
        self.width, self.height, self.stride = width, height, stride
        opp = SnapshotPolicy(MODEL_4B, VECNORM_4B, vn_dim=BALL_DIM, name='4B')
        self.vec = setup_vecnormalize(
            DummyVecEnv([lambda: make_env(seed=seed, opponent_policy=opp,
                                          launch_config=CFG)()]),
            resume_vecnorm=vn_path)
        self.vec.training = False
        self.raw = self.vec.venv.envs[0].env
        self.cid = self.raw.physics_client_id
        self.model = SAC.load(model_path, env=self.vec, device='cpu',
                              custom_objects={'policy_class': ZeroGatedSACPolicy})

        self.frames = []
        self._tick = 0
        self._n_far = 0        # 回合终局 = missed_far_from_traj 的集数
        self._n_win = 0        # 训练方赢下的集数
        self._steps_sum = 0    # 各集训练方决策步数之和(= 挥拍次数)

        # 逐物理步钩子: 基类 _sim_step 是全环境唯一 p.stepSimulation 入口, 但
        # _emit_snapshot 在球被移除后提前 return 会漏帧, 故直接包实例方法。
        # 实例属性遮蔽类方法, 闭包不再收到 self, 故签名无参。
        orig = self.raw._sim_step

        def hooked():
            orig()
            self._tick += 1
            if self._tick % self.stride == 0:
                self.frames.append(self._grab())

        self.raw._sim_step = hooked

    # ---------------------------------------------------------------- 取帧
    def _grab(self):
        vm = p.computeViewMatrix(CAM_EYE, CAM_TARGET, [0, 0, 1])
        pm = p.computeProjectionMatrixFOV(CAM_FOV, self.width / self.height,
                                          0.05, 30.0)
        _, _, rgb, _, _ = p.getCameraImage(
            self.width, self.height, vm, pm, physicsClientId=self.cid)
        return np.reshape(rgb, (self.height, self.width, 4))[:, :, :3].astype(np.uint8)

    # ---------------------------------------------------------------- 回合
    def play_episode(self, first=False, seed=None):
        """跑完一集, 返回 (outcome, 训练方是否获胜)。"""
        self.frames = []
        self._tick = 0
        if first:
            seed_vec_env(self.vec, seed)
        obs = self.vec.reset()
        outcome, winner, n_steps = None, None, 0
        for _ in range(80):                      # 安全上限, 正常远小于此
            action, _ = self.model.predict(obs,
                                           deterministic=self.deterministic)
            obs, _, dones, infos = self.vec.step(action)
            n_steps += 1
            info = infos[0]
            if info.get('outcome'):
                outcome = info['outcome']
            if info.get('winner'):
                winner = info['winner']
            if bool(dones[0]):
                break
        won = bool(winner == self.raw.TRAINED_SIDE)
        self._n_far += (outcome == FAR_KEY)
        self._n_win += won
        self._steps_sum += n_steps
        return outcome, won

    def rates(self, n_eps):
        n = max(n_eps, 1)
        return self._n_far / n, self._n_win / n, self._steps_sum / n

    def close(self):
        self.vec.close()


# ---------------------------------------------------------------- HUD
def _bar_top(width, a, b, ep, n_eps):
    bar = Image.new('RGB', (width, BAR_TOP), BG)
    d = ImageDraw.Draw(bar)
    half = width // 2
    d.line([(half, 8), (half, BAR_TOP - 8)], fill=(70, 70, 78), width=1)
    for x0, side in ((16, a), (half + 16, b)):
        d.text((x0, 10), side.label, font=_font(21, bold=True), fill=FG)
        d.text((x0, 36), f'回合 {ep}/{n_eps}   {side.sub}',
               font=_font(14), fill=DIM)
    return np.asarray(bar)


def _bar_bottom(width, a, b, seen):
    """seen = 已完成回合数(分母取实时值, 免得中途被未跑的回合稀释)。"""
    bar = Image.new('RGB', (width, BAR_BOTTOM), BG)
    d = ImageDraw.Draw(bar)
    half = width // 2
    d.line([(half, 8), (half, BAR_BOTTOM - 8)], fill=(70, 70, 78), width=1)
    for x0, side in ((16, a), (half + 16, b)):
        far, win, rally = side.rates(seen)
        d.text((x0, 14), '击球点远离轨迹', font=_font(14), fill=DIM)
        d.text((x0 + 112, 12), f'{far:.0%}', font=_font(19, bold=True),
               fill=ACCENT if far > 0.75 else FG)
        d.text((x0 + 176, 14), '胜率', font=_font(14), fill=DIM)
        d.text((x0 + 212, 12), f'{win:.0%}', font=_font(19, bold=True),
               fill=GOOD if win >= 0.15 else FG)
        d.text((x0 + 280, 14), '平均挥拍次数', font=_font(14), fill=DIM)
        d.text((x0 + 380, 12), f'{rally:.1f} 次', font=_font(19, bold=True),
               fill=FG)
    return np.asarray(bar)


def _outcome_card(w, h, outcome, won):
    """冻结侧的画面覆盖卡: 本回合已结束 + 终局标签。"""
    card = Image.new('RGBA', (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(card)
    d.rectangle([0, 0, w, h], fill=(12, 12, 16, 120))
    label = OUTCOME_CN.get(outcome, outcome or '回合结束')
    d.rectangle([40, h // 2 - 46, w - 40, h // 2 + 46], fill=(18, 18, 22, 225))
    d.text((w // 2, h // 2 - 20), '本回合结束', font=_font(15), fill=DIM,
           anchor='mm')
    d.text((w // 2, h // 2 + 12), label, font=_font(22, bold=True),
           fill=GOOD if won else ACCENT, anchor='mm')
    return card


# ---------------------------------------------------------------- 片头图表
def intro_frame(width, height, run_dir, a_far, out_png):
    """训练曲线页: 退化曲线 + 门幅/熵。返回 (height, width, 3) uint8。"""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from tensorboard.backend.event_processing import event_accumulator

    files = glob.glob(os.path.join(run_dir, 'SAC_*', 'events.*'))
    if not files:
        raise SystemExit(f'{run_dir} 下找不到 TensorBoard 事件文件')
    ea = event_accumulator.EventAccumulator(files[0],
                                            size_guidance={'scalars': 0})
    ea.Reload()

    def series(tag):
        if tag not in ea.Tags()['scalars']:
            raise SystemExit(f'事件文件里没有标量 {tag!r}; 该 run 的日志格式可能已变')
        rows = ea.Scalars(tag)
        return np.array([r.step for r in rows]), np.array([r.value for r in rows])

    plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei']
    plt.rcParams['axes.unicode_minus'] = False
    fig, axes = plt.subplots(1, 2, figsize=(width / 100, height / 100), dpi=100)
    fig.patch.set_facecolor('#1a1a1f')

    # 横轴单位是 10³ 步, 故 50k 处的位置是 50, 不是 50000
    for ax in axes:
        ax.set_facecolor('#1a1a1f')
        for s in ax.spines.values():
            s.set_color('#4a4a52')
        ax.tick_params(colors='#c8c8d0', labelsize=8.5)
        ax.grid(alpha=0.16)
        ax.axvline(50, color='#ff8a4c', ls=':', lw=1.1)

    ax = axes[0]
    st, v = series('outcome/missed_far_from_traj')
    ax.plot(st / 1e3, v, color='#ff8a4c', lw=1.6, label='击球点远离轨迹')
    st2, v2 = series('outcome/missed')
    ax.plot(st2 / 1e3, v2, color='#8ab4f8', lw=1.4, label='挥空未触球')
    ax.axhline(a_far, color='#ff8a4c', ls='--', lw=1.2, alpha=0.85)
    ax.text(1.0, a_far + 0.03, f'热启动基线 {a_far:.2f}', color='#ff8a4c',
            fontsize=8.5)
    ax.text(51.5, 0.30, '50k 录像点', color='#ff8a4c', fontsize=8.5)
    ax.set_xlabel('训练步数 (×10³)', color='#c8c8d0', fontsize=9)
    ax.set_ylabel('回合终局占比', color='#c8c8d0', fontsize=9)
    ax.set_title('退化: 瞄准能力持续丢失', color='#e8e8f0', fontsize=10.5)
    ax.set_ylim(0, 1.12)
    ax.legend(facecolor='#22222a', edgecolor='none', labelcolor='#e8e8f0',
              fontsize=8.5, loc='upper right')

    ax = axes[1]
    st, v = series('gate/actor/w_rel')
    ax.plot(st / 1e3, v, color='#6ed28c', lw=1.6, label='门幅 w_rel')
    st2, v2 = series('train/ent_coef')
    ax.plot(st2 / 1e3, v2, color='#f0c45a', lw=1.6, label='熵系数 α')
    ax.set_xlabel('训练步数 (×10³)', color='#c8c8d0', fontsize=9)
    ax.set_title('零门已打开, 熵在塌缩', color='#e8e8f0', fontsize=10.5)
    ax.legend(facecolor='#22222a', edgecolor='none', labelcolor='#e8e8f0',
              fontsize=8.5)

    fig.tight_layout(pad=1.1)
    fig.savefig(out_png, dpi=100, facecolor=fig.get_facecolor())
    plt.close(fig)
    return np.asarray(Image.open(out_png).convert('RGB'))


# ---------------------------------------------------------------- 编码
def open_ffmpeg(ffmpeg, out_path, width, height, fps):
    if not os.path.isfile(ffmpeg):
        raise SystemExit(
            f'找不到 ffmpeg: {ffmpeg}\n'
            f'本机无系统 ffmpeg, 默认指向 Solidworks 附带的 4.2.2 build。\n'
            f'请用 --ffmpeg 指定可用的 ffmpeg.exe; 若确实没有, 可加 --keep-frames '
            f'只落 PNG 序列, 事后再合帧。')
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    cmd = [ffmpeg, '-hide_banner', '-loglevel', 'error',
           '-f', 'rawvideo', '-pix_fmt', 'rgb24',
           '-s', f'{width}x{height}', '-r', str(fps), '-i', 'pipe:0',
           '-an', '-c:v', 'mpeg4', '-q:v', '2', '-pix_fmt', 'yuv420p',
           '-y', out_path]
    return subprocess.Popen(cmd, stdin=subprocess.PIPE)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--a-model', default=os.path.join(
        ROOT, 'runs/v5_warmstart_p3/warmstart_model.zip'))
    ap.add_argument('--a-vn', default=os.path.join(
        ROOT, 'runs/v5_warmstart_p3/vec_normalize.pkl'))
    ap.add_argument('--a-label', default='热启动 0 步')
    ap.add_argument('--b-model', default=os.path.join(
        ROOT, 'runs/v5_selfplay_20260912_s0_pre_p3/ckpts/v5_50000_steps.zip'))
    ap.add_argument('--b-vn', default=os.path.join(
        ROOT, 'runs/v5_selfplay_20260912_s0_pre_p3/ckpts/v5_vecnormalize_50000_steps.pkl'))
    ap.add_argument('--b-label', default='s0 @ 50k 步')
    ap.add_argument('--run-dir', default=os.path.join(
        ROOT, 'runs/v5_selfplay_20260912_s0_pre_p3'))
    ap.add_argument('--eps', type=int, default=8)
    ap.add_argument('--seed', type=int, default=1234)
    ap.add_argument('--stride', type=int, default=4)
    ap.add_argument('--fps', type=int, default=30)
    ap.add_argument('--width', type=int, default=640)
    ap.add_argument('--height', type=int, default=360)
    ap.add_argument('--intro-sec', type=float, default=6.0)
    ap.add_argument('--out', default=os.path.join(
        ROOT, 'runs/v5_selfplay_20260912_s0_pre_p3/replay/warmstart_vs_s0_50k.mp4'))
    ap.add_argument('--ffmpeg', default=DEFAULT_FFMPEG)
    ap.add_argument('--deterministic', action='store_true',
                    help='动作取确定性均值。默认关 = 随机采样, 与训练 rollout 同条件, '
                         '复盘训练时应用默认')
    ap.add_argument('--keep-frames', action='store_true',
                    help='额外把合成帧落成 PNG 序列(抽帧目检用)')
    args = ap.parse_args()

    for p_ in (args.a_model, args.a_vn, args.b_model, args.b_vn):
        if not os.path.isfile(p_):
            raise SystemExit(f'权重/归一化文件不存在: {p_}')

    W, H = args.width * 2, args.height + BAR_TOP + BAR_BOTTOM
    a = Recorder(args.a_label, '热启动', args.a_model, args.a_vn,
                 args.width, args.height, args.stride, seed=0,
                 deterministic=args.deterministic)
    b = Recorder(args.b_label, 's0 50k', args.b_model, args.b_vn,
                 args.width, args.height, args.stride, seed=0,
                 deterministic=args.deterministic)

    proc = open_ffmpeg(args.ffmpeg, args.out, W, H, args.fps)
    frames_dir = os.path.join(os.path.dirname(os.path.abspath(args.out)), 'frames')
    if args.keep_frames:
        os.makedirs(frames_dir, exist_ok=True)
    n_written = 0

    def emit(frame):
        nonlocal n_written
        proc.stdin.write(np.ascontiguousarray(frame, dtype=np.uint8).tobytes())
        if args.keep_frames and n_written % 30 == 0:
            Image.fromarray(frame).save(
                os.path.join(frames_dir, f'f{n_written:05d}.png'))
        n_written += 1

    # ---------- 片头 ----------
    a_far_probe = 0.433        # 本次对照探针实测(随机采样, n=30); 见对话记录
    intro = intro_frame(W, H, args.run_dir, a_far_probe,
                        os.path.join(os.path.dirname(os.path.abspath(args.out)),
                                     'intro.png'))
    for _ in range(int(args.intro_sec * args.fps)):
        emit(intro)
    print(f'[intro] {int(args.intro_sec * args.fps)} 帧')

    # ---------- 主体: 逐回合交替录制 ----------
    print(f'[replay] {args.eps} 回合 × 2 侧, 画面 {W}x{H} @ {args.fps}fps')
    rows = []
    for k in range(1, args.eps + 1):
        res = {}
        for side, tag in ((a, 'A'), (b, 'B')):
            outcome, winner = side.play_episode(first=(k == 1), seed=args.seed)
            res[tag] = (outcome, winner)
        top = _bar_top(W, a, b, k, args.eps)
        bot = _bar_bottom(W, a, b, k)
        n = max(len(a.frames), len(b.frames))
        card_a = _outcome_card(args.width, args.height, *res['A']) if len(a.frames) < n else None
        card_b = _outcome_card(args.width, args.height, *res['B']) if len(b.frames) < n else None
        for i in range(n):
            fa = a.frames[min(i, len(a.frames) - 1)]
            fb = b.frames[min(i, len(b.frames) - 1)]
            if i >= len(a.frames) and card_a is not None:
                fa = _blend(fa, card_a)
            if i >= len(b.frames) and card_b is not None:
                fb = _blend(fb, card_b)
            emit(np.vstack([top, np.hstack([fa, fb]), bot]))
        rows.append((k, len(a.frames), res['A'][0], res['A'][1],
                     len(b.frames), res['B'][0], res['B'][1]))
        print(f'  [回合 {k}/{args.eps}] A {len(a.frames):4d}帧 {res["A"][0]}  '
              f'| B {len(b.frames):4d}帧 {res["B"][0]}', end='\r')

    proc.stdin.close()
    rc = proc.wait()
    print()
    a.close()
    b.close()

    # ---------- 代表性自检表 ----------
    print('\n回合  A侧帧数  A终局                     A胜  B侧帧数  B终局                     B胜')
    for k, na, oa, wa, nb, ob, wb in rows:
        print(f'{k:>3}  {na:>7}  {str(oa):<24} {"Y" if wa else "n":>3}  '
              f'{nb:>7}  {str(ob):<24} {"Y" if wb else "n":>3}')
    far_a, win_a, rally_a = a.rates(args.eps)
    far_b, win_b, rally_b = b.rates(args.eps)
    print(f'\n汇总  A(热启动): 远离轨迹 {far_a:.0%}  胜率 {win_a:.0%}  平均挥拍 {rally_a:.2f} 次')
    print(f'汇总  B(s0 50k): 远离轨迹 {far_b:.0%}  胜率 {win_b:.0%}  平均挥拍 {rally_b:.2f} 次')
    print(f'\n视频 {n_written} 帧 / {n_written / args.fps:.1f}s  rc={rc}  -> {args.out}')
    if rc != 0:
        raise SystemExit(f'ffmpeg 退出码 {rc}')
    print(f'REPLAY_DONE {args.out}')


def _blend(frame, card_rgba):
    base = Image.fromarray(frame).convert('RGBA')
    base.alpha_composite(card_rgba)
    return np.asarray(base.convert('RGB'))


if __name__ == '__main__':
    main()

# -*- coding: utf-8 -*-
"""场景插图生成器: PyBullet 离屏截图打底 + matplotlib 矢量标注叠加(期刊风格)。

产出 docs/scene_figs/ 下 PNG(300dpi) + PDF(底图栅格化、标注层矢量), 供报告
插入的"场景绘制/方法论说明"类插图。与 q*_figs 数据图共用 figstyle 色板与字号。

子命令(每图独立子进程运行, 严禁同进程混用 V1/V2 两套 src 包):
  .venv311/Scripts/python.exe tools/gen_scene_figs.py --fig serve      # 报告三 发球全流程侧视
  ... --fig anatomy    # 报告二 机械臂模型解剖(关节轴/TCP/滑轨标注)
  ... --fig swing      # 报告五 四段式执行场景帧带(approach/swing/follow/observe)
  ... --fig rally      # 报告五 双臂自对弈多拍回合全景(逐拍弧线+拍序标注)
  ... --fig curriculum # 报告五 课程扩容俯视图(发球分布逐级外扩+目标区)
  ... --fig hero       # 报告五 决策-执行分离场景总纲图
  ... --fig all        # 依次以上全部(内部逐图子进程重入)
"""
import os
import sys
import argparse

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
ARCH = os.path.join(ROOT, 'archives', 'arch_v1_single_arm')
OUT = os.path.join(ROOT, 'docs', 'scene_figs')

import numpy as np  # noqa: E402
import matplotlib  # noqa: E402
matplotlib.use('Agg')
import matplotlib.font_manager as _fm  # noqa: E402

for _f in ('Microsoft YaHei', 'SimHei', 'Noto Sans CJK SC'):
    if any(_f.lower() in f.name.lower() for f in _fm.fontManager.ttflist):
        matplotlib.rcParams['font.sans-serif'] = [_f, 'DejaVu Sans']
        break
matplotlib.rcParams['axes.unicode_minus'] = False

sys.path.insert(0, HERE)
import figstyle  # noqa: E402

figstyle.apply()
plt = matplotlib.pyplot
import matplotlib.patheffects as pe  # noqa: E402

BLUE, GREEN, ORANGE = figstyle.BLUE, figstyle.GREEN, figstyle.ORANGE
RED = figstyle.RED
INK = '#2B2B2B'          # 标注墨色
LEAD = '#5A5A5A'         # 引线
# 轨迹语义色: 蓝=来球(发球机→本方), 绿=击出(本方→对方), 红=接触/关键事件
TRAJ_IN, TRAJ_OUT, CONTACT = BLUE, GREEN, RED


# ---------------------------------------------------------------------------
# 通用: 截图(超采样抗锯齿) + 世界→像素投影 + 标注工具箱
# ---------------------------------------------------------------------------

def render(cid, eye, tgt, fov, w, h, up=(0, 0, 1), ss=2, near=0.05, far=40):
    """离屏截图, ss 倍超采样后 LANCZOS 缩回目标尺寸(替代硬件 AA)。"""
    import pybullet as p
    from PIL import Image
    view = p.computeViewMatrix(list(eye), list(tgt), list(up), physicsClientId=cid)
    proj = p.computeProjectionMatrixFOV(fov, w / h, near, far, physicsClientId=cid)
    W, H = int(w * ss), int(h * ss)
    _, _, img, _, _ = p.getCameraImage(W, H, viewMatrix=view,
                                       projectionMatrix=proj,
                                       physicsClientId=cid)
    arr = np.asarray(img, dtype=np.uint8).reshape(H, W, 4)[:, :, :3]
    im = Image.fromarray(arr.copy()).resize((w, h), Image.LANCZOS)
    return im, view, proj


def projector(view, proj, w, h):
    """世界坐标 → 最终像素坐标闭包(OpenGL 列主序矩阵需转置)。"""
    M = np.array(proj).reshape(4, 4).T @ np.array(view).reshape(4, 4).T

    def P(pt):
        v = M @ np.array([pt[0], pt[1], pt[2], 1.0])
        ndc = v[:3] / v[3]
        return ((ndc[0] + 1) / 2 * w, (1 - (ndc[1] + 1) / 2) * h)

    return P


def open_canvas(img, w_in):
    """以截图为底建立满幅画布(轴系=像素坐标, y 向下)。"""
    h_in = w_in * img.height / img.width
    fig = plt.figure(figsize=(w_in, h_in))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.imshow(np.asarray(img))
    ax.set_xlim(0, img.width)
    ax.set_ylim(img.height, 0)
    ax.axis('off')
    return fig, ax


def _halo(effect=True, lw=2.6):
    return [pe.withStroke(linewidth=lw, foreground='white')] if effect else None


def callout(ax, xy, text, dxy=(10, 8), color=INK, fs=7.2, dot=4.0, bold=False):
    """锚点空心圆点 + 引线 + 白晕文字(场景图上保持可读)。"""
    x, y = xy
    ax.plot([x], [y], 'o', ms=dot, mfc='none', mec=color, mew=1.1, zorder=6)
    ax.annotate(text, (x, y), xytext=dxy, textcoords='offset points',
                fontsize=fs, color=color, zorder=6,
                ha='left' if dxy[0] >= 0 else 'right',
                va='center', fontweight='bold' if bold else 'normal',
                path_effects=_halo(),
                arrowprops=dict(arrowstyle='-', color=color, lw=0.6,
                                shrinkA=0, shrinkB=2))


def label_text(ax, xy, text, color=INK, fs=7.2, bold=False, ha='left'):
    ax.text(xy[0], xy[1], text, fontsize=fs, color=color, ha=ha, va='center',
            zorder=6, fontweight='bold' if bold else 'normal',
            path_effects=_halo())


def corner_tag(ax, img_wh, title, sub=None, loc='bl', edge=LEAD):
    """面板角落圆角标牌: 段名(粗) + 时长(灰)。画布为像素系(y=0 在顶部)。"""
    W, H = img_wh
    m = 0.016 * W
    x = m if 'l' in loc else W - m
    y = m if 't' in loc else H - m          # 反转轴: y 小 = 屏幕上方
    ha = 'left' if 'l' in loc else 'right'
    va = 'top' if 't' in loc else 'bottom'
    s = title if not sub else title + '\n' + sub
    ax.text(x, y, s, fontsize=7.6, color=INK, ha=ha, va=va, zorder=6,
            fontweight='bold', linespacing=1.45,
            bbox=dict(boxstyle='round,pad=0.42', fc='white', ec=edge,
                      lw=0.7, alpha=0.92))


def panel_tag(ax, xy, tag):
    ax.text(xy[0], xy[1], tag, fontsize=9.5, fontweight='bold', color=INK,
            ha='left', va='top', zorder=6, path_effects=_halo(3.0))


def save_pair(fig, stem, caption=None):
    os.makedirs(OUT, exist_ok=True)
    png = os.path.join(OUT, stem + '.png')
    fig.savefig(png, dpi=300, facecolor='white')
    fig.savefig(os.path.join(OUT, stem + '.pdf'), facecolor='white')
    plt.close(fig)
    print('saved', png)
    if caption:
        cap = os.path.join(OUT, 'fig_captions.md')
        with open(cap, 'a', encoding='utf-8') as f:
            f.write(caption + '\n\n')


def draw_polyline(ax, P, pts, color, lw=1.6, ls='-', alpha=1.0, dot_every=0,
                  arrow=False):
    """世界坐标点列投影像素后连线(可选隔点空心小珠/末端方向箭头)。"""
    px = np.array([P(pt) for pt in pts])
    ax.plot(px[:, 0], px[:, 1], ls, color=color, lw=lw, alpha=alpha,
            solid_capstyle='round', zorder=5)
    if dot_every:
        d = px[::dot_every]
        ax.plot(d[:, 0], d[:, 1], 'o', ms=lw * 0.9, mfc=color, mec='none',
                alpha=alpha, zorder=5)
    if arrow and len(px) >= 3:
        p0, p1 = px[-2], px[-1]
        d = p1 - p0
        n = np.linalg.norm(d)
        if n > 1e-6:
            d = d / n * min(16.0, n)
            ax.annotate('', tuple(p1), xytext=tuple(p1 - d),
                        arrowprops=dict(arrowstyle='-|>', color=color,
                                        lw=lw, mutation_scale=13,
                                        linestyle=ls), zorder=6)


# ---------------------------------------------------------------------------
# 图 D 报告三: 发球全流程侧视(轨迹束 + 单条标注)
# ---------------------------------------------------------------------------

def fig_serve():
    sys.path.insert(0, ROOT)
    os.chdir(ROOT)
    import pybullet as p
    from src.v2.env import GoogleV1Env
    from src.v2.ball import sample_serve, step_aero, TABLE_TOP_Z

    env = GoogleV1Env(render=False, with_robot=True, dist='baseline',
                      shape='gauss', latency=False, randomize=False)
    cid = env.cid
    dt = env.physics_dt
    # 台面接触判阈: 球心最低=台面+球半径(0.78), 用 0.76 判穿越永不成立
    THR = TABLE_TOP_Z + 0.022
    env.reset(seed=11)
    ls = p.getLinkState(env.robot_id, env._paddle_link_idx, physicsClientId=cid)
    paddle_pos = np.asarray(ls[0], dtype=float)

    np.random.seed(9)

    def integrate(stop_at_paddle, shape='gauss'):
        start, vel = sample_serve(env._dist, shape=shape)
        bid = env._spawn_ball(start, vel)   # _spawn_ball 内部处理台面高度(同
        # gen_serve_traj_render 口径, 勿二次加 TABLE_TOP_Z)
        pts, prev_z, bounced, peak = [], None, False, False
        for _ in range(int(3.0 / dt)):
            step_aero(p, [bid], cid=cid)
            p.stepSimulation(physicsClientId=cid)
            pos, _ = p.getBasePositionAndOrientation(bid, physicsClientId=cid)
            z = float(pos[2])
            pts.append(np.asarray(pos, dtype=float))
            if not bounced:
                if prev_z is not None and prev_z > THR and z <= THR:
                    bounced = True
            elif prev_z is not None and z < prev_z and z > THR:
                peak = True
                if not stop_at_paddle:
                    break
            if stop_at_paddle and pos[1] <= paddle_pos[1]:
                break
            prev_z = z
        p.removeBody(bid, physicsClientId=cid)
        return np.array(pts)

    # 轨迹束(灰) + 主轨迹(蓝, 画到拍面); 只收"合法发球": 首触在本侧台内、
    # 过网、末点在拍面平面(防撞网回弹/下坠出画的脏轨迹入画)
    TW2, TL2 = 0.7625, 1.37

    def legal(t):
        if len(t) < 120:
            return False
        low = np.where(t[:, 2] <= THR)[0]
        if not len(low):
            return False
        i = low[0]
        if not (abs(t[i][0]) <= TW2 and 0 <= t[i][1] <= TL2):
            return False
        crossed = np.any(t[:, 1] < 0)
        return crossed and t[-1][1] <= paddle_pos[1] + 0.05

    bundle = []
    for _ in range(60):
        if len(bundle) >= 10:
            break
        t = integrate(stop_at_paddle=False, shape='uniform')
        low = np.where(t[:, 2] <= THR)[0]
        if len(low) and abs(t[low[0]][0]) <= TW2 and 0 <= t[low[0]][1] <= TL2:
            bundle.append(t)
    best = None
    for _ in range(30):
        t = integrate(stop_at_paddle=True)
        if legal(t):
            best = t
            break
    if best is None:
        best = integrate(stop_at_paddle=True)
    main = best

    # 关键点: 首触(穿台面) / 过网(y 变号) / 到位(末点)
    hit_i = next(i for i in range(1, len(main))
                 if main[i - 1][2] > THR and main[i][2] <= THR)
    net_i = next(i for i in range(1, len(main))
                 if main[i - 1][1] > 0 >= main[i][1])
    touch = main[hit_i]
    netp = main[net_i]

    W, H = 1920, 900
    im, view, proj = render(cid, [5.35, 0.0, 2.05], [0.0, -0.05, 0.76], 35, W, H)
    P = projector(view, proj, W, H)

    fig, ax = open_canvas(im, figstyle.FULL_W)
    for t in bundle:
        draw_polyline(ax, P, t, '#8A8A8A', lw=1.25, alpha=0.55, dot_every=11)
    draw_polyline(ax, P, main, TRAJ_IN, lw=2.2, dot_every=9)

    callout(ax, P(main[0]), '抛球机出口\n(基线分布采样)', dxy=(16, 2),
            color=INK, bold=True)
    callout(ax, P(touch + [0, 0, 0.01]), '首触本侧台面\n(恢复系数 e≈0.84 弹起)',
            dxy=(20, 42), color=CONTACT, bold=True)
    callout(ax, P(netp + [0, 0, 0.05]), '过网', dxy=(6, -32), color=INK)
    callout(ax, P(paddle_pos + [0, 0, 0.02]), '到达拍面平面\n(来球到位)',
            dxy=(-12, 30), color=ORANGE, bold=True)
    label_text(ax, (W * 0.47, 40), '基线档轨迹束 n=10(灰)', color='#8A8A8A',
               fs=6.8, ha='center')
    corner_tag(ax, (W, H), '发球全流程', '积分含风阻与台面碰撞 · 侧视 y–z')
    save_pair(fig, 'scene_serve_flow',
              '- **scene_serve_flow** 报告三 §3.4/§5.3 发球全流程侧视:'
              '轨迹束(灰)为基线档 n=10 采样, 主轨迹(蓝)标注抛球机出口、首触台面、'
              '过网、到达拍面平面四个关键事件。底图 PyBullet 离屏渲染, 标注矢量层。')
    p.disconnect(cid)


# ---------------------------------------------------------------------------
# 图 C 报告二: 机械臂模型解剖(关节轴/滑轨方向/TCP 三轴)
# ---------------------------------------------------------------------------

def fig_anatomy():
    os.makedirs(OUT, exist_ok=True)
    import re
    import pybullet as p
    urdf = os.path.join(ARCH, 'urdf', 'combined_robot_paddle', 'urdf',
                        'combined_robot_paddle_fidelity.urdf')
    cid = p.connect(p.DIRECT)
    p.setGravity(0, 0, -9.81, physicsClientId=cid)
    body = p.loadURDF(urdf, basePosition=[0, 0, 1.02], useFixedBase=True,
                      flags=p.URDF_USE_INERTIA_FROM_FILE, physicsClientId=cid)

    names = {}
    for j in range(p.getNumJoints(body, physicsClientId=cid)):
        info = p.getJointInfo(body, j, physicsClientId=cid)
        names[info[0]] = info[12].decode('utf-8')
    for vs in p.getVisualShapeData(body, physicsClientId=cid):
        nm = names.get(vs[1], '')
        if any(k in nm for k in ('rail', 'slider', 'base')):
            col = (0.55, 0.60, 0.66, 1)
        elif any(k in nm for k in ('paddle', 'handle', 'rubber', 'face')):
            col = (0.72, 0.20, 0.11, 1)
        else:
            col = (0.76, 0.79, 0.83, 1)
        p.changeVisualShape(body, vs[1], -1, rgbaColor=col, physicsClientId=cid)

    # 取景: 以臂链(不含长滑轨)包围盒定中心, 滑轨只作背景延伸
    arm_idx = [ln for ln, nm in names.items()
               if any(k in nm for k in ('link', 'platform', 'face', 'handle',
                                        'rubber', 'ee'))]
    lo, hi = np.array([1e9] * 3), np.array([-1e9] * 3)
    for ln in arm_idx:
        a, b = p.getAABB(body, ln, physicsClientId=cid)
        lo, hi = np.minimum(lo, a), np.maximum(hi, b)
    ctr = (lo + hi) / 2 + np.array([0.0, 0.0, 0.02])
    ext = float(np.max(hi - lo))
    eye = ctr + np.array([1.9, -2.1, 1.05]) / np.linalg.norm(
        [1.9, -2.1, 1.05]) * ext * 1.78
    W, H = 1680, 1190
    im, view, proj = render(cid, eye.tolist(), ctr.tolist(), 46, W, H)
    P = projector(view, proj, W, H)

    fig, ax = open_canvas(im, figstyle.FULL_W)

    def link_pos(j):
        return np.asarray(p.getLinkState(body, j, physicsClientId=cid)[0])

    def world_axis(j):
        info = p.getJointInfo(body, j, physicsClientId=cid)
        axis_l = np.asarray(info[13], dtype=float)
        quat = p.getLinkState(body, j, physicsClientId=cid)[1]
        R = np.array(p.getMatrixFromQuaternion(quat)).reshape(3, 3)
        return R @ axis_l

    marks = []
    for j in range(p.getNumJoints(body, physicsClientId=cid)):
        info = p.getJointInfo(body, j, physicsClientId=cid)
        jname, lname = info[1].decode(), info[12].decode()
        jtype = info[2]
        pos = link_pos(j)
        if jtype == p.JOINT_REVOLUTE:
            a = world_axis(j)
            pa, pb_ = pos - 0.13 * a, pos + 0.13 * a
            x0, y0 = P(pa)
            x1, y1 = P(pb_)
            ax.plot([x0, x1], [y0, y1], color=INK, lw=1.6, alpha=0.9, zorder=5)
            for xx, yy in ((x0, y0), (x1, y1)):
                ax.plot([xx], [yy], 'o', ms=3.0, mfc=INK, mec='none', zorder=5)
            if re.match(r'joint\d+$', jname):
                marks.append([jname.upper(), P(pos)])
        elif jtype == p.JOINT_PRISMATIC:
            a = world_axis(j)
            lab = '滑轨 x(左右)' if 'x' in lname else '滑轨 y(前后)'
            if 'x' in lname:
                c0 = pos
            else:
                c0 = pos + 0.42 * a        # y 轨箭头沿轴错开, 避免与 x 轨重叠
            pa, pb_ = c0 - 0.26 * a, c0 + 0.26 * a
            x0, y0 = P(pa)
            x1, y1 = P(pb_)
            ax.annotate('', (x1, y1), xytext=(x0, y0),
                        arrowprops=dict(arrowstyle='-|>', color=ORANGE,
                                        lw=1.8, mutation_scale=14), zorder=5)
            marks.append([lab, P(c0 - np.array([0, 0, 0.09]))])
        elif lname == 'face_link':
            marks.append(['拍面 TCP', P(pos)])
            # TCP 三轴(旋转红绿蓝惯例)
            quat = p.getLinkState(body, j, physicsClientId=cid)[1]
            R = np.array(p.getMatrixFromQuaternion(quat)).reshape(3, 3)
            for k, c in zip(range(3), ('#C62828', '#2E7D32', '#1565C0')):
                a = pos + 0.17 * R[:, k]
                x0, y0 = P(pos)
                x1, y1 = P(a)
                ax.annotate('', (x1, y1), xytext=(x0, y0),
                            arrowprops=dict(arrowstyle='-|>', color=c, lw=1.7,
                                            mutation_scale=12), zorder=6)

    # 边缘标签布局: 按像素 x 分左/右两栏, 栏内围绕簇中心纵向扇形均布
    # (锚点聚集时引线短且不交叉), 并钳位在画布内
    xs = [px for _, (px, _) in marks]
    med_x = float(np.median(xs))
    for side in (0, 1):
        grp = sorted([m for m in marks
                      if (m[1][0] <= med_x) == (side == 0)],
                     key=lambda m: m[1][1])
        n = len(grp)
        if not n:
            continue
        cy = float(np.mean([py for _, (px, py) in grp]))
        spread = min(190.0, (H - 160) / max(n - 1, 1))
        slots = cy + np.linspace(-(n - 1) / 2 * spread,
                                 (n - 1) / 2 * spread, n)
        slots = np.clip(slots, 70, H - 70)
        for (lab, (px, py)), ty in zip(grp, slots):
            if side == 0:
                tx = max(60, px - 40)
                ha = 'right'
            else:
                tx = min(W - 60, px + 40)
                ha = 'left'
            ax.plot([px], [py], 'o', ms=4.2, mfc='none', mec=INK, mew=1.2,
                    zorder=6)
            ax.annotate(lab, (px, py), xytext=(tx, ty),
                        textcoords='data', fontsize=7.6, color=INK,
                        ha=ha, va='center', fontweight='bold', zorder=6,
                        path_effects=_halo(3.2),
                        arrowprops=dict(arrowstyle='-', color=LEAD, lw=0.7,
                                        shrinkA=2, shrinkB=3))
    label_text(ax, (14, 24), '2 滑轨 + 6 旋转关节 · 并行标定 URDF(惯量取自文件)',
               fs=8.2, bold=True)
    save_pair(fig, 'scene_model_anatomy',
              '- **scene_model_anatomy** 报告二 §3 机械臂模型解剖:'
              '旋转关节以轴线+端点标注, 双滑轨以橙色平移箭头标注, 拍面 TCP 附'
              '本体三轴。底图按标定 URDF 离屏渲染, 关节位姿为 FK 实时投影。')
    p.disconnect(cid)


# ---------------------------------------------------------------------------
# V1 自对弈环境装载(swing / rally / curriculum / hero 共用的独立子进程入口)
# ---------------------------------------------------------------------------

def load_selfplay():
    sys.path.insert(0, ROOT)
    sys.path.insert(0, ARCH)
    os.chdir(ARCH)
    import pybullet as p
    import pybullet_data  # noqa: F401
    from stable_baselines3 import SAC
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
    from src.hitting_env_v4_selfplay import HittingEnvV4SelfPlay
    from src.training.launch_config import LaunchConfig
    from src.config import TABLE_GEOMETRY

    TW, TL = TABLE_GEOMETRY.width, TABLE_GEOMETRY.length
    cfg = LaunchConfig(
        serve_x_range=(-0.48 * TW, 0.48 * TW),
        serve_y_range=(-0.45 * TL, -0.20 * TL),
        return_target_x_range=(-0.50, 0.50),
        return_target_y_range=(0.45, 1.05),
        r_landing_precision_decay=3.5, r_landing_precision_scale=35.0)
    run = os.path.join(ARCH, 'runs', 'sac_stage4b_spread')
    base = HittingEnvV4SelfPlay(render_mode=None, verbose=False, launch_config=cfg)
    venv = DummyVecEnv([lambda: base])
    venv = VecNormalize.load(os.path.join(run, 'vec_normalize.pkl'), venv)
    venv.training = False
    venv.norm_reward = False
    model = SAC.load(os.path.join(run, 'final_model.zip'), env=venv)
    return p, base, venv, model, TABLE_GEOMETRY


def recolor_ball(p, base, cid):
    try:
        p.changeVisualShape(base.ball_id, -1,
                            rgbaColor=[0.98, 0.55, 0.10, 1.0],
                            physicsClientId=cid)
    except Exception:
        pass


def set_ball(p, base, cid, pos, vel=(0, 0, 0)):
    p.resetBasePositionAndOrientation(base.ball_id, list(pos), [0, 0, 0, 1],
                                      physicsClientId=cid)
    p.resetBaseVelocity(base.ball_id, list(vel), [0, 0, 0], physicsClientId=cid)


def set_arm_q(p, ctrl, q, cid):
    for j, ang in zip(ctrl.controllable_joint_indices, q):
        p.resetJointState(ctrl.robot_id, j, ang, physicsClientId=cid)


# ---------------------------------------------------------------------------
# 图 A 报告五: 四段式执行场景帧带(approach/swing/follow/observe 2×2)
# ---------------------------------------------------------------------------

def fig_swing(episodes=4):
    p, base, venv, model, TG = load_selfplay()
    cid = base.physics_client_id
    from src.config import TABLE_GEOMETRY  # noqa: F401

    # ---- 记录: 每物理步球位 + 插值相位边界 ----
    step_ctr = [0]
    ball_hist = []          # (step, pos)
    phases = []             # (name, step0, step1, agent, q0, q1)
    arm_cache = {}

    def get_arm(ag):
        if ag not in arm_cache:
            c = base._get_controller(ag)
            arm_cache[ag] = (c.robot_id,
                             np.asarray(c.controllable_joint_indices),
                             c.red_rubber_link_index, c)
        return arm_cache[ag]

    real_step = p.stepSimulation

    def step_patched(*a, **kw):
        real_step(*a, **kw)
        pos = None
        if base.ball_id is not None:
            try:
                pos, _ = p.getBasePositionAndOrientation(base.ball_id, cid)
                pos = np.asarray(pos, dtype=float)
            except Exception:
                pass
        ball_hist.append((step_ctr[0], pos))
        step_ctr[0] += 1

    p.stepSimulation = step_patched
    orig_interp = base._execute_joint_interp
    call_ctr = [0]
    tgt_rec = []

    def interp_patched(controller, q_start, q_end, num_steps,
                       watch_collision=False, active_agent=None):
        name = ['approach', 'settle', 'swing', 'follow'][call_ctr[0] % 4]
        agent = None
        for ag in ('A', 'B'):
            if get_arm(ag)[0] == controller.robot_id:
                agent = ag
        tgt_rec.clear()
        s0 = step_ctr[0]
        orig_interp(controller, q_start, q_end, num_steps,
                    watch_collision=watch_collision,
                    active_agent=active_agent)
        phases.append((name, s0, step_ctr[0], agent,
                       np.asarray(q_start, float), np.asarray(q_end, float)))
        call_ctr[0] += 1

    base._execute_joint_interp = interp_patched

    def run_ep():
        obs = venv.reset()
        done, steps = False, 0
        ball_hist.clear()
        phases.clear()
        step_ctr[0] = 0
        call_ctr[0] = 0
        while not done:
            act, _ = model.predict(obs, deterministic=True)
            obs, _, done, info = venv.step(act)
            steps += 1
            if steps > 400:
                break
        return steps

    # ---- 选一拍: swing 位移最大的完整三段 ----
    # 每拍插值序列: approach(大程) → settle(到位微调) → swing → follow
    best, best_move = None, -1.0
    for ep in range(episodes):
        run_ep()
        for i in range(1, len(phases) - 1):
            s, f = phases[i], phases[i + 1]
            if s[0] != 'swing' or f[0] != 'follow':
                continue
            a = phases[i - 2] if i >= 2 and phases[i - 2][0] == 'approach' \
                else phases[i - 1]
            move = float(np.linalg.norm(s[5] - s[4]))
            if move > best_move:
                best_move = move
                best = (a, s, f)
        if best:
            break
    if best is None:
        print('ERROR: no complete approach/swing/follow triplet found')
        return
    a_ph, s_ph, f_ph = best
    ag = s_ph[3]
    rid, jidx, pidx, ctrl = get_arm(ag)
    print(f'selected agent={ag} swing_move={best_move:.3f} '
          f'steps a[{a_ph[1]},{a_ph[2]}] s[{s_ph[1]},{s_ph[2]}] '
          f'f[{f_ph[1]},{f_ph[2]}]')

    def tcp_of(q):
        for j, ang in zip(jidx, q):
            p.resetJointState(rid, j, ang, physicsClientId=cid)
        return np.asarray(p.getLinkState(rid, pidx, physicsClientId=cid)[0])

    def ball_at(step_end):
        idx = min(step_end - 1, len(ball_hist) - 1)
        return ball_hist[idx][1]

    def ball_closest(s0, s1):
        bd, bp = 1e9, None
        for i in range(s0, min(s1, len(ball_hist))):
            b = ball_hist[i][1]
            if b is None:
                continue
            pad = np.asarray(p.getLinkState(rid, pidx, physicsClientId=cid)[0])
            d = float(np.linalg.norm(b - pad))
            if d < bd:
                bd, bp = d, b
        return bp

    p_pre = tcp_of(a_ph[5])       # approach 段末 = p_pre
    p_hit = tcp_of(s_ph[5])       # swing 段末 = p
    p_post = tcp_of(f_ph[5])      # follow 段末 = p_post
    b_pre = ball_at(s_ph[1])      # swing 起步 = p_pre 就位时刻的来球
    b_hit = ball_closest(s_ph[1], s_ph[2])
    b_follow = ball_at(f_ph[2])
    # 来球尾迹: 触球前 ~0.35s; 出球轨迹: 触球后至首次落台
    t_hit = s_ph[1] + int(np.argmin(
        [np.linalg.norm((ball_hist[i][1] if ball_hist[i][1] is not None
                         else np.array([9e9] * 3)) - b_hit)
         for i in range(s_ph[1], min(s_ph[2], len(ball_hist)))]))
    inc = [pos for st, pos in ball_hist
           if pos is not None and t_hit - 84 <= st <= t_hit]
    out = [pos for st, pos in ball_hist
           if pos is not None and t_hit < st <= t_hit + 240]
    # 出球段在首次低于台面后截断
    cut = len(out)
    for i in range(1, len(out)):
        if out[i][2] < 0.76 and out[i - 1][2] >= 0.76 and out[i][1] > 0:
            cut = i + 6
            break
    out = out[:cut]

    # ---- 相机: 聚焦击球区, 侧上 3/4(臂在 y<0 侧则从其外侧看) ----
    ctr = (p_pre + p_post) / 2
    sgn = -1.0 if ctr[1] < 0 else 1.0
    eye = ctr + np.array([1.15, sgn * 0.55, 0.72]) * 1.12
    W, H = 1360, 1020
    im0, view, proj = render(cid, eye.tolist(), (ctr + [0, 0, 0.05]).tolist(),
                             42, W, H)
    P = projector(view, proj, W, H)

    def shot_panel(q0, q1, ball, ghost=0.22):
        """起始位形残影 + 末位形实拍, 球固定于 panel 时刻。"""
        set_arm_q(p, ctrl, q0, cid)
        set_ball(p, base, cid, ball)
        im_s = render(cid, eye.tolist(), (ctr + [0, 0, 0.05]).tolist(),
                      42, W, H)[0]
        set_arm_q(p, ctrl, q1, cid)
        im_e = render(cid, eye.tolist(), (ctr + [0, 0, 0.05]).tolist(),
                      42, W, H)[0]
        from PIL import Image
        return Image.blend(im_s, im_e, 1 - ghost), im_e

    # (d) 出球段裁剪到画布内(首末点均在框内), 球放可见段中点
    def clip_canvas(seg, margin=60):
        keep = [pt for pt in seg
                if margin <= P(pt)[0] <= W - margin and margin <= P(pt)[1] <= H - margin]
        return keep

    out_vis = clip_canvas(out)
    b_obs = out_vis[len(out_vis) // 2] if out_vis else b_hit

    panels = [
        ('(a)', 'approach · 接近', 't ≥ 0.20 s(后 20% settle)', a_ph, b_pre,
         [(p_pre, 'p_pre 就位点', (10, 12), BLUE)]),
        ('(b)', 'swing · 挥拍', 'HALF = 0.07 s · 逐帧碰撞检测', s_ph, b_hit,
         [(p_hit, '击球点 p', (10, 12), CONTACT)]),
        ('(c)', 'follow · 跟随', 'HALF = 0.07 s', f_ph, b_follow,
         [(p_post, 'p_post', (10, 12), GREEN)]),
        ('(d)', 'observe · 观察', '≤ 1.5 s · outcome 判定', None, b_obs, []),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(figstyle.FULL_W,
                                            figstyle.FULL_W * 2 * H / W / 2))
    for ax, (tag, name, dur, ph, ball, marks) in zip(axes.flat, panels):
        if ph is None:
            set_arm_q(p, ctrl, f_ph[5], cid)
            set_ball(p, base, cid, ball)
            im = render(cid, eye.tolist(), (ctr + [0, 0, 0.05]).tolist(),
                        42, W, H)[0]
        else:
            im, _ = shot_panel(ph[4], ph[5], ball)
        ax.imshow(np.asarray(im))
        ax.set_xlim(0, W)
        ax.set_ylim(H, 0)
        ax.axis('off')
        if tag == '(a)' and len(inc) > 2:
            draw_polyline(ax, P, inc, TRAJ_IN, lw=1.5, ls='--', alpha=0.85,
                          arrow=True)
        if tag == '(b)':
            if len(inc) > 2:
                draw_polyline(ax, P, inc[:-3], TRAJ_IN, lw=1.3, ls='--',
                              alpha=0.6)
            x, y = P(b_hit)
            ax.plot([x], [y], '*', ms=15, mfc=CONTACT, mec='white', mew=0.8,
                    zorder=6)
        if tag == '(c)' and len(out) > 4:
            draw_polyline(ax, P, out[:60], TRAJ_OUT, lw=1.5, ls='--',
                          alpha=0.8, arrow=True)
        if tag == '(d)' and len(out_vis) > 4:
            draw_polyline(ax, P, out_vis, TRAJ_OUT, lw=1.7, dot_every=7,
                          arrow=True)
            label_text(ax, (P(out_vis[0])[0] + 14, P(out_vis[0])[1] + 26),
                       '回球飞向对方台', color=GREEN, fs=6.8)
        for pos, lab, dxy, c in marks:
            callout(ax, P(pos), lab, dxy=dxy, color=c, fs=7.0)
        panel_tag(ax, (14, 16), tag)
        corner_tag(ax, (W, H), name, dur)
    plt.subplots_adjust(wspace=0.012, hspace=0.012, left=0, right=1,
                        top=1, bottom=0)
    save_pair(fig, 'scene_swing_phases',
              '- **scene_swing_phases** 报告五 §4.5 四段式执行场景帧带:'
              '(a) approach 残影→实拍叠加, 来球尾迹虚线, p_pre 就位; (b) swing '
              '触球瞬间(星标), 击球点 p; (c) follow 至 p_post, 出球启动; '
              '(d) observe 出球轨迹与落点, 供 outcome 判定。'
              '每面板角标为段名与时长口径。')
    p.disconnect(cid)


# ---------------------------------------------------------------------------
# 图 B 报告五: 双臂自对弈多拍回合全景(逐拍弧线 + 拍序)
# ---------------------------------------------------------------------------

def fig_rally(episodes=8, min_beats=4):
    p, base, venv, model, TG = load_selfplay()
    cid = base.physics_client_id

    step_ctr = [0]
    traj = []               # 每物理步球位
    beats = []              # (step, outcome)
    arm_cache = {}
    swing_q = {'A': [], 'B': []}

    def get_arm(ag):
        if ag not in arm_cache:
            c = base._get_controller(ag)
            arm_cache[ag] = (c.robot_id,
                             np.asarray(c.controllable_joint_indices))
        return arm_cache[ag]

    real_step = p.stepSimulation

    def step_patched(*a, **kw):
        real_step(*a, **kw)
        if base.ball_id is not None:
            try:
                pos, _ = p.getBasePositionAndOrientation(base.ball_id, cid)
                traj.append(np.asarray(pos, dtype=float))
            except Exception:
                pass
        step_ctr[0] += 1

    p.stepSimulation = step_patched
    orig_fin = base._finalize_step

    def fin_patched(outcome, hp, sv, lp):
        beats.append((step_ctr[0], outcome))
        return orig_fin(outcome, hp, sv, lp)

    base._finalize_step = fin_patched
    orig_interp = base._execute_joint_interp
    call_ctr = [0]

    def interp_patched(controller, q_start, q_end, num_steps,
                       watch_collision=False, active_agent=None):
        if ['x', 'x', 's', 'f'][call_ctr[0] % 4] == 's':
            for ag in ('A', 'B'):
                if get_arm(ag)[0] == controller.robot_id:
                    swing_q[ag].append(np.asarray(q_start, float))
        call_ctr[0] += 1
        return orig_interp(controller, q_start, q_end, num_steps,
                           watch_collision=watch_collision,
                           active_agent=active_agent)

    base._execute_joint_interp = interp_patched

    def run_ep():
        obs = venv.reset()
        done, steps = False, 0
        traj.clear()
        beats.clear()
        swing_q['A'].clear()
        swing_q['B'].clear()
        step_ctr[0] = 0
        call_ctr[0] = 0
        while not done:
            act, _ = model.predict(obs, deterministic=True)
            obs, _, done, info = venv.step(act)
            steps += 1
            if steps > 600:
                break
        return steps

    picked = None
    for ep in range(episodes):
        run_ep()
        n_hit = sum(1 for _, o in beats if o.startswith('hit'))
        print(f'ep{ep}: beats={len(beats)} hit={n_hit} '
              f'outcomes={[o for _, o in beats][:8]}')
        if n_hit >= min_beats:
            picked = ep
            break
    if picked is None:
        print('ERROR: no long rally found')
        return

    recolor_ball(p, base, cid)

    # ---- 按拍切分轨迹段(拍边界=finalize 步), 静止簇剪除, 逐拍画弧 ----
    def prune_static(pts, min_step=0.03):
        out_ = [pts[0]]
        for q in pts[1:]:
            if np.linalg.norm(q - out_[-1]) >= min_step:
                out_.append(q)
        return out_

    segs, prev = [], 0
    for st, _ in beats:
        seg = [pt for i, pt in enumerate(traj) if prev <= i < st]
        if len(seg) > 30:
            segs.append(np.array(prune_static(seg)))
        prev = st
    tail = [pt for i, pt in enumerate(traj) if i >= prev]
    if len(tail) > 30:
        segs.append(np.array(prune_static(tail)))
    segs = [s for s in segs if len(s) > 20][-6:]      # 最近 ≤6 拍, 弧线清晰

    # 两臂就位: 各自最近一次 swing 段 q_pre
    for ag in ('A', 'B'):
        qs = swing_q[ag]
        if qs:
            rid, jidx = get_arm(ag)
            q = np.mean(np.array(qs[-3:]), axis=0)
            for j, ang in zip(jidx, q):
                p.resetJointState(rid, j, ang, physicsClientId=cid)
    # 球传送至末段中点(半空)
    mid = None
    for pos in segs[-1]:
        if abs(pos[1]) < 0.4 and 0.2 < pos[2] < 1.2:
            mid = pos
            break
    if mid is not None:
        set_ball(p, base, cid, mid)

    W, H = 1920, 1080
    im, view, proj = render(cid, [3.55, -0.15, 2.75], [0.0, 0.0, 0.62], 46,
                            W, H)
    P = projector(view, proj, W, H)

    fig, ax = open_canvas(im, figstyle.FULL_W)

    def draw_num(xy, n, c):
        ax.text(xy[0], xy[1], str(n), fontsize=8.6, fontweight='bold',
                color='white', ha='center', va='center', zorder=7,
                bbox=dict(boxstyle='circle,pad=0.42', fc=c, ec='white',
                          lw=0.9))

    num_colors = {0: TRAJ_IN, 1: TRAJ_OUT}
    arc_px = np.array([P(pt) for seg in segs for pt in seg[::4]])
    placed = []
    for bi, seg in enumerate(segs):
        c = num_colors[bi % 2]            # 蓝=去程(+y), 绿=回程(−y)交替
        draw_polyline(ax, P, seg[::4], c, lw=1.9, alpha=0.95)
        apex = seg[int(np.argmax(seg[:, 2]))]
        # 像素空间贪心避让: 逐级抬升取首个可行位——需同时让开已放圈号(≥64px)
        # 与全部弧线像素(≥40px)并留在画布内; 圈底贴弧顶即几何阻断, 审计按
        # 路径相交判, 白底圈遮挡不算豁免
        xy = None
        for lift in (0.20, 0.34, 0.48, 0.62, 0.76, 0.90):
            cand = P(apex + [0, 0, lift])
            if not (60 <= cand[0] <= W - 60 and 60 <= cand[1] <= H - 60):
                continue
            if all((cand[0] - q[0]) ** 2 + (cand[1] - q[1]) ** 2 > 64 ** 2
                   for q in placed) and (
                    len(arc_px) == 0
                    or np.min((arc_px[:, 0] - cand[0]) ** 2
                              + (arc_px[:, 1] - cand[1]) ** 2) > 40 ** 2):
                xy = cand
                break
        if xy is None:
            xy = P(apex + [0, 0, 0.90])
        placed.append(xy)
        draw_num(xy, bi + 1, c)
    # 臂标注
    for ag, dxy, dy_lab in (('A', (0, -0.42, 0), -18),
                            ('B', (-0.62, 0.40, 0), 14)):
        try:
            rid, _ = get_arm(ag)
            bpos = np.asarray(p.getBasePositionAndOrientation(rid, cid)[0])
        except Exception as e:
            print(f'  arm label {ag} skipped: {type(e).__name__}: {e}')
            continue
        anchor = P(bpos + list(dxy))
        # 锚点出画时退化为画内纯文字(无引线), 靠近该臂可见柱体
        inside = (40 <= anchor[0] <= W - 220 and 40 <= anchor[1] <= H - 60)
        if inside:
            callout(ax, anchor, f'{ag} 臂(自对弈)', dxy=(0, dy_lab),
                    color=INK, fs=7.4, bold=True)
        else:
            # 右臂出画: 文字放在其可见柱体右侧的空地; 左臂对称
            ty = 420 if anchor[0] > W - 220 else H - 420
            label_text(ax, (W - 70 if anchor[0] > W - 220 else 70, ty),
                       f'{ag} 臂(自对弈)', color=INK, fs=7.4, bold=True,
                       ha='right' if anchor[0] > W - 220 else 'left')
    label_text(ax, (16, 20),
               '双臂自对弈 · Stage 4B 权重 · 逐拍轨迹(蓝/绿交替=往返两向)',
               fs=8.2, bold=True)
    save_pair(fig, 'scene_selfplay_rally',
              '- **scene_selfplay_rally** 报告五 §6.3/§7.1 双臂自对弈多拍回合全景:'
              '球轨迹按拍切分(蓝=去程、绿=回程交替), 圈号标注拍序, 多拍回合的'
              '奖励逐拍结算结构由此可视。Stage 4B 权重, 底图离屏渲染。')
    p.disconnect(cid)


# ---------------------------------------------------------------------------
# 图 E 报告五: 课程扩容俯视图
# ---------------------------------------------------------------------------

def fig_curriculum():
    p, base, venv, model, TG = load_selfplay()
    cid = base.physics_client_id
    TW, TL = TG.width, TG.length
    TABLE_TOP_Z = 0.76
    recolor_ball(p, base, cid)

    obs = venv.reset()
    set_ball(p, base, cid, [0.05, -0.6, TABLE_TOP_Z + 0.35])

    W, H = 1440, 1500
    im, view, proj = render(cid, [0.02, -0.06, 6.3], [0.0, -0.02, 0.7], 28,
                            W, H, up=(0, 1, 0))
    P = projector(view, proj, W, H)

    fig, ax = open_canvas(im, figstyle.COL_W)

    def rect(x0, x1, y0, y1, z, **kw):
        corners = [(x0, y0, z), (x1, y0, z), (x1, y1, z), (x0, y1, z)]
        from matplotlib.patches import Polygon
        px = np.array([P(c) for c in corners])
        ax.add_patch(Polygon(px, closed=True, zorder=5, **kw))

    # Stage 1 → 2a 发球分布(本侧半台, y<0)嵌套 + Stage 3 目标区(对侧)
    rect(-5 / 12 * TW, 5 / 12 * TW, -0.38 * TL, -0.28 * TL, TABLE_TOP_Z + 0.008,
         fc=figstyle.TINT['orange'][1], ec=ORANGE, lw=1.4)
    rect(-0.48 * TW, 0.48 * TW, -0.45 * TL, -0.20 * TL, TABLE_TOP_Z + 0.008,
         fc='none', ec=BLUE, lw=1.4, ls='--')
    rect(-0.40, 0.40, 0.30, 1.30, TABLE_TOP_Z + 0.008,
         fc=figstyle.TINT['green'][1], ec=GREEN, lw=1.4, alpha=0.9)

    callout(ax, P((-0.05 * TW, -0.33 * TL, TABLE_TOP_Z)),
            'Stage 1\nx ±5/12 台宽\ny −0.38~−0.28 台长', dxy=(-14, 6),
            color=ORANGE, fs=6.6, bold=True)
    callout(ax, P((0.36 * TW, -0.225 * TL, TABLE_TOP_Z)),
            'Stage 2a\nx ±0.48 台宽\ny −0.45~−0.20 台长', dxy=(-18, 2),
            color=BLUE, fs=6.6, bold=True)
    callout(ax, P((0.0, 0.80, TABLE_TOP_Z)),
            'Stage 3 目标区\nx ±0.40 m\ny 0.30~1.30 m', dxy=(12, 0),
            color=GREEN, fs=6.6, bold=True)
    label_text(ax, (22, 30), '课程式分布扩容(俯视)', fs=8.2, bold=True)
    save_pair(fig, 'scene_curriculum_top',
              '- **scene_curriculum_top** 报告五 §5.4 课程扩容俯视:'
              '发球分布 Stage 1(橙实线)→ Stage 2a(蓝虚线)逐级外扩, '
              '对侧绿色为 Stage 3 随机目标区。区间取自训练配置存档。')
    p.disconnect(cid)


# ---------------------------------------------------------------------------
# 图 F 报告五: 决策-执行分离场景总纲(hero + 三层带)
# ---------------------------------------------------------------------------

def fig_hero():
    p, base, venv, model, TG = load_selfplay()
    cid = base.physics_client_id
    recolor_ball(p, base, cid)
    obs = venv.reset()
    # 球放到半空过网位置, 画面有内容
    set_ball(p, base, cid, [0.0, -0.25, 1.05])
    W, H = 1760, 990
    im, view, proj = render(cid, [2.75, -3.9, 2.35], [0.0, -0.55, 0.75], 44,
                            W, H)
    fig = plt.figure(figsize=(figstyle.FULL_W, figstyle.FULL_W * H / W))
    gs = fig.add_gridspec(1, 2, width_ratios=[2.35, 1], wspace=0.06,
                          left=0, right=0.99, top=0.99, bottom=0.01)
    ax = fig.add_subplot(gs[0, 0])
    ax.imshow(np.asarray(im))
    ax.axis('off')
    axr = fig.add_subplot(gs[0, 1])
    axr.set_xlim(0, 10)
    axr.set_ylim(0, 10)
    axr.axis('off')
    figstyle.box(axr, '决策层(SAC 策略)', 0.6, 7.3, 8.8, 1.9, role='blue',
                 detail='20 Hz 高层意图 · 9 维')
    figstyle.box(axr, '执行层(四段式运动)', 0.6, 4.1, 8.8, 1.9, role='orange',
                 detail='意图→位姿几何 · 240 Hz')
    figstyle.box(axr, '物理仿真层', 0.6, 0.9, 8.8, 1.9, role='green',
                 detail='台 · 网 · 球 · 双臂')
    figstyle.arrow(axr, (5.0, 7.22), (5.0, 6.12), color='#555555', label=None)
    figstyle.arrow(axr, (5.0, 4.02), (5.0, 2.92), color='#555555')
    figstyle.arrow(axr, (9.5, 1.85), (9.5, 8.2), color='#777777', ls='--')
    axr.text(9.55, 5.0, '观测回环', fontsize=6.5, color='#777777',
             rotation=90, ha='center', va='center')
    save_pair(fig, 'scene_hero_arch',
              '- **scene_hero_arch** 报告五 §3.1 决策-执行分离总纲:'
              '左为场景全景(离屏渲染), 右为三层职责带, 虚线为观测回环。')
    p.disconnect(cid)


# ---------------------------------------------------------------------------

FIGS = {'serve': fig_serve, 'anatomy': fig_anatomy, 'swing': fig_swing,
        'rally': fig_rally, 'curriculum': fig_curriculum, 'hero': fig_hero}

ap = argparse.ArgumentParser()
ap.add_argument('--fig', nargs='+', default=['serve'], choices=list(FIGS) + ['all'])
ap.add_argument('--episodes', type=int, default=4)
args = ap.parse_args()

names = list(FIGS) if 'all' in args.fig else args.fig
if len(names) == 1:
    FIGS[names[0]]()
else:
    for name in names:
        print(f'==== {name} ====')
        # 多图同进程会混用 V1/V2 两套 src 包并重复挂补丁 → 逐图子进程重入
        import subprocess
        code = ("import runpy,sys; sys.argv=['x','--fig','%s','--episodes','%d'];"
                "runpy.run_path(r'%s', run_name='__main__')" % (
                    name, args.episodes, os.path.abspath(__file__)))
        subprocess.run([sys.executable, '-c', code], check=True,
                       cwd=os.path.dirname(os.path.abspath(__file__)))

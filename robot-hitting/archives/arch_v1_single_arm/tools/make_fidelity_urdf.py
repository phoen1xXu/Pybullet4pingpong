#tools/make_fidelity_urdf.py
"""生成并行 fidelity URDF: combined_robot_paddle_fidelity.urdf

标定内容(依据 docs/abb_controller_fidelity.md P2-2, ABB 手册 3HAC064993):
1. 臂本体(base_link..link6)质量按手册总重 21.1 kg 比例放大(原约 12.34 kg;
   手册: 21.1 kg 不含工具), 惯量同比例。
2. 腕链等效惯量按拍子几何预埋平移项(m·d²): pybullet 对 fixed 链的平行轴
   合成实测失效(有效惯量比物理小约 30 倍 → 5 N·m 力钳触发 bang-bang 极限环),
   故把每段质心到腕轴距离的 m·d² 显式并入各 link 惯性张量。
   修复 ee_link 惯性写法 bug(izz="1.6e-0" 触发 importer 清零)。
3. 拍子组件(工具)质量不标定(手册 21.1 kg 不含工具), 滑轨/平台/基座为自研
   结构, 不标定。

用法: 在 archives 根下运行
    PYTHONIOENCODING=utf-8 ../../.venv311/Scripts/python.exe tools/make_fidelity_urdf.py
"""
import re
from pathlib import Path

ARCH = Path(__file__).resolve().parents[1]
URDF_DIR = ARCH / "urdf" / "combined_robot_paddle" / "urdf"
SRC = URDF_DIR / "combined_robot_paddle.urdf"
DST = URDF_DIR / "combined_robot_paddle_fidelity.urdf"

ARM_MASS_URDF = 12.34408       # base_link..link6 当前合计
ARM_MASS_ABB = 21.1             # 3HAC064993 §1.1.3.1, 不含工具/附件
SCALE = ARM_MASS_ABB / ARM_MASS_URDF

# 腕链: 平移项按张量公式 m·(|d|²I − ddᵀ) 显式并入(pybullet 不自行合成 fixed 链平行轴)。
# d = 各 Link 质心相对腕轴支点的偏移(沿腕轴 z), 故仅面内分量(ixx/iyy)获 m·d²,
# 沿腕轴分量(izz)面内无平移贡献; handle/face/rubber 全部三个分量按其几何加足,
# 保证惯性张量满足三角不等式(否则 importer 判 bad 清零)。
WRIST_ADD = {
    "handle_link":  dict(ixx=2.88e-4, iyy=2.88e-4, izz=2.88e-4,
                         note="handle: 质心距腕轴 0.06m, 0.08*0.06^2=2.88e-4 全分量"),
    "face_link":    dict(ixx=2.46e-3, iyy=2.46e-3, izz=0.0,
                         note="face: 质心距腕轴 0.17m, 0.085*0.17^2=2.46e-3 仅面内"),
    "red_rubber_link":   dict(ixx=6.06e-4, iyy=6.06e-4, izz=0.0,
                              note="rubber: 距腕轴 0.174m, 0.02*0.174^2=6.06e-4 仅面内"),
    "black_rubber_link": dict(ixx=6.06e-4, iyy=6.06e-4, izz=0.0,
                              note="rubber: 距腕轴 0.174m, 0.02*0.174^2=6.06e-4 仅面内"),
}
EE_FIX_IZZ = 1.0e-4   # 原 izz="1.6e-0"(坏科学计数法, importer 清零) → 合理小值


def link_block(src, name):
    m = re.search(rf'<link name="{name}">.*?</link>', src, re.S)
    if not m:
        raise ValueError(f"找不到 link {name}")
    return m


_ATTR_RE = r'({attr}=")([^"]+)(")'


def scale_attr(block, attr, factor):
    return re.sub(_ATTR_RE.replace("{attr}", attr),
                  lambda mm: f'{mm.group(1)}{float(mm.group(2)) * factor}{mm.group(3)}',
                  block)


def set_attr(block, attr, value):
    return re.sub(_ATTR_RE.replace("{attr}", attr),
                  f'\\g<1>{value}\\3', block)


def add_attr(block, attr, delta):
    return re.sub(_ATTR_RE.replace("{attr}", attr),
                  lambda mm: f'{mm.group(1)}{float(mm.group(2)) + delta}{mm.group(3)}',
                  block)


def main():
    src = SRC.read_text(encoding="utf-8")
    arm_links = ["base_link", "link2", "link3", "link4", "link5", "link6"]
    for name in arm_links:
        blk = link_block(src, name)
        new = scale_attr(blk.group(0), "value", SCALE)
        for ax in ("ixx", "ixy", "ixz", "iyy", "iyz", "izz"):
            new = scale_attr(new, ax, SCALE)
        src = src.replace(blk.group(0), new)

    # ee_link: 修坏写法 (mass 不变)
    blk = link_block(src, "ee_link")
    new = set_attr(blk.group(0), "izz", EE_FIX_IZZ)
    src = src.replace(blk.group(0), new)

    for name, spec in WRIST_ADD.items():
        blk = link_block(src, name)
        new = blk.group(0)
        for ax in ("ixx", "iyy", "izz"):
            if spec[ax]:
                new = add_attr(new, ax, spec[ax])
        src = src.replace(blk.group(0), new)

    DST.write_text(src, encoding="utf-8")
    print(f"scale={SCALE:.6f}  已生成 {DST.name}")
    for name in arm_links:
        m = re.search(rf'<link name="{name}">.*?<mass value="([\d.]+)"', src, re.S)
        print(f"  {name}: {float(m.group(1)):.3f} kg")


if __name__ == "__main__":
    main()
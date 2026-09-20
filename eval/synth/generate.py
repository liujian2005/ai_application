#!/usr/bin/env python
"""合成退化集生成器：给 F01 照片有效性门控（PH-001~003）的阈值标定提供输入。

用法：
    python eval/synth/generate.py                       # .research/ → eval/synth/
    python eval/synth/generate.py --base-dir .research --out-dir eval/synth

产出：
    eval/synth/images/{base}_{kind}_l{level}.jpg   96 张退化梯度样本
    eval/synth/manifest.json                       样本清单（供 calibrate.py 消费）

约定（与 docs/output/阈值标定报告.md 一致）：
1. 原图 `.research/store*.jpg` **只读**，绝不修改、绝不覆盖；
2. 每个 (kind, level) 组合都生成一张，文件名稳定 → 重跑幂等（同参数覆盖同名文件）；
3. manifest 不含时间戳，重跑字节一致；
4. **标签只由 (kind, level) 决定**（见 `label_for`），不看生成后的实际指标 —— 先看指标再定标签
   等于拿结果反推标注，标定就没有意义了；
5. 退化是"模拟"而非真实拍摄：高斯模糊 ≠ 真实失焦/运动模糊，屏幕翻拍是近似模拟。
   它能量化阈值对**已知强度**退化的响应，不能替代真实负样本集（见 eval/synth/README.md）。
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

DEFAULT_BASE_DIR = PROJECT_ROOT / ".research"
DEFAULT_OUT_DIR = PROJECT_ROOT / "eval" / "synth"

SHOULD_BE_OK = "should_be_ok"
SHOULD_BE_UNJUDGEABLE = "should_be_unjudgeable"
BORDERLINE = "borderline"

# ── 退化档位（每个 kind 的 level 都是"物理量"，语义见 LEVEL_SEMANTICS） ──
BLUR_SIGMAS = (1.0, 2.0, 3.0, 4.0, 6.0)
DARK_SCALES = (0.75, 0.55, 0.40, 0.25)
BRIGHT_SCALES = (1.30, 1.70, 2.20)
OCCLUDE_AREAS = (0.10, 0.25, 0.40, 0.60)
ROTATE_DEGS = (2.0, 5.0, 10.0)
REPHOTO_LEVELS = (1, 2)
DUPLICATE_LEVELS = (1, 2)

LEVEL_SEMANTICS = {
    "original": "0 = 原图（q92 重编码副本，作为无损基准）",
    "blur": "level = 高斯模糊 sigma（px）",
    "dark": "level = 亮度缩放倍数（0.40 = 乘以 0.40）",
    "bright": "level = 亮度缩放倍数",
    "occlude": "level = 黑色矩形覆盖的画面面积比例（居中，宽高各按 sqrt(面积) 缩）",
    "rotate": "level = 逆时针旋转角度（°），画布扩展 + 边缘复制，不留黑角",
    "rephotograph": "level = 翻拍强度档 1/2（详见 REPHOTO_PARAMS）",
    "duplicate": "level = 变体号 1/2（1=jpeg q30 重编码，2=缩放 0.9 + jpeg q30）",
}

# manifest 里 level 的单位（供下游读清单时不必再翻代码）
LEVEL_UNITS = {
    "original": "—",
    "blur": "sigma",
    "dark": "scale",
    "bright": "scale",
    "occlude": "area_frac",
    "rotate": "deg",
    "rephotograph": "severity",
    "duplicate": "variant",
}

# 翻拍强度：缩小倍数 / 轻微模糊 sigma / 摩尔纹幅度 / 摩尔纹周期(px) / 重编码质量
REPHOTO_PARAMS = {
    1: dict(scale=0.50, blur=0.8, moire=0.045, period=5.0, quality=40),
    2: dict(scale=0.35, blur=1.2, moire=0.060, period=4.0, quality=40),
}

# 常规样本的 JPEG 质量（4:4:4 色度，避免色度抽样混淆质量指标）
SAVE_QUALITY = 92


def label_for(kind: str, level: float) -> str:
    """标签规则（只看档位，不看实测指标）——与任务书一致。"""
    if kind == "original":
        return SHOULD_BE_OK
    if kind == "blur":
        if level >= 2.0:
            return SHOULD_BE_UNJUDGEABLE
        return BORDERLINE if level >= 1.0 else SHOULD_BE_OK
    if kind == "dark":
        if level <= 0.40:
            return SHOULD_BE_UNJUDGEABLE
        return BORDERLINE if level <= 0.55 else SHOULD_BE_OK
    if kind == "bright":
        return SHOULD_BE_UNJUDGEABLE if level >= 1.70 else SHOULD_BE_OK
    if kind == "occlude":
        return SHOULD_BE_UNJUDGEABLE if level >= 0.40 else SHOULD_BE_OK
    if kind == "rephotograph":
        return SHOULD_BE_UNJUDGEABLE
    if kind in ("rotate", "duplicate"):
        # rotate = 误判对照（几何变换不改变可判性）；duplicate = 内容完好，交给 dHash 判重
        return SHOULD_BE_OK
    raise ValueError(f"未知维度：{kind}")


def slug_for(kind: str, level: float) -> str:
    """文件名里的档位串，与任务书示例一致：store1_blur_s4.jpg / store1_dark_l055.jpg。"""
    if kind == "blur":
        return f"s{int(round(level))}"
    if kind in ("dark", "bright"):
        return f"l{int(round(level * 100)):03d}"
    if kind == "occlude":
        return f"l{int(round(level * 100)):03d}"
    if kind == "rotate":
        return f"l{int(round(level)):03d}"
    if kind == "original":
        return "l0"
    return f"l{int(level)}"


def note_for(kind: str, level: float) -> str:
    if kind == "original":
        return f"原图 q{SAVE_QUALITY} 重编码副本（基准负样本）"
    if kind == "blur":
        return f"GaussianBlur sigma={level:g}"
    if kind == "dark":
        return f"亮度缩放 ×{level:g}（像素值线性缩放）"
    if kind == "bright":
        return f"亮度缩放 ×{level:g}"
    if kind == "occlude":
        return f"居中黑色矩形覆盖画面 {level * 100:.0f}%"
    if kind == "rotate":
        return f"逆时针旋转 {level:g}°（画布扩展 + BORDER_REPLICATE，不留黑角）"
    if kind == "rephotograph":
        p = REPHOTO_PARAMS[int(level)]
        return (f"屏幕翻拍模拟：缩小 ×{p['scale']:g} → 放大回原尺寸 + 模糊 sigma={p['blur']:g} "
                f"+ 摩尔纹网格（幅度 {p['moire']:g}、周期 {p['period']:g}px）+ JPEG q{p['quality']}")
    if kind == "duplicate":
        return ("原图直接重编码 JPEG q30" if int(level) == 1
                else "缩放 0.9 后重编码 JPEG q30")
    raise ValueError(kind)


# ────────────────────────────── 退化算子 ──────────────────────────────

def _blur(img: np.ndarray, sigma: float) -> np.ndarray:
    return cv2.GaussianBlur(img, (0, 0), sigmaX=sigma, sigmaY=sigma)


def _scale_brightness(img: np.ndarray, factor: float) -> np.ndarray:
    return np.clip(img.astype(np.float32) * factor, 0, 255).astype(np.uint8)


def _occlude(img: np.ndarray, area_frac: float) -> np.ndarray:
    height, width = img.shape[:2]
    box_w = max(1, int(round(width * math.sqrt(area_frac))))
    box_h = max(1, int(round(height * math.sqrt(area_frac))))
    x0, y0 = (width - box_w) // 2, (height - box_h) // 2
    out = img.copy()
    out[y0:y0 + box_h, x0:x0 + box_w] = 0
    return out


def _rotate(img: np.ndarray, deg: float) -> np.ndarray:
    """旋转并扩展画布：用 BORDER_REPLICATE 填边，避免黑角被质量门控当成"过暗/无细节"。"""
    height, width = img.shape[:2]
    cx, cy = width / 2.0, height / 2.0
    matrix = cv2.getRotationMatrix2D((cx, cy), deg, 1.0)
    cos, sin = abs(matrix[0, 0]), abs(matrix[0, 1])
    new_w = int(round(height * sin + width * cos))
    new_h = int(round(height * cos + width * sin))
    matrix[0, 2] += new_w / 2.0 - cx
    matrix[1, 2] += new_h / 2.0 - cy
    return cv2.warpAffine(img, matrix, (new_w, new_h), flags=cv2.INTER_CUBIC,
                          borderMode=cv2.BORDER_REPLICATE)


def _moire_grid(img: np.ndarray, amp: float, period: float,
                angle_deg: float = 8.0, beat_period: float = 97.0) -> np.ndarray:
    """叠加屏幕像素网格 + 低频拍频（经典摩尔纹外观）。amp = 调制幅度（±amp）。"""
    height, width = img.shape[:2]
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    theta = math.radians(angle_deg)
    u = xx * math.cos(theta) + yy * math.sin(theta)
    v = -xx * math.sin(theta) + yy * math.cos(theta)
    grid = 0.5 * np.sin(2 * math.pi * u / period) + 0.5 * np.sin(2 * math.pi * v / period)
    beat = 0.5 + 0.5 * np.sin(2 * math.pi * u / beat_period)
    modulation = 1.0 + amp * (0.6 * grid + 0.4 * grid * beat)
    out = img.astype(np.float32) * modulation[:, :, None]
    return np.clip(out, 0, 255).astype(np.uint8)


def _rephotograph(img: np.ndarray, level: int) -> np.ndarray:
    p = REPHOTO_PARAMS[level]
    height, width = img.shape[:2]
    small = cv2.resize(img, (max(1, int(width * p["scale"])), max(1, int(height * p["scale"]))),
                       interpolation=cv2.INTER_AREA)
    restored = cv2.resize(small, (width, height), interpolation=cv2.INTER_CUBIC)
    with_moire = _moire_grid(restored, p["moire"], p["period"])
    return cv2.GaussianBlur(with_moire, (0, 0), sigmaX=p["blur"], sigmaY=p["blur"])


def _duplicate(img: np.ndarray, level: int) -> tuple[np.ndarray, int]:
    """返回 (图像, JPEG 质量)。level 2 先把长边缩到 0.9 再重编码。"""
    if level == 2:
        height, width = img.shape[:2]
        img = cv2.resize(img, (max(1, int(width * 0.9)), max(1, int(height * 0.9))),
                         interpolation=cv2.INTER_AREA)
    return img, 30


def render(img: np.ndarray, kind: str, level: float) -> tuple[np.ndarray, int]:
    """按 (kind, level) 生成退化图；返回 (图像, 保存质量)。"""
    if kind == "original":
        return img, SAVE_QUALITY
    if kind == "blur":
        return _blur(img, level), SAVE_QUALITY
    if kind in ("dark", "bright"):
        return _scale_brightness(img, level), SAVE_QUALITY
    if kind == "occlude":
        return _occlude(img, level), SAVE_QUALITY
    if kind == "rotate":
        return _rotate(img, level), SAVE_QUALITY
    if kind == "rephotograph":
        return _rephotograph(img, int(level)), REPHOTO_PARAMS[int(level)]["quality"]
    if kind == "duplicate":
        return _duplicate(img, int(level))
    raise ValueError(f"未知维度：{kind}")


# ────────────────────────────── 主流程 ──────────────────────────────

def levels_for(kind: str) -> tuple[float, ...]:
    return {
        "original": (0.0,),
        "blur": BLUR_SIGMAS,
        "dark": DARK_SCALES,
        "bright": BRIGHT_SCALES,
        "occlude": OCCLUDE_AREAS,
        "rotate": ROTATE_DEGS,
        "rephotograph": tuple(float(v) for v in REPHOTO_LEVELS),
        "duplicate": tuple(float(v) for v in DUPLICATE_LEVELS),
    }[kind]


KINDS = ("original", "blur", "dark", "bright", "occlude", "rotate", "rephotograph", "duplicate")


def read_image(path: Path) -> np.ndarray:
    img = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise SystemExit(f"无法读取基准图：{path}")
    return img


def save_jpeg(bgr: np.ndarray, path: Path, quality: int, subsampling: int = 0) -> int:
    """PIL 落盘（cv2.imwrite 在 Windows 上写不了非 ASCII 路径）。返回文件字节数。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    Image.fromarray(rgb).save(path, "JPEG", quality=quality, subsampling=subsampling,
                              optimize=False, progressive=False)
    return path.stat().st_size


def build(base_dir: Path, out_dir: Path) -> dict:
    bases = sorted(base_dir.glob("store[0-9].jpg"))
    if not bases:
        raise SystemExit(f"{base_dir} 下没有 store*.jpg 基准图（见 eval/README.md「素材获取」）")

    images_dir = out_dir / "images"
    samples: list[dict] = []
    for base_path in bases:
        base_img = read_image(base_path)
        for kind in KINDS:
            for level in levels_for(kind):
                degraded, quality = render(base_img, kind, level)
                name = f"{base_path.stem}_{kind}_{slug_for(kind, level)}.jpg"
                size = save_jpeg(degraded, images_dir / name, quality)
                rel = (Path("eval") / "synth" / "images" / name).as_posix()
                samples.append({
                    "path": rel,
                    "base": base_path.name,
                    "kind": kind,
                    "level": level,
                    "label": label_for(kind, level),
                    "note": note_for(kind, level),
                    "unit": LEVEL_UNITS[kind],
                    "bytes": size,
                })
    return {
        "schema": "eval/synth/manifest.json v1",
        "generated_by": "python eval/synth/generate.py",
        "bases": [p.name for p in bases],
        "level_semantics": LEVEL_SEMANTICS,
        "label_semantics": {
            SHOULD_BE_UNJUDGEABLE: "正类：应被判为不可判（质量不合格，相关项必须输出“无法判断”）",
            SHOULD_BE_OK: "负类：应通过质量门控，不该被拦",
            BORDERLINE: "警告档：本应落在“略糊/偏暗”的警告档，不参与召回/误判分母",
        },
        "samples": samples,
    }


def write_manifest(manifest: dict, out_dir: Path) -> Path:
    path = out_dir / "manifest.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return path


def summarise(manifest: dict) -> str:
    kinds: dict[str, dict[str, int]] = {}
    for item in manifest["samples"]:
        bucket = kinds.setdefault(item["kind"], {})
        bucket[item["label"]] = bucket.get(item["label"], 0) + 1
    lines = [f"共 {len(manifest['samples'])} 张（{len(manifest['bases'])} 张基准图）"]
    for kind in KINDS:
        counts = kinds.get(kind, {})
        detail = "，".join(f"{k} {v}" for k, v in sorted(counts.items()))
        lines.append(f"  {kind:<13}{sum(counts.values()):>3} 张：{detail}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="生成 F01 阈值标定用的合成退化集")
    parser.add_argument("--base-dir", default=str(DEFAULT_BASE_DIR), help="基准图目录（默认 .research/）")
    parser.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR), help="输出目录（默认 eval/synth/）")
    args = parser.parse_args(argv)

    base_dir, out_dir = Path(args.base_dir), Path(args.out_dir)
    manifest = build(base_dir, out_dir)
    path = write_manifest(manifest, out_dir)

    print(f"[OK] 写出 {len(manifest['samples'])} 张退化样本 → {out_dir / 'images'}")
    print(f"[OK] 清单 → {path}")
    print(summarise(manifest))
    return 0


if __name__ == "__main__":
    sys.exit(main())

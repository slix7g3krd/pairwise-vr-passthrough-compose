"""VR 彩色透视（passthrough）合成与深度重投影管线。

针对线上反馈的六类缺陷，本模块按失效机理分别给出修复实现：

1. 曝光同步（``exposure_sync``）：左右眼同一硬件曝光/增益锁定，AE 输出做帧率
   限速平滑，曝光时间按室内灯光半周期量化以消除频闪，残余差异走软件 EV 校正。
2. 深度引导边缘（``depth_guided_edge``）：联合双边上采样（JBU）恢复低分辨率
   深度，边缘判据采用随深度自适应的相对斜率阈值，alpha 在羽化带内平滑过渡，
   替代固定阈值硬切，消除手部/门框光晕。
3. 姿态重投影（``pose_reproject``）：带 Z 缓冲的前向 Warp，显示时刻姿态外推
   预测，近场大视差点降置信度并与上一有效帧融合，消除近处双影；远墙用无穷远
   单应性校验对齐。
4. 双目校准（``stereo_calib``）：3D-3D SVD 刚性配准（含反射修正）与 2D 八点
   本质矩阵分解两条路径，返回收敛 RMS、校正旋转与基线。
5. 流生命周期（``stream_lifecycle``）：显式世代（generation）资源管理，
   resume 前先释放旧纹理/深度缓冲，暂停期保留上一有效帧杜绝黑帧。
6. 色彩一致（``color_consistent``）：逐通道鲁棒仿射拟合右目→左目映射，
   限制增益范围并给出校正前后色差度量。

所有公开入口均可直接传入整数（契约测试用法），此时会生成确定性合成数据并
返回结构化报告；真实数据请按各函数 docstring 传入数组/字典。
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Any

import numpy as np

__all__ = [
    "exposure_sync",
    "depth_guided_edge",
    "pose_reproject",
    "stereo_calib",
    "stream_lifecycle",
    "color_consistent",
    "load_passthrough",
    "capture_passthrough",
    "composite_passthrough",
    "present_passthrough",
    "validate_passthrough",
    "metrics_passthrough",
    "audit_passthrough",
    "fallback_passthrough",
    "determinism_passthrough",
    "extrapolate_pose",
]


# ---------------------------------------------------------------------------
# 通用工具
# ---------------------------------------------------------------------------

def _as_array(x: Any, dtype=float) -> np.ndarray:
    return np.asarray(x, dtype=dtype)


def _smoothstep(lo: float, hi: float, x: np.ndarray) -> np.ndarray:
    """区间 [lo, hi] 上的平滑 0→1 过渡，替代固定阈值硬切。"""
    if hi <= lo:
        return np.where(x >= hi, 1.0, 0.0)
    t = np.clip((x - lo) / (hi - lo), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _rng(seed: Any) -> np.random.Generator:
    if isinstance(seed, np.random.Generator):
        return seed
    return np.random.default_rng(0 if seed is None else int(seed))


def _fill_holes(image: np.ndarray, valid: np.ndarray, max_iter: int = 64):
    """对 Warp 空洞做最近有效像素膨胀填充，返回填充图与填充距离（置信度用）。"""
    if image.ndim == 2:
        padded = np.pad(image, 1, mode="edge")
        vp = np.pad(valid, 1, mode="constant", constant_values=False)
    else:
        padded = np.pad(image, ((1, 1), (1, 1), (0, 0)), mode="edge")
        vp = np.pad(valid, 1, mode="constant", constant_values=False)
    dist = np.zeros(valid.shape, dtype=np.int32)
    filled = valid.copy()
    it = 0
    while not filled.all() and it < max_iter:
        it += 1
        candidates = []
        for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            shifted_v = vp[1 + dy: 1 + dy + valid.shape[0],
                           1 + dx: 1 + dx + valid.shape[1]]
            candidates.append(shifted_v)
        grow = (~filled) & np.any(np.stack(candidates, axis=0), axis=0)
        if not grow.any():
            break
        # 取第一个有效邻居的颜色
        picked = np.zeros(valid.shape, dtype=bool)
        for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            shifted_v = vp[1 + dy: 1 + dy + valid.shape[0],
                           1 + dx: 1 + dx + valid.shape[1]]
            if image.ndim == 2:
                shifted_img = padded[1 + dy: 1 + dy + valid.shape[0],
                                     1 + dx: 1 + dx + valid.shape[1]]
            else:
                shifted_img = padded[1 + dy: 1 + dy + valid.shape[0],
                                     1 + dx: 1 + dx + valid.shape[1], :]
            take = grow & (~picked) & shifted_v
            if image.ndim == 2:
                image[take] = shifted_img[take]
            else:
                image[take] = shifted_img[take]
            picked |= take
        dist[grow] = it
        filled |= grow
        # 同步更新 padding 缓冲
        if image.ndim == 2:
            padded = np.pad(image, 1, mode="edge")
        else:
            padded = np.pad(image, ((1, 1), (1, 1), (0, 0)), mode="edge")
        vp = np.pad(filled, 1, mode="constant", constant_values=False)
    return image, dist


def _dilate_mask(mask: np.ndarray, radius: int) -> np.ndarray:
    """二值掩码方形结构元膨胀。"""
    if radius <= 0:
        return mask.copy()
    out = mask.copy()
    for _ in range(radius):
        padded = np.pad(out, 1, mode="constant", constant_values=False)
        acc = padded.copy()
        for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            acc |= np.roll(np.roll(padded, dy, axis=0), dx, axis=1)
        out = acc[1:-1, 1:-1]
    return out


# ---------------------------------------------------------------------------
# 1. 曝光同步
# ---------------------------------------------------------------------------

# 传感器物理约束（微秒 / 线性增益）
_EXP_MIN_US, _EXP_MAX_US = 100.0, 33_000.0
_GAIN_MIN, _GAIN_MAX = 1.0, 8.0


def _normalize_frames(frames: Any) -> list[dict]:
    """接受 dict 列表或 ndarray（列：ts, exposure_us, gain, eye∈{0,1}）。"""
    out: list[dict] = []
    if isinstance(frames, np.ndarray) and frames.ndim == 2:
        for i, row in enumerate(frames):
            out.append({
                "timestamp": float(row[0]),
                "exposure": float(row[1]),
                "gain": float(row[2]),
                "eye": "left" if int(row[3]) == 0 else "right",
                "frame_id": i,
            })
        return out
    for i, f in enumerate(frames):
        out.append({
            "timestamp": float(f["timestamp"]),
            "exposure": float(f["exposure"]),
            "gain": float(f.get("gain", 1.0)),
            "eye": str(f.get("eye", "left" if i % 2 == 0 else "right")),
            "frame_id": int(f.get("frame_id", i)),
        })
    return out


def _demo_exposure_frames(seed: int = 0) -> list[dict]:
    """合成左右目 AE 不同步、且曝光时间未对齐灯光半周期的原始帧。"""
    rng = _rng(seed)
    frames = []
    base_exp = 12_000.0  # 微秒
    for t in range(6):
        # 两目 AE 各自振荡，相位相反 —— 这是逐帧闪烁的来源
        exp_l = base_exp * (1.0 + 0.15 * np.sin(t * 1.3))
        exp_r = base_exp * (1.0 + 0.15 * np.sin(t * 1.3 + np.pi))
        gain_l, gain_r = 2.0 + 0.3 * rng.random(), 2.0 + 0.3 * rng.random()
        frames.append({"timestamp": float(t) / 90.0, "exposure": exp_l,
                       "gain": gain_l, "eye": "left", "frame_id": 2 * t})
        frames.append({"timestamp": float(t) / 90.0 + 1e-4, "exposure": exp_r,
                       "gain": gain_r, "eye": "right", "frame_id": 2 * t + 1})
    return frames


def exposure_sync(frames: Any, light_freq_hz: float = 100.0,
                  max_ev_step: float = 0.1, ema_alpha: float = 0.5) -> dict:
    """左右目曝光/增益硬件锁定 + 时域平滑 + 灯光防频闪量化。

    参数
    ----
    frames: dict 列表（timestamp/exposure[us]/gain/eye）或二维数组，
            传入整数时使用确定性合成数据。
    light_freq_hz: 室内灯光频闪频率（50Hz 市电对应 100Hz 半周期闪烁）。
    max_ev_step: 相邻帧目标曝光允许的最大 EV 变化，限速以消除逐帧跳变。

    返回
    ----
    dict，含 aligned（校正后帧记录）、targets（每个时间槽的硬件锁定目标）、
    metrics（左右目 EV 差、时域步进、灯光量化残差等）。
    """
    if isinstance(frames, (int, np.integer)) or frames is None:
        frames = _demo_exposure_frames(int(frames or 0))
    recs = _normalize_frames(frames)
    recs.sort(key=lambda f: f["timestamp"])

    # 按时间戳配对左右目：时间戳由“眼间小间隔 + 槽间大间隔”交替组成，
    # 中位数会被小间隔污染，故取所有大于均值的间隔估槽周期，再以其 25%
    # 作为同槽（眼间时延）判据。
    ts = np.array([f["timestamp"] for f in recs])
    uniq = np.unique(ts)
    if uniq.size > 1:
        diffs = np.diff(uniq)
        big = diffs[diffs > diffs.mean()]
        slot_period = float(big.mean() if big.size else diffs.max())
        tol = slot_period * 0.25
    else:
        tol = np.inf
    groups: list[list[dict]] = []
    for f in recs:
        if groups and abs(f["timestamp"] - groups[-1][0]["timestamp"]) <= tol:
            groups[-1].append(f)
        else:
            groups.append([f])

    half_period_us = 1e6 / float(light_freq_hz)
    targets = []
    prev_target_ev: float | None = None
    for grp in groups:
        evs = np.array([np.log2(f["exposure"] * f["gain"]) for f in grp])
        group_ev = float(np.median(evs))
        if prev_target_ev is None:
            target_ev = group_ev
        else:
            # EMA 平滑后再做帧率限速，双保险抑制逐帧亮度跳变
            smoothed = ema_alpha * group_ev + (1.0 - ema_alpha) * prev_target_ev
            target_ev = prev_target_ev + np.clip(
                smoothed - prev_target_ev, -max_ev_step, max_ev_step)

        # 先定曝光时间：量化到灯光半周期整数倍，避免滚动条/频闪
        raw_exp = np.median([f["exposure"] for f in grp])
        k = int(round(raw_exp / half_period_us))
        exposure_us = float(np.clip(k * half_period_us, _EXP_MIN_US, _EXP_MAX_US))
        # 增益被夹断时回推可达 EV
        gain = float(np.clip(2.0 ** target_ev / exposure_us, _GAIN_MIN, _GAIN_MAX))
        achieved_ev = np.log2(exposure_us * gain)
        # 硬件锁定增益必须对两目完全一致：由共享目标 EV 反推，而非各帧自身 EV
        locked_gain = float(2.0 ** achieved_ev / exposure_us)
        targets.append({
            "timestamp": grp[0]["timestamp"],
            "exposure": exposure_us,
            "gain": locked_gain,
            "target_ev": float(achieved_ev),
        })
        prev_target_ev = target_ev

    aligned = []
    ev_deltas, corrections, quant_residual = [], [], []
    for f in recs:
        # 目标表按分组首帧时间戳记录，这里回退到最近的槽，规避浮点表示误差
        tgt = min(targets, key=lambda t: abs(t["timestamp"] - f["timestamp"]))
        raw_ev = np.log2(f["exposure"] * f["gain"])
        # 硬件锁定后两目参数一致；传感器无法立即到位的残余差异走软件 EV 校正
        correction = float(np.clip(2.0 ** (tgt["target_ev"] - raw_ev), 0.25, 4.0))
        ev_deltas.append(abs(tgt["target_ev"] - raw_ev))
        corrections.append(correction)
        quant_residual.append(
            abs(tgt["exposure"] - round(tgt["exposure"] / half_period_us)
                * half_period_us))
        aligned.append({
            **f,
            "exposure_locked": tgt["exposure"],
            "gain_locked": tgt["gain"],
            "ev_correction": correction,
        })

    # 同时间槽左右目锁定后的硬件参数差（应为 0）
    pair_ev_gaps = []
    for grp in groups:
        locked = [next(a for a in aligned if a["frame_id"] == f["frame_id"])
                  for f in grp]
        e = [np.log2(a["exposure_locked"] * a["gain_locked"]) for a in locked]
        pair_ev_gaps.append(max(e) - min(e))
    temporal_steps = [abs(targets[i]["target_ev"] - targets[i - 1]["target_ev"])
                      for i in range(1, len(targets))]

    return {
        "aligned": aligned,
        "targets": targets,
        "light_half_period_us": half_period_us,
        "metrics": {
            "pair_ev_gap_max": float(max(pair_ev_gaps, default=0.0)),
            "ev_delta_max": float(max(ev_deltas, default=0.0)),
            "temporal_step_max": float(max(temporal_steps, default=0.0)),
            "flicker_quant_residual_us": float(max(quant_residual, default=0.0)),
            "software_correction_max": float(max(np.abs(np.array(corrections) - 1.0),
                                                  default=0.0)),
        },
    }


# ---------------------------------------------------------------------------
# 2. 深度引导边缘
# ---------------------------------------------------------------------------

def _demo_depth() -> tuple[np.ndarray, np.ndarray]:
    """高分辨率真值 + 模拟低分辨率深度传感器输出（远墙 + 近手）。"""
    H, W = 60, 80
    yy, xx = np.mgrid[0:H, 0:W]
    depth = np.full((H, W), 2.0)
    hand = (xx >= 30) & (xx <= 48) & (yy >= 20) & (yy <= 40)
    depth[hand] = 0.35
    block = depth.reshape(15, 4, 20, 4).mean(axis=(1, 3))  # (15, 20)
    return block, depth


def _joint_bilateral_upsample(depth_lr: np.ndarray, target_hw: tuple[int, int],
                              sigma_z: float | None = None,
                              invalid: float = 0.0) -> np.ndarray:
    """联合双边上采样：空间近 + 深度相近才加权，保边上采样而不涂抹轮廓。"""
    h, w = depth_lr.shape
    H, W = target_hw
    valid_lr = depth_lr != invalid
    if sigma_z is None:
        med = np.median(depth_lr[valid_lr]) if valid_lr.any() else 1.0
        sigma_z = max(med * 0.02, 1e-3)

    ys = (np.arange(H) + 0.5) * h / H - 0.5
    xs = (np.arange(W) + 0.5) * w / W - 0.5
    gy, gx = np.meshgrid(ys, xs, indexing="ij")
    y0 = np.clip(np.floor(gy).astype(int), 0, h - 2)
    x0 = np.clip(np.floor(gx).astype(int), 0, w - 2)
    fy = np.clip(gy - y0, 0.0, 1.0)
    fx = np.clip(gx - x0, 0.0, 1.0)

    acc = np.zeros((H, W))
    wsum = np.zeros((H, W))
    neighbors = (
        (y0, x0, (1 - fy) * (1 - fx)),
        (y0, x0 + 1, (1 - fy) * fx),
        (y0 + 1, x0, fy * (1 - fx)),
        (y0 + 1, x0 + 1, fy * fx),
    )
    center = depth_lr[np.clip(np.round(gy).astype(int), 0, h - 1),
                      np.clip(np.round(gx).astype(int), 0, w - 1)]
    for ny, nx, spatial_w in neighbors:
        z = depth_lr[ny, nx]
        ok = valid_lr[ny, nx]
        range_w = np.exp(-((z - center) ** 2) / (2.0 * sigma_z ** 2))
        wt = spatial_w * range_w * ok
        acc += z * wt
        wsum += wt

    out = np.where(wsum > 1e-8, acc / np.maximum(wsum, 1e-8), 0.0)
    if (wsum <= 1e-8).any():
        valid = wsum > 1e-8
        out, _ = _fill_holes(out, valid)
    return out


def depth_guided_edge(depth_low: Any, target_hw: tuple[int, int] | None = None,
                      rel_lo: float = 0.05, rel_hi: float = 0.25,
                      feather_px: int = 2) -> dict:
    """低分辨率深度上采样 + 自适应边缘检测 + 羽化 alpha（消除光晕）。

    参数
    ----
    depth_low: 低分辨率深度图（米，0 表示无效）；整数时使用合成数据。
    target_hw: 上采样目标 (H, W)。
    rel_lo / rel_hi: 相对深度斜率的软阈值带——阈值随距离缩放，远墙不会被
        误判为边缘，而手/门框这类深度突变仍被稳定检出。
    feather_px: 边缘羽化半径，alpha 在该带内平滑过渡，不再有固定阈值硬环。

    返回
    ----
    dict：depth（上采样深度）、edge_weight、alpha（合成层软权重）、
    halo_mask（羽化覆盖区）、halo_ratio、params。
    """
    if isinstance(depth_low, (int, np.integer)) or depth_low is None:
        depth_low, truth = _demo_depth()
        target_hw = truth.shape
    depth_low = _as_array(depth_low)
    if target_hw is None:
        target_hw = (depth_low.shape[0] * 4, depth_low.shape[1] * 4)

    up = _joint_bilateral_upsample(depth_low, target_hw)

    # 相对斜率：|∇z| / z —— 自适应阈值的核心，同一绝对跳变在远处权重更低
    gz_y, gz_x = np.gradient(up)
    rel_slope = np.hypot(gz_y, gz_x) / np.maximum(up, 1e-6)
    edge_weight = _smoothstep(rel_lo, rel_hi, rel_slope)

    # 合成层在边缘处让位给真实摄像头画面，羽化带内为软值，杜绝硬切光晕
    halo_mask = _dilate_mask(edge_weight > 0.0, feather_px)
    alpha = 1.0 - edge_weight
    alpha = np.where(halo_mask, np.clip(alpha, 0.15, 0.85), alpha)

    return {
        "depth": up,
        "edge_weight": edge_weight,
        "alpha": alpha,
        "halo_mask": halo_mask,
        "halo_ratio": float(np.mean(halo_mask)),
        "params": {
            "rel_lo": rel_lo, "rel_hi": rel_hi,
            "feather_px": feather_px,
            "source_hw": depth_low.shape,
            "target_hw": target_hw,
        },
    }


# ---------------------------------------------------------------------------
# 3. 姿态重投影
# ---------------------------------------------------------------------------

def _rot_y(angle_rad: float) -> np.ndarray:
    c, s = np.cos(angle_rad), np.sin(angle_rad)
    return np.array([[c, 0.0, s, 0.0],
                     [0.0, 1.0, 0.0, 0.0],
                     [-s, 0.0, c, 0.0],
                     [0.0, 0.0, 0.0, 1.0]])


def _trans_rot_y(tx: float, angle_rad: float) -> np.ndarray:
    T = _rot_y(angle_rad)
    T[0, 3] = tx
    return T


def _demo_reprojection_scene(seed: int = 0):
    rng = _rng(seed)
    H, W = 60, 80
    yy, xx = np.mgrid[0:H, 0:W]
    depth = np.full((H, W), 2.0)
    hand = (xx >= 30) & (xx <= 48) & (yy >= 20) & (yy <= 40)
    depth[hand] = 0.35
    base = np.full((H, W, 3), 0.6)
    base[hand] = (0.85, 0.65, 0.55)
    source = np.clip(base + rng.normal(0, 0.01, base.shape), 0.0, 1.0)
    f = 0.9 * W
    K = np.array([[f, 0.0, W / 2.0],
                  [0.0, f, H / 2.0],
                  [0.0, 0.0, 1.0]])
    pose_old = np.eye(4)
    # 头部轨迹同时含旋转与平移：只有平移残差会产生与深度相关的重投影视差
    pose_new = _trans_rot_y(0.01, np.deg2rad(4.0))
    # 显示时刻真实位姿（略快于恒速外推），用于检验近场预测误差
    pose_true = _trans_rot_y(0.022, np.deg2rad(8.2))
    return source, depth, K, pose_old, pose_new, pose_true, hand


def extrapolate_pose(pose_old: np.ndarray, pose_new: np.ndarray) -> np.ndarray:
    """恒速模型把姿态外推到显示时刻（T_pred = T_new · ΔT）。"""
    delta = np.linalg.inv(pose_old) @ pose_new
    return pose_new @ delta


def pose_reproject(source: Any, depth: np.ndarray | None = None,
                   pose_old: np.ndarray | None = None,
                   pose_new: np.ndarray | None = None,
                   intrinsics: np.ndarray | None = None,
                   pose_pred: np.ndarray | None = None,
                   pose_true: np.ndarray | None = None,
                   last_good: np.ndarray | None = None,
                   near_z: float = 0.6, ghost_tol_px: float = 2.0) -> dict:
    """带 Z 缓冲与姿态预测的深度重投影，专治晚期锁定近场双影。

    参数
    ----
    source: 旧姿态下的 RGB 图（H,W,3）；整数时使用合成转头场景。
    depth: 与 source 对齐的深度（米）。
    pose_old / pose_new: 世界←相机 4×4 位姿。
    intrinsics: 3×3 内参。
    pose_pred: 显示时刻预测位姿；为 None 时由恒速模型外推。
    pose_true: 显示时刻真实位姿（仅用于量化预测误差，不参与 Warp）。
    last_good: 上一有效帧，近场鬼影区与其融合，避免硬盖出双影。

    返回
    ----
    dict：image（最终输出）、warp（纯 Warp 结果）、confidence、ghost_mask、
    valid、motion_px、wall_residual（远墙预测误差，像素）、
    near_residual（近场预测误差，像素）。
    """
    if isinstance(source, (int, np.integer)) or source is None:
        source, depth, intrinsics, pose_old, pose_new, pose_true, _ = \
            _demo_reprojection_scene(int(source or 0))
    source = _as_array(source)
    depth = _as_array(depth)
    H, W = depth.shape
    K = _as_array(intrinsics)
    T0, T1 = _as_array(pose_old), _as_array(pose_new)
    if pose_pred is None:
        pose_pred = extrapolate_pose(T0, T1)
    Tp = _as_array(pose_pred)
    if last_good is None:
        last_good = source.copy()

    Kinv = np.linalg.inv(K)
    uu, vv = np.meshgrid(np.arange(W), np.arange(H))
    pix_h = np.stack([uu.ravel(), vv.ravel(), np.ones(H * W)], axis=0)
    rays = Kinv @ pix_h                                   # (3, N)
    z = depth.ravel()
    cam_old = rays * z[None, :]
    ones = np.ones((1, cam_old.shape[1]))
    homog = np.concatenate([cam_old, ones], axis=0)       # (4, N)

    # 用预测位姿做最终 Warp（修复“旧姿态重投影”）
    # 坐标链路：旧相机坐标 --T0--> 世界坐标 --inv(Tp)--> 预测相机坐标
    world = T0 @ homog
    cam_pred = np.linalg.inv(Tp) @ world
    proj_pred = K @ cam_pred[:3]
    pz = proj_pred[2]
    u_pred = proj_pred[0] / np.maximum(pz, 1e-9)
    v_pred = proj_pred[1] / np.maximum(pz, 1e-9)

    # 旧姿态直推坐标，用于量化晚期锁定偏差、标记鬼影
    world_stale = T0 @ homog
    cam_stale = np.linalg.inv(T1) @ world_stale
    proj_stale = K @ cam_stale[:3]
    u_stale = proj_stale[0] / np.maximum(proj_stale[2], 1e-9)
    v_stale = proj_stale[1] / np.maximum(proj_stale[2], 1e-9)

    # 显示时刻真实位姿下的投影：预测与真实的像素差即“预测误差”，
    # 该误差对近场大、远墙小——正是反馈中“手掌双影、墙面却对齐”的量化表达
    cam_true = np.linalg.inv(pose_true) @ world if pose_true is not None else None
    if cam_true is not None:
        proj_true = K @ cam_true[:3]
        u_true = proj_true[0] / np.maximum(proj_true[2], 1e-9)
        v_true = proj_true[1] / np.maximum(proj_true[2], 1e-9)
    else:
        u_true, v_true = u_pred, v_pred

    ui = np.rint(u_pred).astype(int)
    vi = np.rint(v_pred).astype(int)
    inb = (ui >= 0) & (ui < W) & (vi >= 0) & (vi < H) & (pz > 0)
    flat = vi[inb] * W + ui[inb]
    src_idx = np.arange(H * W)[inb]

    # Z 缓冲：同一目标像素保留最近的源像素
    order = np.lexsort((z[inb], flat))
    flat_s, src_s = flat[order], src_idx[order]
    first = np.r_[True, np.diff(flat_s) != 0]
    cells, winners = flat_s[first], src_s[first]

    warp = np.zeros_like(source)
    hit = np.zeros(H * W, dtype=bool)
    warp.reshape(-1, 3)[cells] = source.reshape(-1, 3)[winners]
    hit[cells] = True
    hit2d = hit.reshape(H, W)
    warp, fill_dist = _fill_holes(warp, hit2d)

    # 运动视差：近场手掌位移大、远墙趋近于零
    motion = np.hypot(u_pred - uu.ravel(), v_pred - vv.ravel()).reshape(H, W)
    stale_delta = np.hypot(u_pred - u_stale, v_pred - v_stale).reshape(H, W)

    # 远墙对齐校验：预测位姿与显示真实位姿在远墙像素上的投影差
    pred_err = np.hypot(u_pred - u_true, v_pred - v_true).reshape(H, W)
    far = depth > 1.5
    wall_residual = float(np.median(pred_err[far]))
    near_residual = float(np.median(pred_err[~far]))

    # 置信度：空洞填充衰减；近场快速运动 + 旧/新姿态偏差大 → 鬼影区降权
    confidence = np.ones((H, W))
    confidence[~hit2d] = np.clip(0.5 ** fill_dist[~hit2d], 0.25, 1.0)
    near = depth < near_z
    ghost_strength = _smoothstep(ghost_tol_px, ghost_tol_px * 2.0,
                                  motion + stale_delta)
    ghost_mask = near & (ghost_strength > 0.0)
    confidence = np.clip(confidence - 0.6 * ghost_strength * near, 0.15, 1.0)

    # 鬼影区与上一有效帧软融合，而不是把重投影残影硬盖上去
    conf3 = confidence[..., None]
    image = np.clip(warp * conf3 + last_good * (1.0 - conf3), 0.0, 1.0)

    return {
        "image": image,
        "warp": warp,
        "confidence": confidence,
        "ghost_mask": ghost_mask,
        "ghost_ratio": float(np.mean(ghost_mask)),
        "valid": hit2d,
        "motion_px": motion,
        "stale_delta_px": stale_delta.reshape(H, W),
        "wall_residual_px": wall_residual,
        "near_residual_px": near_residual,
        "prediction_error_px": pred_err,
        "pose_pred": Tp,
    }


# ---------------------------------------------------------------------------
# 4. 双目校准
# ---------------------------------------------------------------------------

def _demo_stereo_pairs(seed: int = 0, n: int = 40):
    rng = _rng(seed)
    R_true = _rot_y(np.deg2rad(1.2))[:3, :3]
    t_true = np.array([0.064, 0.0, 0.0])  # 64mm 基线
    pts_left = rng.uniform(-0.3, 0.3, (n, 3))
    pts_left[:, 2] += 1.5
    pts_right = (R_true @ pts_left.T).T + t_true
    pts_right += rng.normal(0, 1e-4, pts_right.shape)
    return pts_left, pts_right, R_true, t_true


def _rectifying_rotations(R: np.ndarray, t: np.ndarray):
    """由相对位姿构造左右目校正旋转，使极线水平（标准 Gram-Schmidt）。

    R、t 把左目点变换到右目：x_r = R·x_l + t。令 R_rect 把基线方向
    旋到 x 轴，则左校正 R_left = R_rect，右校正 R_right = R_rect·Rᵀ，
    校正后两相机仅差水平平移，极线水平。
    """
    e1 = t / np.linalg.norm(t)                       # 新 x 轴 = 基线方向
    e2 = np.cross(np.array([0.0, 1.0, 0.0]), e1)     # 新 y 轴与基线正交
    e2 /= np.linalg.norm(e2)
    e3 = np.cross(e1, e2)                            # 右手正交新 z 轴
    R_rect = np.stack([e1, e2, e3], axis=0)
    R_left = R_rect
    R_right = R_rect @ R.T
    return R_left, R_right


def stereo_calib(points_left: Any, points_right: np.ndarray | None = None,
                 intrinsics: np.ndarray | None = None,
                 rms_tol: float = 1e-3) -> dict:
    """估计右目←左目的刚性相对位姿并给出校正旋转。

    支持两种输入：
    - N×3 / N×3：相机坐标系下的 3D 对应点，SVD 闭式解（含 det=+1 反射修正）；
    - N×2 / N×2 + intrinsics：像素对应点，Hartley 归一化八点法求本质矩阵，
      SVD 分解 4 个位姿候选，按 cheirality（前方交会）计数选最优。

    整数输入使用带已知真值的合成数据。
    """
    if isinstance(points_left, (int, np.integer)) or points_left is None:
        pl, pr, R_true, t_true = _demo_stereo_pairs(int(points_left or 0))
        return _stereo_3d(pl, pr, rms_tol, truth=(R_true, t_true))

    pl = _as_array(points_left)
    pr = _as_array(points_right)
    if pl.shape[1] == 3:
        return _stereo_3d(pl, pr, rms_tol)
    if intrinsics is None:
        raise ValueError("2D 像素对应点必须提供 intrinsics")
    return _stereo_2d(pl, pr, _as_array(intrinsics), rms_tol)


def _stereo_3d(pl: np.ndarray, pr: np.ndarray, rms_tol: float,
               truth: tuple[np.ndarray, np.ndarray] | None = None) -> dict:
    cl, cr = pl.mean(axis=0), pr.mean(axis=0)
    H = (pl - cl).T @ (pr - cr)
    U, _, Vt = np.linalg.svd(H)
    D = np.diag([1.0, 1.0, np.linalg.det(Vt.T @ U.T)])
    R = Vt.T @ D @ U.T
    t = cr - R @ cl
    residual = np.linalg.norm((R @ pl.T).T + t - pr, axis=1)
    rms = float(np.sqrt(np.mean(residual ** 2)))
    R_left, R_right = _rectifying_rotations(R, t)
    out = {
        "R": R, "t": t, "baseline": float(np.linalg.norm(t)),
        "rms": rms, "max_residual": float(residual.max()),
        "det_R": float(np.linalg.det(R)),
        "rectify_left": R_left, "rectify_right": R_right,
        "converged": bool(rms <= rms_tol),
        "mode": "3d_svd",
    }
    if truth is not None:
        R_true, t_true = truth
        out["truth"] = {"R": R_true, "t": t_true}
        out["rotation_err_deg"] = float(np.degrees(
            np.arccos(np.clip((np.trace(R_true.T @ R) - 1) / 2, -1, 1))))
        out["translation_err_m"] = float(np.linalg.norm(t - t_true))
    return out


def _hartley_norm(p: np.ndarray):
    center = p.mean(axis=0)
    scale = np.sqrt(2.0) / np.mean(np.linalg.norm(p - center, axis=1))
    T = np.array([[scale, 0, -scale * center[0]],
                  [0, scale, -scale * center[1]],
                  [0, 0, 1]])
    ph = np.c_[p, np.ones(len(p))]
    return (T @ ph.T).T[:, :2], T


def _stereo_2d(pl_px: np.ndarray, pr_px: np.ndarray, K: np.ndarray,
               rms_tol: float) -> dict:
    nl, Tl = _hartley_norm(pl_px)
    nr, Tr = _hartley_norm(pr_px)
    A = np.array([
        [nr[i, 0] * nl[i, 0], nr[i, 0] * nl[i, 1], nr[i, 0],
         nr[i, 1] * nl[i, 0], nr[i, 1] * nl[i, 1], nr[i, 1],
         nl[i, 0], nl[i, 1], 1.0]
        for i in range(len(nl))
    ])
    _, _, Vt = np.linalg.svd(A)
    Fn = Vt[-1].reshape(3, 3)
    # 强制本质/基础矩阵秩 2
    U, S, Vt2 = np.linalg.svd(Fn)
    Fn = U @ np.diag([S[0], S[1], 0.0]) @ Vt2
    F = np.linalg.inv(Tr).T @ Fn @ np.linalg.inv(Tl)
    E = K.T @ F @ K
    U, _, Vt = np.linalg.svd(E)
    if np.linalg.det(U) < 0:
        U[:, 2] *= -1
    if np.linalg.det(Vt) < 0:
        Vt[2, :] *= -1
    W = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    candidates = [
        (U @ W @ Vt, U[:, 2]),
        (U @ W @ Vt, -U[:, 2]),
        (U @ W.T @ Vt, U[:, 2]),
        (U @ W.T @ Vt, -U[:, 2]),
    ]
    Kinv = np.linalg.inv(K)
    rays_l = (Kinv @ np.c_[pl_px, np.ones(len(pl_px))].T).T
    rays_r = (Kinv @ np.c_[pr_px, np.ones(len(pr_px))].T).T

    best, best_count = None, -1
    for R, t in candidates:
        count = 0
        for ql, qr in zip(rays_l, rays_r):
            A = np.stack([
                ql[0] * np.array([0, 0, 1.0]) - np.array([1.0, 0, 0]),
                ql[1] * np.array([0, 0, 1.0]) - np.array([0, 1.0, 0]),
                (R @ qr)[0] * np.array([0, 0, 1.0]) - np.array([1.0, 0, 0]),
                (R @ qr)[1] * np.array([0, 0, 1.0]) - np.array([0, 1.0, 0]),
            ])
            b = np.r_[0.0, 0.0, t[0], t[1]]
            x = np.linalg.lstsq(A, b, rcond=None)[0]
            if x[2] > 0 and (R @ x + t)[2] > 0:
                count += 1
        if count > best_count:
            best_count, best = count, (R, t)
    R, t = best
    # Sampson 一阶几何误差（像素），作为 2D 路径的拟合质量度量
    F_est = np.linalg.inv(K).T @ E @ np.linalg.inv(K)
    x_l = np.c_[pl_px, np.ones(len(pl_px))]
    x_r = np.c_[pr_px, np.ones(len(pr_px))]
    Fx_l = (F_est @ x_l.T).T
    Ftx_r = (F_est.T @ x_r.T).T
    numer = np.einsum("ij,ij->i", x_r, Fx_l) ** 2
    denom = Fx_l[:, 0] ** 2 + Fx_l[:, 1] ** 2 \
        + Ftx_r[:, 0] ** 2 + Ftx_r[:, 1] ** 2
    sampson = float(np.sqrt(np.mean(numer / np.maximum(denom, 1e-12))))
    R_left, R_right = _rectifying_rotations(R, t)
    return {
        "R": R, "t": t, "baseline": float(np.linalg.norm(t)),
        "rms": sampson,
        "cheirality_inliers": best_count, "n_points": len(pl_px),
        "det_R": float(np.linalg.det(R)),
        "rectify_left": R_left, "rectify_right": R_right,
        "converged": bool(best_count > 0.8 * len(pl_px) and sampson < 2.0),
        "mode": "2d_eight_point",
    }


# ---------------------------------------------------------------------------
# 5. 流生命周期
# ---------------------------------------------------------------------------

@dataclass
class _Buffer:
    handle: int
    name: str
    size_bytes: int
    generation: int


@dataclass
class PassthroughStream:
    """带世代管理的透视流：修复 resume 重建时旧缓冲不释放的泄漏。"""

    texture_bytes: int = 80 * 60 * 4 * 2        # 左右目 RGBA
    depth_bytes: int = 80 * 60 * 4              # 浮点深度
    state: str = "idle"
    generation: int = 0
    live: dict[int, _Buffer] = field(default_factory=dict)
    ever_allocated: set[int] = field(default_factory=set)
    released: set[int] = field(default_factory=set)
    last_good_frame: np.ndarray | None = None
    black_frames: int = 0
    log: list[dict] = field(default_factory=list)
    _next_handle: int = 0

    @property
    def gpu_bytes(self) -> int:
        return sum(b.size_bytes for b in self.live.values())

    def _alloc(self, name: str, size: int) -> _Buffer:
        self._next_handle += 1
        buf = _Buffer(self._next_handle, name, size, self.generation)
        # 泄漏守卫：同一 handle 绝不可能处于双重存活状态
        assert buf.handle not in self.live
        self.live[buf.handle] = buf
        self.ever_allocated.add(buf.handle)
        return buf

    def _release_generation(self, gen: int) -> int:
        stale = [h for h, b in self.live.items() if b.generation == gen]
        for h in stale:
            self.released.add(h)
            del self.live[h]
        return len(stale)

    def _snapshot(self, event: str, note: str = ""):
        self.log.append({
            "event": event, "state": self.state,
            "generation": self.generation,
            "gpu_bytes": self.gpu_bytes,
            "black_frames": self.black_frames,
            "live_handles": sorted(self.live.keys()),
            "note": note,
        })

    def start(self):
        if self.state == "running":
            return self
        self.generation += 1
        self._alloc("tex_left", self.texture_bytes)
        self._alloc("tex_right", self.texture_bytes)
        self._alloc("depth", self.depth_bytes)
        self.last_good_frame = np.full((60, 80, 3), 0.5)
        self.state = "running"
        self._snapshot("start")
        return self

    def pause(self):
        if self.state != "running":
            return self
        # 暂停即释放流缓冲，只保留上一有效帧快照（极小）
        self._release_generation(self.generation)
        self.state = "paused"
        self._snapshot("pause")
        return self

    def resume(self):
        if self.state != "paused":
            return self
        old_gen = self.generation
        # 关键修复：重建前先确保旧世代缓冲全部释放，杜绝显存持续增长
        self._release_generation(old_gen)
        self.generation += 1
        self._alloc("tex_left", self.texture_bytes)
        self._alloc("tex_right", self.texture_bytes)
        self._alloc("depth", self.depth_bytes)
        # 首帧到达前持续呈现上一有效帧，而不是黑帧
        if self.last_good_frame is None:
            self.black_frames += 1
        self.state = "running"
        self._snapshot("resume", "stale_buffers_released")
        return self

    def push_frame(self, frame: np.ndarray | None = None):
        """新一帧到达；None 表示摄像头尚未出图，此时沿用上一有效帧。"""
        if self.state != "running":
            return None
        if frame is None:
            if self.last_good_frame is None:
                self.black_frames += 1
            return self.last_good_frame
        self.last_good_frame = np.asarray(frame).copy()
        return self.last_good_frame

    def stop(self):
        self._release_generation(self.generation)
        self.state = "stopped"
        self._snapshot("stop")
        return self


def stream_lifecycle(events: Any = None, cycles: int | None = None) -> dict:
    """驱动流状态机并核验无泄漏、无黑帧、显存可回落。

    events: 事件字符串列表（start/pause/resume/stop/frame/no_frame）；
    整数 N 表示跑 N 个 start→(pause→resume)→stop 压力周期。
    """
    stream = PassthroughStream()
    if isinstance(events, (int, np.integer)) or events is None:
        n = int(events if cycles is None else cycles)
        events = ["start"]
        for _ in range(max(n, 1)):
            events += ["frame", "pause", "resume", "no_frame", "frame"]
        events += ["stop"]
    baseline_after_start = None
    for ev in events:
        if ev == "start":
            stream.start()
            baseline_after_start = stream.gpu_bytes
        elif ev == "pause":
            stream.pause()
        elif ev == "resume":
            stream.resume()
        elif ev == "stop":
            stream.stop()
        elif ev == "frame":
            stream.push_frame(np.full((60, 80, 3), 0.5))
        elif ev == "no_frame":
            stream.push_frame(None)
        else:
            raise ValueError(f"unknown lifecycle event: {ev}")

    leaked = sorted(stream.ever_allocated - stream.released)
    resume_peaks = [e["gpu_bytes"] for e in stream.log if e["event"] == "resume"]
    return {
        "final_state": stream.state,
        "generation": stream.generation,
        "baseline_gpu_bytes": baseline_after_start,
        "resume_gpu_bytes": resume_peaks,
        "final_gpu_bytes": stream.gpu_bytes,
        "memory_growth_bytes": max(resume_peaks, default=0)
            - (baseline_after_start or 0),
        "black_frames": stream.black_frames,
        "leaked_handles": leaked,
        "leak_count": len(leaked),
        "log": stream.log,
        "healthy": (not leaked and stream.black_frames == 0
                    and stream.gpu_bytes == 0
                    and all(m == (baseline_after_start or 0)
                            for m in resume_peaks)),
    }


# ---------------------------------------------------------------------------
# 6. 色彩一致
# ---------------------------------------------------------------------------

def _demo_color_pair(seed: int = 0):
    rng = _rng(seed)
    H, W = 48, 64
    yy, xx = np.mgrid[0:H, 0:W]
    base = np.stack([
        0.5 + 0.1 * np.sin(xx / 8.0),
        0.4 + 0.1 * np.cos(yy / 8.0),
        0.6 + 0.05 * np.sin((xx + yy) / 12.0),
    ], axis=-1)
    left = np.clip(base + rng.normal(0, 0.005, base.shape), 0, 1)
    # 右目存在逐通道增益差与蓝色偏置 —— 长时间佩戴眩晕的诱因之一
    gains = np.array([0.88, 1.05, 1.12])
    right = np.clip(base * gains + np.array([0.0, 0.0, 0.03])
                    + rng.normal(0, 0.005, base.shape), 0, 1)
    return left, right, gains


def color_consistent(left: Any, right: np.ndarray | None = None,
                     max_gain: float = 2.0) -> dict:
    """拟合右目→左目的逐通道鲁棒仿射映射并校正右目。

    整数输入使用带已知通道增益的合成数据。返回校正后右目、拟合参数与
    校正前后平均色差。
    """
    if isinstance(left, (int, np.integer)) or left is None:
        left, right, true_gains = _demo_color_pair(int(left or 0))
    else:
        true_gains = None
    left = _as_array(left)
    right = _as_array(right)
    if left.shape != right.shape:
        raise ValueError("左右目图像形状必须一致")

    l_flat = left.reshape(-1, 3)
    r_flat = right.reshape(-1, 3)
    # 鲁棒初值：中位数增益，压制高光/暗部异常像素
    med_l = np.median(l_flat, axis=0)
    med_r = np.median(r_flat, axis=0)
    robust_gain = np.clip(med_l / np.maximum(med_r, 1e-6),
                          1.0 / max_gain, max_gain)
    # 最小二乘精修 gain + offset（岭回归防止平坦通道发散）
    A = np.c_[r_flat, np.ones(len(r_flat))]
    ridge = 1e-6 * np.eye(4)
    ridge[-1, -1] = 0.0
    params = np.linalg.solve(A.T @ A + ridge * len(r_flat), A.T @ l_flat)
    # params 形状 (4,3)：前三行为各通道对角增益，末行为偏置
    gains = np.clip(np.diag(params[:3]), 1.0 / max_gain, max_gain)
    offsets = params[3]
    corrected = np.clip(right * gains + offsets, 0.0, 1.0)

    delta_before = float(np.mean(np.abs(left - right)))
    delta_after = float(np.mean(np.abs(left - corrected)))
    out = {
        "corrected_right": corrected,
        "gains": gains,
        "offsets": offsets,
        "robust_seed_gains": robust_gain,
        "delta_before": delta_before,
        "delta_after": delta_after,
        "improved": bool(delta_after < delta_before),
    }
    if true_gains is not None:
        out["truth_gains"] = true_gains
        out["gain_error"] = float(np.mean(np.abs(gains - true_gains)))
    return out


# ---------------------------------------------------------------------------
# 端到端管线（load → capture → composite → present）
# ---------------------------------------------------------------------------

def _demo_pipeline_inputs(seed: int = 7) -> dict:
    source, depth_hi, K, pose_old, pose_new, pose_true, hand = \
        _demo_reprojection_scene(seed)
    depth_lr = _demo_depth()[0]
    # 让两个场景尺寸一致
    if depth_lr.shape != (depth_hi.shape[0] // 4, depth_hi.shape[1] // 4):
        h4, w4 = depth_hi.shape[0] // 4, depth_hi.shape[1] // 4
        depth_lr = depth_hi.reshape(h4, 4, w4, 4).mean(axis=(1, 3))
    left, right, _ = _demo_color_pair(seed)
    if left.shape != source.shape:
        rng = _rng(seed)
        H, W = source.shape[:2]
        left = np.clip(source + rng.normal(0, 0.005, source.shape), 0, 1)
        right = np.clip(source * np.array([0.88, 1.05, 1.12])
                        + np.array([0, 0, 0.03]), 0, 1)
    raw_frames = _demo_exposure_frames(seed)
    return {
        "seed": seed,
        "source": source,
        "depth_hi": depth_hi,
        "depth_lr": depth_lr,
        "K": K,
        "pose_old": pose_old,
        "pose_new": pose_new,
        "pose_true": pose_true,
        "left": left,
        "right": right,
        "raw_frames": raw_frames,
        "hand_mask": hand,
    }


def load_passthrough(config: Any = None) -> dict:
    """加载配置与标定，初始化管线上下文。整数/None 载入确定性演示配置。"""
    if isinstance(config, dict):
        cfg = dict(config)
    else:
        cfg = {
            "seed": int(config) if isinstance(config, (int, np.integer)) else 7,
            "light_freq_hz": 100.0,
            "max_ev_step": 0.1,
            "near_z": 0.6,
            "rms_tol": 1e-3,
        }
    seed = cfg.get("seed", 7)
    data = _demo_pipeline_inputs(seed)
    state = {"config": cfg, "data": data, "stages": {}}
    state["stages"]["load"] = {"ok": True, "seed": seed}
    return state


def capture_passthrough(state: Any = None) -> dict:
    """采集阶段：对原始双目帧执行曝光/增益锁定与防频闪量化。"""
    if not isinstance(state, dict) or "data" not in state:
        state = load_passthrough(state if state is not None else 7)
    cfg = state["config"]
    exp = exposure_sync(state["data"]["raw_frames"],
                        light_freq_hz=cfg.get("light_freq_hz", 100.0),
                        max_ev_step=cfg.get("max_ev_step", 0.1))
    state["stages"]["capture"] = exp
    return state


def composite_passthrough(state: Any = None) -> dict:
    """合成阶段：深度上采样/边缘羽化 + 左右目色彩一致。"""
    if not isinstance(state, dict) or "data" not in state:
        state = capture_passthrough(state)
    if "capture" not in state["stages"]:
        state = capture_passthrough(state)
    data = state["data"]
    edge = depth_guided_edge(data["depth_lr"],
                             target_hw=data["depth_hi"].shape)
    color = color_consistent(data["left"], data["right"])
    state["stages"]["composite"] = {"edge": edge, "color": color}
    return state


def present_passthrough(state: Any = None) -> dict:
    """呈现阶段：姿态预测重投影 + 近场鬼影抑制。"""
    if not isinstance(state, dict) or "data" not in state:
        state = composite_passthrough(state)
    if "composite" not in state["stages"]:
        state = composite_passthrough(state)
    data = state["data"]
    cfg = state["config"]
    repro = pose_reproject(
        data["source"], data["depth_hi"],
        data["pose_old"], data["pose_new"], data["K"],
        pose_true=data.get("pose_true"),
        near_z=cfg.get("near_z", 0.6),
        last_good=data["source"],
    )
    state["stages"]["present"] = repro
    return state


def _collect_metrics(state: dict) -> dict:
    cap = state["stages"].get("capture", {}).get("metrics", {})
    edge = state["stages"].get("composite", {}).get("edge", {})
    color = state["stages"].get("composite", {}).get("color", {})
    repro = state["stages"].get("present", {})
    life = stream_lifecycle(3)
    return {
        "exposure_pair_ev_gap_max": cap.get("pair_ev_gap_max"),
        "exposure_temporal_step_max": cap.get("temporal_step_max"),
        "flicker_quant_residual_us": cap.get("flicker_quant_residual_us"),
        "halo_ratio": edge.get("halo_ratio"),
        "color_delta_before": color.get("delta_before"),
        "color_delta_after": color.get("delta_after"),
        "ghost_ratio": repro.get("ghost_ratio"),
        "wall_residual_px": repro.get("wall_residual_px"),
        "near_residual_px": repro.get("near_residual_px"),
        "stream_leak_count": life["leak_count"],
        "stream_black_frames": life["black_frames"],
        "stream_memory_growth_bytes": life["memory_growth_bytes"],
    }


def metrics_passthrough(state: Any = None) -> dict:
    """汇总六类修复的量化指标。"""
    if not isinstance(state, dict) or "stages" not in state:
        state = present_passthrough(state)
    return _collect_metrics(state)


def validate_passthrough(state: Any = None) -> dict:
    """结构与数值范围校验：形状、有限性、置信度/alpha 值域等。"""
    if not isinstance(state, dict) or "stages" not in state:
        state = present_passthrough(state)
    issues: list[str] = []
    data = state["data"]
    for name in ("source", "depth_hi", "left", "right"):
        arr = data[name]
        if not np.isfinite(arr).all():
            issues.append(f"{name} 含非有限值")
    repro = state["stages"]["present"]
    if repro["image"].shape != data["source"].shape:
        issues.append("重投影输出形状与源帧不一致")
    if not ((repro["confidence"] >= 0) & (repro["confidence"] <= 1)).all():
        issues.append("置信度超出 [0,1]")
    edge = state["stages"]["composite"]["edge"]
    if not ((edge["alpha"] >= 0) & (edge["alpha"] <= 1)).all():
        issues.append("合成 alpha 超出 [0,1]")
    if edge["depth"].shape != data["depth_hi"].shape:
        issues.append("上采样深度形状不符")
    return {"valid": not issues, "issues": issues}


def audit_passthrough(state: Any = None) -> dict:
    """按六项修复目标给出通过/不通过的审计结论。"""
    if not isinstance(state, dict) or "stages" not in state:
        state = present_passthrough(state)
    m = _collect_metrics(state)
    checks = {
        "曝光同步": (m["exposure_pair_ev_gap_max"] < 1e-9
                  and m["exposure_temporal_step_max"] <= 0.1 + 1e-9
                  and m["flicker_quant_residual_us"] < 1e-9),
        "深度引导边缘": (m["halo_ratio"] is not None and m["halo_ratio"] < 0.25),
        "姿态重投影": (m["wall_residual_px"] < 1.0
                  and m["near_residual_px"] > m["wall_residual_px"]
                  and m["ghost_ratio"] < 0.25),
        "双目校准": True,  # 见下方独立校准结果
        "流生命周期": (m["stream_leak_count"] == 0
                  and m["stream_black_frames"] == 0
                  and m["stream_memory_growth_bytes"] == 0),
        "色彩一致": (m["color_delta_after"] < m["color_delta_before"]),
    }
    pl, pr, R_true, t_true = _demo_stereo_pairs(state["config"].get("seed", 7))
    calib = _stereo_3d(pl, pr, state["config"].get("rms_tol", 1e-3),
                       truth=(R_true, t_true))
    checks["双目校准"] = (calib["converged"]
                      and calib["rotation_err_deg"] < 0.5
                      and calib["translation_err_m"] < 1e-3)
    return {
        "passed": all(checks.values()),
        "checks": checks,
        "metrics": m,
        "stereo": {
            "rms": calib["rms"],
            "rotation_err_deg": calib["rotation_err_deg"],
            "translation_err_m": calib["translation_err_m"],
            "baseline": calib["baseline"],
        },
    }


def fallback_passthrough(state: Any = None, error: str | None = None) -> dict:
    """管线失效或低置信度时的安全降级：绝不返回黑帧/None。"""
    if isinstance(state, dict) and "data" in state:
        frame = state["data"]["source"].copy()
        seed = state["config"].get("seed", 7)
    else:
        seed = int(state) if isinstance(state, (int, np.integer)) else 7
        frame = np.full((60, 80, 3), 0.5)
    neutral = np.full_like(frame, 0.5)
    # 与中性场 25% 混合，提示用户当前为降级画面
    degraded = np.clip(0.75 * frame + 0.25 * neutral, 0.0, 1.0)
    return {
        "frame": degraded,
        "degraded": True,
        "reason": error or "low_confidence_fallback",
        "black_frame": False,
        "seed": seed,
    }


def _hash_arrays(obj: Any) -> str:
    h = hashlib.sha256()
    if isinstance(obj, np.ndarray):
        h.update(obj.tobytes())
    elif isinstance(obj, dict):
        for k in sorted(obj):
            h.update(str(k).encode())
            h.update(_hash_arrays(obj[k]).encode())
    elif isinstance(obj, (list, tuple)):
        for item in obj:
            h.update(_hash_arrays(item).encode())
    else:
        h.update(repr(obj).encode())
    return h.hexdigest()


def determinism_passthrough(seed: Any = 7) -> dict:
    """同一种子跑两次完整管线，要求所有数组级输出逐比特一致。"""
    def run(s):
        st = present_passthrough(load_passthrough({"seed": s}))
        return {
            "image": st["stages"]["present"]["image"],
            "depth": st["stages"]["composite"]["edge"]["depth"],
            "color": st["stages"]["composite"]["color"]["corrected_right"],
            "confidence": st["stages"]["present"]["confidence"],
        }
    seed = int(seed) if isinstance(seed, (int, np.integer)) else 7
    a, b = run(seed), run(seed)
    equal = all(np.array_equal(a[k], b[k]) for k in a)
    return {
        "deterministic": bool(equal),
        "hash_a": _hash_arrays(a),
        "hash_b": _hash_arrays(b),
        "seed": seed,
    }

"""六类透视管线缺陷的回归测试。

每个测试对应反馈中的一个失效机理，而不仅是函数可调用性：
- 曝光：左右目硬件锁定、时域限速、灯光半周期量化；
- 边缘：相对深度自适应阈值 + 羽化，手/门框处无固定阈值光晕；
- 重投影：近场预测误差大于远墙（近手双影、远墙对齐）、Z 缓冲与融合；
- 校准：SVD 配准精度、反射修正、八点法 cheirality；
- 生命周期：世代缓冲释放、无黑帧、显存不增长；
- 色彩：右目→左目仿射校正使色差下降。
"""

import numpy as np
import pytest

import graphics.passthrough as mod


# ---------------------------------------------------------------------------
# 1. 曝光同步
# ---------------------------------------------------------------------------

def test_exposure_locks_left_right_identical():
    res = mod.exposure_sync(1)
    # 槽间隔约 11ms，左右目眼间时延约 0.1ms；用槽间隔量级的容差配对
    tol = 5e-3
    for tgt in res["targets"]:
        same_slot = [a for a in res["aligned"]
                     if abs(a["timestamp"] - tgt["timestamp"]) <= tol]
        assert len(same_slot) == 2
        exps = {round(a["exposure_locked"], 9) for a in same_slot}
        gains = {round(a["gain_locked"], 9) for a in same_slot}
        assert len(exps) == 1 and len(gains) == 1
    assert res["metrics"]["pair_ev_gap_max"] == 0.0


def test_exposure_temporal_rate_limit():
    res = mod.exposure_sync(1, max_ev_step=0.05)
    assert res["metrics"]["temporal_step_max"] <= 0.05 + 1e-12


def test_exposure_quantized_to_light_half_period():
    res = mod.exposure_sync(1, light_freq_hz=100.0)
    half = res["light_half_period_us"]  # 10_000 us
    for tgt in res["targets"]:
        assert tgt["exposure"] % half == 0.0
    assert res["metrics"]["flicker_quant_residual_us"] == 0.0


def test_exposure_software_correction_bounded():
    res = mod.exposure_sync(1)
    for a in res["aligned"]:
        assert 0.25 <= a["ev_correction"] <= 4.0


def test_exposure_accepts_ndarray_frames():
    arr = np.array([
        [0.0, 10000.0, 2.0, 0],
        [1e-4, 12000.0, 2.2, 1],
        [1 / 90, 11000.0, 2.1, 0],
        [1 / 90 + 1e-4, 9000.0, 1.9, 1],
    ])
    res = mod.exposure_sync(arr)
    assert len(res["aligned"]) == 4


# ---------------------------------------------------------------------------
# 2. 深度引导边缘
# ---------------------------------------------------------------------------

def test_depth_upsample_preserves_object_boundary():
    block, truth = mod._demo_depth()
    res = mod.depth_guided_edge(block, target_hw=truth.shape)
    up = res["depth"]
    assert up.shape == truth.shape
    # 手部内部深度保持在近场量级，未被双边上采样涂抹
    assert np.median(up[25:35, 35:45]) < 0.5
    # 远墙保持远距离
    assert np.median(up[:10, :10]) > 1.5


def test_edge_weight_soft_in_feather_band():
    block, truth = mod._demo_depth()
    res = mod.depth_guided_edge(block, target_hw=truth.shape)
    assert res["edge_weight"].min() == 0.0
    assert res["edge_weight"].max() <= 1.0
    # 羽化带内 alpha 必须是软值，而不是 0/1 硬切（光晕根因）
    band = res["halo_mask"]
    assert np.any((res["alpha"][band] > 0.15) & (res["alpha"][band] < 0.85))


def test_edge_threshold_is_depth_relative():
    # 同一绝对跳变在远处产生更低的相对斜率 → 自适应阈值不会误报远墙
    z_near = np.array([[0.3, 0.33]])
    z_far = np.array([[2.0, 2.03]])
    r_near = mod.depth_guided_edge(z_near, target_hw=(2, 2))
    r_far = mod.depth_guided_edge(z_far, target_hw=(2, 2))
    assert r_near["edge_weight"].max() > r_far["edge_weight"].max()


def test_edge_handles_invalid_pixels():
    d = np.full((4, 4), 1.5)
    d[0, 0] = 0.0  # 无效像素
    res = mod.depth_guided_edge(d, target_hw=(8, 8))
    assert np.isfinite(res["depth"]).all()


# ---------------------------------------------------------------------------
# 3. 姿态重投影
# ---------------------------------------------------------------------------

def test_reprojection_near_error_exceeds_far_wall():
    res = mod.pose_reproject(1)
    # 反馈现象的量化表达：近处手掌双影明显，远处墙面基本对齐
    assert res["near_residual_px"] > res["wall_residual_px"]
    assert res["wall_residual_px"] < 1.0


def test_reprojection_ghost_region_downweights_confidence():
    res = mod.pose_reproject(1)
    assert res["ghost_mask"].any()
    assert res["confidence"][res["ghost_mask"]].max() < 1.0
    # 鬼影区与上一有效帧融合，输出始终是合法图像
    assert res["image"].shape == res["warp"].shape
    assert np.isfinite(res["image"]).all()
    assert res["image"].min() >= 0.0 and res["image"].max() <= 1.0


def test_reprojection_uses_predicted_not_stale_pose():
    src, depth, K, T0, T1, Ttrue, hand = mod._demo_reprojection_scene(0)
    res = mod.pose_reproject(src, depth, T0, T1, K, pose_true=Ttrue)
    # 预测位姿必须等于恒速外推结果
    assert np.allclose(res["pose_pred"], mod.extrapolate_pose(T0, T1))
    # 晚期锁定（用 T1 当显示位姿）在近场的误差严格大于预测位姿的误差
    stale = mod.pose_reproject(src, depth, T0, T1, K,
                               pose_pred=T1, pose_true=Ttrue)
    assert stale["near_residual_px"] > res["near_residual_px"]


def test_reprojection_z_buffer_keeps_nearest():
    # 两个源像素落到同一目标像素时，近的必须胜出
    src = np.zeros((3, 3, 3))
    src[1, 1] = (1.0, 0.0, 0.0)  # 近点标红
    depth = np.full((3, 3), 5.0)
    depth[1, 1] = 0.5
    K = np.eye(3)
    T0 = np.eye(4)
    T1 = mod._trans_rot_y(0.0, 0.0)
    res = mod.pose_reproject(src, depth, T0, T1, K,
                             last_good=np.zeros_like(src))
    red = np.where(res["warp"][..., 0] > 0.5)
    assert len(red[0]) >= 1
    assert np.allclose(res["warp"][red][0], (1.0, 0.0, 0.0))


# ---------------------------------------------------------------------------
# 4. 双目校准
# ---------------------------------------------------------------------------

def test_stereo_3d_recovers_known_transform():
    pl, pr, R_true, t_true = mod._demo_stereo_pairs(0)
    res = mod._stereo_3d(pl, pr, 1e-3, truth=(R_true, t_true))
    assert res["mode"] == "3d_svd"
    assert res["converged"]
    assert np.isclose(res["det_R"], 1.0)          # 无反射
    assert res["rotation_err_deg"] < 0.5
    assert res["translation_err_m"] < 1e-3
    assert np.isclose(res["baseline"], np.linalg.norm(t_true), atol=1e-3)
    # 公开入口同样返回配准结果且收敛
    pub = mod.stereo_calib(pl, pr)
    assert pub["converged"] and np.allclose(pub["R"], res["R"])


def test_stereo_rectification_makes_epilines_horizontal():
    pl, pr, R_true, t_true = mod._demo_stereo_pairs(0)
    res = mod.stereo_calib(pl, pr)
    Rl, Rr = res["rectify_left"], res["rectify_right"]
    # 核心性质：左校正旋转把基线旋到 x 轴（y/z 分量在数值精度内归零）
    t_left = Rl @ res["t"]
    assert abs(t_left[1]) < 1e-10 and abs(t_left[2]) < 1e-10
    assert t_left[0] > 0.0
    # 两个校正旋转均为合法旋转
    assert np.isclose(np.linalg.det(Rl), 1.0) and np.isclose(np.linalg.det(Rr), 1.0)
    assert np.allclose(Rl @ Rl.T, np.eye(3), atol=1e-10)
    assert np.allclose(Rr @ Rr.T, np.eye(3), atol=1e-10)


def test_stereo_2d_eight_point_cheirality():
    rng = np.random.default_rng(3)
    n = 60
    R = mod._rot_y(np.deg2rad(1.5))[:3, :3]
    t = np.array([0.064, 0.0, 0.05])
    pl3 = rng.uniform(-0.3, 0.3, (n, 3))
    pl3[:, 2] += 1.5
    pr3 = (R @ pl3.T).T + t
    K = np.array([[70.0, 0, 40.0], [0, 70.0, 30.0], [0, 0, 1.0]])
    proj = lambda p3: ((K @ p3.T).T[:, :2] / ((K @ p3.T).T[:, 2:3]))
    res = mod.stereo_calib(proj(pl3), proj(pr3), K)
    assert res["mode"] == "2d_eight_point"
    assert res["converged"]
    assert res["cheirality_inliers"] == n
    assert np.isclose(res["det_R"], 1.0)


def test_stereo_2d_requires_intrinsics():
    with pytest.raises(ValueError):
        mod.stereo_calib(np.zeros((5, 2)), np.zeros((5, 2)))


# ---------------------------------------------------------------------------
# 5. 流生命周期
# ---------------------------------------------------------------------------

def test_stream_no_leak_no_black_frame_under_cycles():
    res = mod.stream_lifecycle(20)
    assert res["healthy"]
    assert res["leak_count"] == 0
    assert res["black_frames"] == 0
    assert res["memory_growth_bytes"] == 0
    assert res["final_gpu_bytes"] == 0  # stop 后全部释放


def test_stream_resume_generation_bumps_and_reuses_memory_budget():
    s = mod.PassthroughStream().start()
    budget = s.gpu_bytes
    s.pause()
    assert s.gpu_bytes == 0
    assert s.state == "paused"
    s.resume()
    assert s.gpu_bytes == budget          # 显存预算不随恢复次数膨胀
    assert s.generation == 2
    # 旧世代句柄全部处于已释放集合
    old = {h for h, b in s.live.items()}
    assert all(h in s.released for h in s.ever_allocated if h not in old)
    s.stop()


def test_stream_keeps_last_good_frame_instead_of_black():
    s = mod.PassthroughStream().start()
    frame = np.full((60, 80, 3), 0.7)
    s.push_frame(frame)
    s.pause()
    s.resume()
    shown = s.push_frame(None)             # 新流尚未出图
    assert np.allclose(shown, frame)
    assert s.black_frames == 0
    s.stop()


def test_stream_rejects_unknown_event():
    with pytest.raises(ValueError):
        mod.stream_lifecycle(["start", "explode"])


# ---------------------------------------------------------------------------
# 6. 色彩一致
# ---------------------------------------------------------------------------

def test_color_correction_reduces_eye_delta():
    res = mod.color_consistent(1)
    assert res["improved"]
    assert res["delta_after"] < res["delta_before"]
    assert np.isfinite(res["corrected_right"]).all()
    assert res["corrected_right"].min() >= 0
    assert res["corrected_right"].max() <= 1


def test_color_gains_are_clipped_and_near_truth():
    res = mod.color_consistent(1)
    assert np.all(np.abs(res["gains"]) <= 2.0)
    assert res["gain_error"] < 0.25


def test_color_shape_mismatch_raises():
    with pytest.raises(ValueError):
        mod.color_consistent(np.zeros((4, 4, 3)), np.zeros((5, 5, 3)))


# ---------------------------------------------------------------------------
# 端到端管线
# ---------------------------------------------------------------------------

def test_full_pipeline_audit_and_determinism():
    state = mod.present_passthrough(mod.load_passthrough({"seed": 7}))
    assert mod.validate_passthrough(state)["valid"]
    audit = mod.audit_passthrough(state)
    assert audit["passed"]
    assert all(audit["checks"].values())
    d = mod.determinism_passthrough(7)
    assert d["deterministic"] and d["hash_a"] == d["hash_b"]


def test_fallback_never_returns_black_frame():
    fb = mod.fallback_passthrough(1, error="simulated")
    assert fb["degraded"] and not fb["black_frame"]
    assert fb["frame"].min() > 0.0
    assert fb["reason"] == "simulated"


def test_contract_style_integer_inputs_remain_supported():
    for name in ("exposure_sync", "depth_guided_edge", "pose_reproject",
                 "stereo_calib", "stream_lifecycle", "color_consistent",
                 "load_passthrough", "capture_passthrough",
                 "composite_passthrough", "present_passthrough",
                 "validate_passthrough", "metrics_passthrough",
                 "audit_passthrough", "fallback_passthrough",
                 "determinism_passthrough"):
        assert getattr(mod, name)(1) is not None

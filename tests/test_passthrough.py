import pytest
import graphics.passthrough as mod

CASES = [
    ("exposure_sync", (1,)),
    ("depth_guided_edge", (1,)),
    ("pose_reproject", (1,)),
    ("stereo_calib", (1,)),
    ("stream_lifecycle", (1,)),
    ("color_consistent", (1,)),
    ("load_passthrough", (1,)),
    ("capture_passthrough", (1,)),
    ("composite_passthrough", (1,)),
    ("present_passthrough", (1,)),
    ("validate_passthrough", (1,)),
    ("metrics_passthrough", (1,)),
    ("audit_passthrough", (1,)),
    ("fallback_passthrough", (1,)),
    ("determinism_passthrough", (1,)),
]

@pytest.mark.parametrize("fn_name,args", CASES)
def test_contract(fn_name, args):
    fn = getattr(mod, fn_name)
    assert fn(*args) is not None

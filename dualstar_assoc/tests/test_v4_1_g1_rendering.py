"""Exercise renderer contracts without legacy payloads or a real batch."""

from dataclasses import astuple, replace

import numpy as np
import pytest

from audit_v4_1_g1_render_wiring import CASES, _fixture
import v4_1_g1_rendering as render
import v4_1_g1_sampling as sampling


@pytest.fixture(scope="module")
def fixed_streams():
    rows, streams, count = _fixture()
    assert count == 240
    return rows, streams


@pytest.mark.parametrize("n,index,km", CASES)
def test_fixed_streams_bind_preceding_recipe(fixed_streams, n, index, km):
    rows, streams = fixed_streams
    slot = sampling.Slot(n, index)
    row = rows[slot]
    assert row.baseline_km == km
    a, b = (render.camera_streams(row, side) for side in ("A", "B"))
    assert {"A": a, "B": b} == streams[slot]
    sampling.verify_separate_streams((*astuple(a), *astuple(b)), ())
    assert (a.local_id, b.local_id) == (row.seeds.local_id_a, row.seeds.local_id_b)


def test_camera_noise_parents_and_identity_domains_do_not_cross(fixed_streams):
    rows, streams = fixed_streams
    slot = sampling.Slot(6, 0)
    row = rows[slot]
    original = streams[slot]["A"]
    noise_only = replace(row, seeds=replace(row.seeds, noise_a=153))
    changed = render.camera_streams(noise_only, "A")
    assert changed.shot != original.shot and changed.read != original.read
    assert changed.local_id == original.local_id
    assert render.camera_streams(noise_only, "B") == streams[slot]["B"]
    identity_only = replace(row, seeds=replace(row.seeds, local_id_a=193))
    assert render.camera_streams(identity_only, "A") == replace(original, local_id=193)
    assert render.camera_streams(identity_only, "B") == streams[slot]["B"]


@pytest.mark.parametrize("rows,upstream,excluded", [
    ((render.CameraStreams(1, 1, 9),), (), ()),
    ((render.CameraStreams(1, 2, 9), render.CameraStreams(3, 1, 8)), (), ()),
    ((render.CameraStreams(1, 2, 9),), (2,), ()),
    ((render.CameraStreams(1, 2, 9),), (), (1,)),
])
def test_noise_collision_against_streams_or_reservations_rejected(rows, upstream, excluded):
    with pytest.raises(sampling.SamplingConflict):
        render.verify_render_streams(rows, upstream, excluded)


def test_sensor_consumes_exact_mechanisms_and_preserves_clipping_order():
    calls = []
    expected = np.array([[5., 12., .5, 21.]])

    class Shot:
        def poisson(self, frame):
            assert frame is expected
            calls.append("shot")
            return np.array([[2, 10, 3, 11]])

    class Read:
        def normal(self, mean, std, shape):
            assert (mean, std, shape) == (0, 3., (1, 4))
            calls.append("read")
            return np.array([[-6., 0., 130., 1.]])

    camera = dict(full_well_e=10., read_noise_e_rms=3., gain_e_per_dn=1., bias_dn=1., adc_bits=7)
    pixels, saturation = render._sensor_frame(expected, camera, shot_rng=Shot(), read_rng=Read())
    # The last pixel clips charge 11 to 10, then adds read error 1 and bias 1.
    assert pixels.dtype == np.uint16 and pixels.tolist() == [[0, 11, 127, 12]]
    assert calls == ["shot", "read"] and saturation == [2, 2, 1, 1]


@pytest.mark.parametrize("times", [[], [1.], [2., 0.], [0., 0.], [float("nan")], [122.], [[0., 2.]]])
def test_invalid_control_times_rejected_before_projection(times):
    with pytest.raises(ValueError, match="midpoints"):
        render.render_control_camera(None, {}, "A", times, streams=render.CameraStreams(1, 2, 3))


@pytest.mark.parametrize("side,streams", [("C", render.CameraStreams(1, 2, 3)), ("B", None), ("A", (1, 2, 3))])
def test_no_fallback_for_missing_or_invalid_streams(side, streams):
    with pytest.raises(ValueError, match="explicit"):
        render.render_control_camera(None, {}, side, [0.], streams=streams)


def test_local_id_stream_cannot_share_sensor_stream():
    with pytest.raises(sampling.SamplingConflict):
        render.render_control_camera(None, {}, "B", [0.], streams=render.CameraStreams(1, 2, 2))

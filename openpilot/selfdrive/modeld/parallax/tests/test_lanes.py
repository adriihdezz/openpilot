"""The head's own lane lines and road edges (UI only) and the blind-spot inputs: values, no effect on controls, UI fallback."""
import multiprocessing
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from openpilot.selfdrive.modeld.parallax.heads import head as head_module
from openpilot.selfdrive.modeld.parallax.tests.test_can import replay_can
from openpilot.selfdrive.modeld.parallax.tests.test_modeld import simulated_messages
from openpilot.selfdrive.modeld.parallax.tests.test_plan import SPEED, fixture_args

N = len(head_module.LANE_DISTANCES)


def test_head_lanes():
  model = head_module.Head()
  assert model.has_lanes and model.lanes() is None
  for case in range(3):
    model.predict(*fixture_args(case))
    lanes = model.lanes()
    shapes = {"lane_y": (4, N), "lane_std": (4, N), "lane_prob": (4,), "edge_y": (2, N), "edge_std": (2, N)}
    assert {k: v.shape for k, v in lanes.items()} == shapes
    assert all(v.dtype == np.float32 and np.isfinite(v).all() for v in lanes.values())
    assert (lanes["lane_std"] > 0).all() and (lanes["edge_std"] > 0).all()
    assert ((lanes["lane_prob"] > 0) & (lanes["lane_prob"] < 1)).all()


def test_lanes_leave_driving_outputs():
  model = head_module.Head()
  without = {k: v for k, v in head_module.weights().items() if not k.startswith(("lanedec.", "lane_norm_"))}
  with patch.object(head_module, "weights", return_value=without):
    plain = head_module.Head()
  assert not plain.has_lanes
  for case in range(3):
    args = fixture_args(case)
    np.testing.assert_array_equal(model.predict(*args), plain.predict(*args))
    np.testing.assert_array_equal(model.path(SPEED), plain.path(SPEED))
    assert plain.lanes() is None


def test_blindspot_reaches_the_lamp_token():
  # the two flags are lamp columns 5 and 6 of each motion token; with them off the input is the old five columns plus zeros
  model = head_module.Head()
  args = list(fixture_args(1))
  args[2] = args[2].copy()
  args[2][:, 5:] = 0.
  off = model.predict(*args)
  args[2][:, 5] = 1.
  left = model.predict(*args)
  assert np.isfinite(left).all() and not np.array_equal(off, left)


def blindspot_messages(left, right):
  with patch("openpilot.selfdrive.modeld.parallax.tests.test_modeld.SimpleNamespace",
             lambda **kw: SimpleNamespace(**{**kw, "leftBlindspot": left, "rightBlindspot": right})):
    return list(simulated_messages())


def test_modeld_reads_blindspot():
  # carState's flags go through modeld into the head: the published action moves, and only when a flag is set
  off, again, on = blindspot_messages(False, False), blindspot_messages(False, False), blindspot_messages(True, False)
  actions = [[(m.modelV2.action.desiredCurvature, m.modelV2.action.desiredAcceleration) for m, _ in run] for run in (off, again, on)]
  assert actions[0] == actions[1]
  assert actions[0][-1] != actions[2][-1]


def test_modeld_publishes_lanes():
  for i, (model, _) in enumerate(simulated_messages()):
    lanes = model.modelV2.parallaxLanes
    if i < 30:
      assert len(lanes.x) == 0
      continue
    np.testing.assert_allclose(list(lanes.x), head_module.LANE_DISTANCES)
    assert len(lanes.laneY) == len(lanes.laneStd) == 4 * N and len(lanes.laneProbs) == 4
    assert len(lanes.edgeY) == len(lanes.edgeStd) == 2 * N
    assert np.isfinite(np.r_[lanes.laneY, lanes.laneStd, lanes.laneProbs, lanes.edgeY, lanes.edgeStd]).all()
  assert all(len(model.modelV2.parallaxLanes.x) == 0 for model, _ in simulated_messages(parallax=False))


def test_lanes_field_leaves_controls():
  # the planner, controls and CAN packer give the same output with the lanes field present or cleared
  present = list(simulated_messages())
  assert any(len(model.modelV2.parallaxLanes.x) for model, _ in present)
  cleared = []
  for model, driving in present:
    copy = model.copy()
    copy.modelV2.init("parallaxLanes")
    cleared.append((copy, driving))
  speeds = np.full(len(present), SPEED)
  records = replay_can(present, speeds)
  assert all(len(frames) for frames in records.values())
  assert records == replay_can(cleared, speeds)


def lanes_of(x, lane_y, lane_probs, edge_y, edge_std):
  return SimpleNamespace(x=x, laneY=lane_y, laneStd=[.1] * len(lane_y), laneProbs=lane_probs, edgeY=edge_y, edgeStd=edge_std)


def renderer_checks():
  # the UI module starts raylib on import, keep that out of the test process
  from openpilot.selfdrive.ui.onroad.model_renderer import ModelRenderer

  def with_big_lines():
    renderer = ModelRenderer()
    x = 192. * (np.arange(33) / 32) ** 2
    for i, line in enumerate(renderer._lane_lines):
      line.raw_points = np.column_stack((x, np.full_like(x, (i - 1.5) * 3.5), np.full_like(x, 1.2))).astype(np.float32)
    for i, edge in enumerate(renderer._road_edges):
      edge.raw_points = np.column_stack((x, np.full_like(x, (i - .5) * 12.), np.full_like(x, 1.2))).astype(np.float32)
    renderer._lane_line_probs = np.full(4, .9, np.float32)
    renderer._road_edge_stds = np.full(2, .3, np.float32)
    return renderer

  x = [0., 6.75, 18.75, 36.75, 60.75]
  good = lanes_of(x, [-5.] * 5 + [-1.8] * 5 + [1.7] * 5 + [5.] * 5, [.2, .8, .9, .3], [-6.] * 5 + [6.] * 5, [.5] * 10)
  renderer = with_big_lines()
  renderer._use_parallax_lanes(good)
  for line, y in zip(renderer._lane_lines + renderer._road_edges, [-5., -1.8, 1.7, 5., -6., 6.], strict=True):
    assert line.raw_points[-1, 0] <= 60.75 and line.raw_points[0, 0] == 0.
    np.testing.assert_allclose(line.raw_points[:, 1], y, atol=1e-5)
    np.testing.assert_allclose(line.raw_points[:, 2], 1.2)
  np.testing.assert_allclose(renderer._lane_line_probs, [.2, .8, .9, .3])
  np.testing.assert_allclose(renderer._road_edge_stds, [.5, .5])

  # missing, NaN, mismatched or out-of-order fields keep Big's lines
  bad = [lanes_of([], [], [], [], []), lanes_of(x, [np.nan] * 20, [.5] * 4, [0.] * 10, [.5] * 10),
         lanes_of(x, [0.] * 19, [.5] * 4, [0.] * 10, [.5] * 10), lanes_of(x, [0.] * 20, [.5] * 3, [0.] * 10, [.5] * 10),
         lanes_of(x[::-1], [0.] * 20, [.5] * 4, [0.] * 10, [.5] * 10), lanes_of(x, [0.] * 20, [.5] * 4, [0.] * 10, [np.inf] * 10)]
  for lanes in bad:
    renderer = with_big_lines()
    big = [line.raw_points.copy() for line in renderer._lane_lines + renderer._road_edges]
    renderer._use_parallax_lanes(lanes)
    for line, points in zip(renderer._lane_lines + renderer._road_edges, big, strict=True):
      np.testing.assert_array_equal(line.raw_points, points)
    np.testing.assert_allclose(renderer._lane_line_probs, .9)
  # no Big lines yet: nothing to take the distances and heights from
  renderer = ModelRenderer()
  renderer._use_parallax_lanes(good)
  assert all(line.raw_points.shape == (0, 3) for line in renderer._lane_lines)

  # modelV2 messages without the field (warm-up) and with it, through the renderer's normal update
  for model, _ in list(simulated_messages())[29:32]:
    renderer = ModelRenderer()
    renderer._update_raw_points(model.modelV2)
    lines = len(model.modelV2.parallaxLanes.x)
    far = renderer._lane_lines[1].raw_points[-1, 0]
    assert far <= 60.75 if lines else far == model.modelV2.laneLines[1].x[-1]


def test_renderer():
  process = multiprocessing.get_context("spawn").Process(target=renderer_checks)
  process.start()
  process.join(60)
  assert process.exitcode == 0

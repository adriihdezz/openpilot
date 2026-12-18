"""The head's own plan: its values, that it leaves the driving outputs and controls alone, and that the UI falls back safely."""
import multiprocessing
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from openpilot.selfdrive.modeld.parallax.heads import head as head_module
from openpilot.selfdrive.modeld.parallax.heads.geometry import from_grid, make_cells
from openpilot.selfdrive.modeld.parallax.tests.test_can import replay_can
from openpilot.selfdrive.modeld.parallax.tests.test_head import fixture
from openpilot.selfdrive.modeld.parallax.tests.test_modeld import simulated_messages

HORIZONS = [0.25, 0.5, 1., 1.5, 2., 3., 4., 6.]
SPEED = 8.5
# x, y, speed, accel, heading at HORIZONS for the three test_head fixtures at 8.5 m/s, from the packaged head
PLAN_REFERENCE = [
  [
    [2.0646, -0.0019, 8.0691, -1.1609, -0.2234],
    [4.0546, -0.0266, 7.8902, -0.7545, -0.5997],
    [7.8926, -0.1907, 7.8481, 0.0928, -2.6894],
    [11.9147, -0.3538, 8.0178, 0.5412, -3.5056],
    [16.1318, -0.7574, 8.2338, 0.1549, -4.6443],
    [24.5657, -0.9700, 8.1295, -0.5417, 0.1361],
    [32.5209, 0.0836, 7.2847, -1.1876, 6.1472],
    [41.0299, 2.1807, 3.4284, -2.0939, 8.0362],
  ],
  [
    [2.0617, -0.0102, 8.0184, -1.6421, -0.7968],
    [4.0277, -0.0439, 7.7158, -1.7386, -1.9571],
    [7.6753, -0.2178, 6.9143, -1.4677, -4.7657],
    [10.9181, -0.3915, 6.1819, -1.2270, -6.5130],
    [14.1337, -0.7569, 5.6534, -1.0329, -8.7605],
    [20.0055, -0.9846, 5.1728, -0.3854, -8.4878],
    [25.6419, -1.2703, 4.6667, 0.1970, -4.0424],
    [34.2970, 1.1096, 5.8193, 0.9380, 3.3408],
  ],
  [
    [2.1003, -0.0036, 8.3425, -0.2634, 0.3212],
    [4.1809, -0.0033, 8.3603, 0.0936, 0.8910],
    [8.3997, -0.0029, 8.5760, 0.6379, 1.5167],
    [12.7522, -0.0247, 9.1696, 1.1641, 3.0328],
    [17.6127, 0.0117, 9.7654, 1.1461, 2.0722],
    [27.9421, 0.0603, 10.7538, 1.2137, -0.0022],
    [39.8224, 0.0692, 12.0892, 1.4213, -2.7704],
    [66.2644, -1.3205, 13.9960, 0.3145, -6.1596],
  ],
]


def fixture_args(case):
  base, raw, early, delta = fixture(case)
  occ = np.stack([from_grid(grid) for grid in raw])
  cells = make_cells(early, occ, delta)
  return (*base[:-1], cells[0], base[-1])


def test_head_plan():
  model = head_module.Head()
  assert model.path(SPEED) is None
  for case, expected in enumerate(PLAN_REFERENCE):
    model.predict(*fixture_args(case))
    plan = model.path(SPEED)
    assert plan.shape == (len(HORIZONS), 6) and plan.dtype == np.float32
    np.testing.assert_array_equal(plan[:, 0], np.float32(HORIZONS))
    np.testing.assert_allclose(plan[:, 1:], expected, atol=.002)


def test_plan_leaves_driving_outputs():
  model = head_module.Head()
  without = {k: v for k, v in head_module.weights().items() if not k.startswith("plan_")}
  with patch.object(head_module, "weights", return_value=without):
    plain = head_module.Head()
  assert model.has_plan and not plain.has_plan
  for case in range(3):
    args = fixture_args(case)
    np.testing.assert_array_equal(model.predict(*args), plain.predict(*args))
    assert plain.path(SPEED) is None


def test_modeld_publishes_plan():
  for i, (model, _) in enumerate(simulated_messages()):
    plan = model.modelV2.parallaxPlan
    if i < 30:
      assert len(plan.x) == 0
      continue
    np.testing.assert_allclose(list(plan.t), HORIZONS)
    values = np.array([plan.x, plan.y, plan.speed, plan.accel, plan.heading])
    assert values.shape == (5, len(HORIZONS)) and np.isfinite(values).all()
    assert (np.diff(plan.x) > 0).all()
  assert all(len(model.modelV2.parallaxPlan.x) == 0 for model, _ in simulated_messages(parallax=False))


def test_plan_field_leaves_controls():
  # the planner, controls and CAN packer give the same output with the plan field present or cleared
  present = list(simulated_messages())
  assert any(len(model.modelV2.parallaxPlan.x) for model, _ in present)
  cleared = []
  for model, driving in present:
    copy = model.copy()
    copy.modelV2.init("parallaxPlan")
    assert len(copy.modelV2.parallaxPlan.x) == 0
    cleared.append((copy, driving))
  speeds = np.full(len(present), SPEED)
  records = replay_can(present, speeds)
  assert all(len(frames) for frames in records.values())
  assert records == replay_can(cleared, speeds)


def renderer_with_big_path(renderer_class):
  renderer = renderer_class()
  x = np.linspace(0., 80., 33)
  renderer._path.raw_points = np.column_stack((x, np.zeros_like(x), np.full_like(x, .1))).astype(np.float32)
  renderer._acceleration_x = np.zeros(33, np.float32)
  return renderer


def plan_of(x, y, accel, t=None):
  return SimpleNamespace(t=HORIZONS[:len(x)] if t is None else t, x=x, y=y, accel=accel)


def renderer_checks():
  # the UI module starts raylib on import, keep that out of the test process: a later forked UI process can crash on it
  from openpilot.selfdrive.ui.onroad.model_renderer import PARALLAX_PATH_POINTS, ModelRenderer, monotone_cubic

  # the curve goes through every point and stays between neighbouring points, also around a sharp corner
  t = np.array([0., .25, .5, 1., 1.5, 2., 3., 4., 6.])
  corner = np.array([0., .1, .3, 1., 3., 3.2, 3.2, 1., 0.])
  np.testing.assert_allclose(monotone_cubic(t, corner, t), corner, atol=1e-12)
  dense = np.linspace(0., 6., 601)
  curve = monotone_cubic(t, corner, dense)
  i = np.clip(np.searchsorted(t, dense, side='right') - 1, 0, len(t) - 2)
  assert (curve >= np.minimum(corner[i], corner[i + 1]) - 1e-9).all() and (curve <= np.maximum(corner[i], corner[i + 1]) + 1e-9).all()

  # a valid plan replaces Big's points: a smooth curve from the frame's own point to the plan's last point, on Big's road height
  renderer = renderer_with_big_path(ModelRenderer)
  renderer._use_parallax_plan(plan_of([2., 4., 8., 12.], [0., .1, .3, .6], [.1, .2, .2, .1]))
  points = renderer._path.raw_points
  assert points.shape == (PARALLAX_PATH_POINTS, 3)
  np.testing.assert_allclose(points[[0, -1], :2], [[0., 0.], [12., .6]], atol=1e-6)
  assert (np.diff(points[:, 0]) >= 0).all() and (np.diff(points[:, 1]) >= -1e-6).all()
  np.testing.assert_allclose(points[:, 2], .1)
  assert len(renderer._acceleration_x) == PARALLAX_PATH_POINTS
  np.testing.assert_allclose(renderer._acceleration_x[[0, -1]], [.1, .1], atol=1e-6)

  # missing, NaN, inf, mismatched or out-of-order plans keep Big's path
  bad = [plan_of([], [], []), plan_of([2., np.nan], [0., 0.], [0., 0.]), plan_of([2., 4.], [0., np.inf], [0., 0.]),
         plan_of([2., 4.], [0.], [0., 0.]), plan_of([2., 4.], [0., 0.], [0.]), plan_of([2., 4.], [0., 0.], [0., 0.], t=[.25]),
         plan_of([2., 4.], [0., 0.], [0., 0.], t=[.5, .5]), plan_of([2., 4.], [0., 0.], [0., 0.], t=[.25, np.nan])]
  for plan in bad:
    renderer = renderer_with_big_path(ModelRenderer)
    big = renderer._path.raw_points.copy()
    renderer._use_parallax_plan(plan)
    np.testing.assert_array_equal(renderer._path.raw_points, big)
  # no Big path yet: nothing to take the height from, keep the empty path
  renderer = ModelRenderer()
  renderer._use_parallax_plan(plan_of([2.], [0.], [0.]))
  assert renderer._path.raw_points.shape == (0, 3)

  # modelV2 messages without the field (warm-up) and with it, through the renderer's normal update
  for model, _ in list(simulated_messages())[29:32]:
    renderer = ModelRenderer()
    renderer._update_raw_points(model.modelV2)
    plan_points = len(model.modelV2.parallaxPlan.x)
    assert len(renderer._path.raw_points) == (PARALLAX_PATH_POINTS if plan_points else len(model.modelV2.position.x))


def test_renderer():
  process = multiprocessing.get_context("spawn").Process(target=renderer_checks)
  process.start()
  process.join(60)
  assert process.exitcode == 0

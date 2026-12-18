import numpy as np
import pytest
import torch

import quadrants as qd

import genesis as gs
import genesis.engine.solvers.rigid.rigid_solver as rigid_solver
import genesis.utils.geom as gu
from genesis.engine.render_context import Lines
from genesis.engine.solvers.rigid.constraint import monolith_amdgpu
from genesis.engine.solvers.rigid.constraint.data import ConstraintState
from genesis.engine.solvers.rigid.data import RigidConfig, RigidInfo
from genesis.recorders.trajectory import TRAJECTORY_FORMAT, Trajectory
from genesis.utils.misc import qd_to_numpy, tensor_to_array

from ..utils.assertions import assert_allclose, assert_equal


@pytest.mark.required
@pytest.mark.parametrize("n_envs, batched", [(0, False), (2, True)])
def test_equality_joint_scaling(show_viewer, scaled_mjcf_joint_equalities, n_envs, batched, tol):
    scene = gs.Scene(
        rigid_options=gs.options.RigidOptions(
            batch_joints_info=batched,
            batch_dofs_info=batched,
        ),
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(0.15, -0.75, 4.0),
            camera_lookat=(0.15, -0.75, 0.0),
            camera_up=(0.0, 1.0, 0.0),
        ),
        show_viewer=show_viewer,
    )
    SCALE = 2.0
    entity = scene.add_entity(
        gs.morphs.MJCF(
            file=scaled_mjcf_joint_equalities,
            scale=SCALE,
        ),
    )
    scene.build(n_envs=n_envs)

    COEFFICIENTS = (0.2, 0.4, -0.3, 0.2, -0.1)
    DRIVER_POSITION = 0.5
    FOLLOWER_POSITION = (
        COEFFICIENTS[0]
        + COEFFICIENTS[1] * DRIVER_POSITION
        + COEFFICIENTS[2] * DRIVER_POSITION**2
        + COEFFICIENTS[3] * DRIVER_POSITION**3
        + COEFFICIENTS[4] * DRIVER_POSITION**4
    )
    JOINT_PAIRS = (
        ("hinge_hinge", "hinge", "hinge"),
        ("slide_slide", "slide", "slide"),
        ("slide_hinge", "slide", "hinge"),
        ("hinge_slide", "hinge", "slide"),
    )
    TARGET_POSITION = 0.25
    UNRELATED_POSITION = 1.0
    qpos = entity.get_qpos()
    for name, driver_type, follower_type in JOINT_PAIRS:
        (i_driver_q,) = entity.get_joint(f"{name}_driver").qs_idx_local
        (i_follower_q,) = entity.get_joint(f"{name}_follower").qs_idx_local
        qpos[..., i_driver_q] = DRIVER_POSITION * (SCALE if driver_type == "slide" else 1.0)
        qpos[..., i_follower_q] = FOLLOWER_POSITION * (SCALE if follower_type == "slide" else 1.0)
    (i_target_q,) = entity.get_joint("target").qs_idx_local
    (i_unrelated_q,) = entity.get_joint("unrelated").qs_idx_local
    qpos[..., i_target_q] = TARGET_POSITION * SCALE
    qpos[..., i_unrelated_q] = UNRELATED_POSITION * SCALE
    entity.set_qpos(qpos)
    scene.step()

    qpos = entity.get_qpos()
    for name, driver_type, follower_type in JOINT_PAIRS:
        (i_driver_q,) = entity.get_joint(f"{name}_driver").qs_idx_local
        (i_follower_q,) = entity.get_joint(f"{name}_follower").qs_idx_local
        driver_scale = SCALE if driver_type == "slide" else 1.0
        follower_scale = SCALE if follower_type == "slide" else 1.0
        driver_position = qpos[..., i_driver_q] / driver_scale
        expected_follower_position = (
            COEFFICIENTS[0]
            + COEFFICIENTS[1] * driver_position
            + COEFFICIENTS[2] * driver_position**2
            + COEFFICIENTS[3] * driver_position**3
            + COEFFICIENTS[4] * driver_position**4
        )
        assert_allclose(qpos[..., i_follower_q] / follower_scale, expected_follower_position, tol=tol)

    assert_allclose(qpos[..., i_target_q] / SCALE, TARGET_POSITION, tol=tol)
    assert_allclose(qpos[..., i_unrelated_q] / SCALE, UNRELATED_POSITION, tol=tol)


@pytest.mark.required
def test_weld_and_connect(connected_boxes, show_viewer, tol):
    CUBE_POS = (0.65, 0.0, 0.02)
    # The hanging box is welded overlapping the fixed box, which only holds because the weld stops their collision
    HANGING_BOX_POS = (0.0, 1.0, 0.48)

    scene = gs.Scene(
        rigid_options=gs.options.RigidOptions(
            vis=gs.options.RigidVisOptions(
                constraints=True,
            ),
        ),
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(1.8, 0.0, 0.6),
            camera_lookat=(0.2, 0.0, 0.3),
        ),
        show_viewer=show_viewer,
        show_FPS=False,
    )
    scene.add_entity(
        gs.morphs.Plane(),
    )
    cube = scene.add_entity(
        gs.morphs.Box(
            size=(0.04, 0.04, 0.04),
            pos=CUBE_POS,
        ),
        surface=gs.surfaces.Default(
            color=(1, 0, 0),
        ),
    )
    robot = scene.add_entity(
        gs.morphs.MJCF(
            file="xml/universal_robots_ur5e/ur5e.xml",
        ),
    )
    fixed_box = scene.add_entity(
        gs.morphs.Box(
            size=(0.04, 0.04, 0.04),
            pos=(0.0, 1.0, 0.5),
            fixed=True,
        ),
    )
    hanging_box = scene.add_entity(
        gs.morphs.Box(
            size=(0.04, 0.04, 0.04),
            pos=(0.0, 1.0, 0.02),
        ),
    )
    # The hung box swings on a connect pivot at the top of the gap between the two boxes into the fixed box, which stops
    # it since connected links keep colliding, where it would otherwise swing on to hang under the pivot.
    boxes = scene.add_entity(
        gs.morphs.MJCF(
            file=connected_boxes,
            pos=(0.0, -1.0, 0.0),
        ),
    )
    # The camera watches the cube and the fixed box of the third environment, which a weld added at runtime binds
    cam = scene.add_camera(
        res=(128, 128),
        pos=(0.3, 2.2, 1.2),
        lookat=(0.3, 0.5, 0.3),
        env_idx=2,
        debug=True,
    )
    scene.build(n_envs=4, env_spacing=(3.0, 3.0))

    # At rest, the hung box leans on the fixed one by the inner edge of its bottom face, rotated about the pivot by the
    # angle phi such that gap / 2 * cos(phi) - 2 * h * sin(phi) = -gap / 2, h being the half size of the boxes.
    BOX_HALF_SIZE = 0.02
    box_hung = boxes.get_link("box_hung")
    box_welded = boxes.get_link("box_welded")
    welded_pos, welded_quat = box_welded.get_pos(), box_welded.get_quat()
    connect, _ = boxes.equalities
    gap = 2.0 * (connect.eq_data[0] - BOX_HALF_SIZE)
    rest_angle = np.arctan2(-2.0 * BOX_HALF_SIZE, 0.5 * gap) + np.arccos(
        -0.5 * gap / np.hypot(0.5 * gap, 2.0 * BOX_HALF_SIZE)
    )

    end_effector = robot.get_link("ee_virtual_link")

    # Compute up and down robot configurations
    ee_pos_up = np.array((0.65, 0.0, 0.5), dtype=gs.np_float)
    ee_pos_down = np.array((0.65, 0.0, 0.15), dtype=gs.np_float)
    qpos_up = robot.inverse_kinematics(
        link=end_effector,
        pos=np.tile(ee_pos_up, (4, 1)),
        quat=np.tile(np.array((0.0, 1.0, 0.0, 0.0), dtype=gs.np_float), (4, 1)),
    )
    qpos_down = robot.inverse_kinematics(
        link=end_effector,
        pos=np.tile(ee_pos_down, (4, 1)),
        quat=np.tile(np.array((0.0, 1.0, 0.0, 0.0), dtype=gs.np_float), (4, 1)),
    )

    # move to pre-grasp pose
    robot.control_dofs_position(qpos_up)
    for i in range(120):
        scene.step()

    # reach
    robot.control_dofs_position(qpos_down)
    for i in range(70):
        scene.step()

    # add weld constraint and move back up. The hanging box is welded in the air afterwards, so that deleting the
    # cube weld goes through the swap-remove path and must preserve the full record of the hanging box weld.
    scene.rigid_solver.add_weld_constraint(cube.base_link.idx, end_effector.idx, envs_idx=(0, 1, 2))
    hanging_box.set_pos(HANGING_BOX_POS)
    scene.rigid_solver.add_weld_constraint(hanging_box.base_link.idx, fixed_box.base_link.idx)
    robot.control_dofs_position(qpos_up)
    for _ in range(60):
        scene.step()
    cubes_pos, cubes_quat = cube.get_pos(), tensor_to_array(cube.get_quat())
    assert_allclose(gu.quat_to_rotvec(cubes_quat), 0.0, tol=1e-3)
    assert_allclose(torch.diff(cubes_pos[[0, 1, 2]], dim=0), 0.0, tol=tol)
    assert_allclose(cubes_pos[3], CUBE_POS, tol=1e-3)
    assert_allclose(cubes_pos[-1] - cubes_pos[0], ee_pos_down - ee_pos_up, tol=1e-2)
    assert_allclose(hanging_box.get_pos(), HANGING_BOX_POS, tol=1e-3)

    # drop
    scene.rigid_solver.delete_weld_constraint(cube.base_link.idx, end_effector.idx, envs_idx=(0, 1))
    weld_const_info = scene.rigid_solver.get_weld_constraints(as_tensor=True, to_torch=True)
    links_ab = torch.stack((weld_const_info["link_a"], weld_const_info["link_b"]), dim=-1)
    box_weld = (hanging_box.base_link.idx, fixed_box.base_link.idx)
    cube_weld = (cube.base_link.idx, end_effector.idx)
    mjcf_weld = (box_welded.idx, boxes.get_link("box_fixed").idx)
    no_weld = (-1, -1)
    assert_equal(
        links_ab,
        [
            [mjcf_weld, box_weld, no_weld],
            [mjcf_weld, box_weld, no_weld],
            [mjcf_weld, cube_weld, box_weld],
            [mjcf_weld, box_weld, no_weld],
        ],
    )
    for _ in range(110):
        scene.step()
    cubes_pos, cubes_quat = cube.get_pos(), tensor_to_array(cube.get_quat())
    assert_allclose(gu.quat_to_rotvec(cubes_quat), 0.0, tol=1e-3)
    assert_allclose(torch.diff(cubes_pos[[0, 1, 3]], dim=0), 0.0, tol=1e-2)
    assert_allclose(cubes_pos[2] - cubes_pos[0], ee_pos_up - ee_pos_down, tol=1e-3)
    assert_allclose(hanging_box.get_pos(), HANGING_BOX_POS, tol=1e-3)
    assert_allclose(gu.quat_to_rotvec(tensor_to_array(box_hung.get_quat())), (0.0, rest_angle, 0.0), atol=1e-2)
    assert_allclose(box_welded.get_pos(), welded_pos, tol=1e-3)
    assert_allclose(box_welded.get_quat(), welded_quat, tol=1e-3)

    # The marker of the connect constraint ends at its anchor on the hung box, which the constraint holds at the pivot
    connect_line = next(shape for shape in scene.sim.render_context.get_markers() if isinstance(shape, Lines))
    pivot_pos = tensor_to_array(boxes.get_link("box_fixed").get_pos()) + connect.eq_data[:3]
    assert_allclose(connect_line.end[:, 0], pivot_pos, tol=1e-3)

    # A weld added at runtime is drawn as a line while it exists, the line going away once the weld is removed
    rgb_before, *_ = cam.render(rgb=True)
    scene.rigid_solver.add_weld_constraint(cube.base_link.idx, fixed_box.base_link.idx, envs_idx=[2])
    rgb_added, *_ = cam.render(rgb=True)
    scene.rigid_solver.delete_weld_constraint(cube.base_link.idx, fixed_box.base_link.idx, envs_idx=[2])
    rgb_removed, *_ = cam.render(rgb=True)
    assert np.abs(rgb_added.astype(np.float32) - rgb_before.astype(np.float32)).max() > 100.0
    assert_equal(rgb_removed, rgb_before)


@pytest.mark.required
def test_dynamic_screw(swinging_spindle, show_viewer, tol):
    DT = 0.01
    SUBSTEPS = 2
    GRAVITY = 9.81
    PITCH = 0.06
    LIMIT_LOWER = -0.01
    POST_HEIGHT = 0.5
    NUT_Z = 0.4
    N_STEPS_SCREWED = 30
    HINGE_SPIN_RATE = 2.0
    SWING_RATE = 3.0
    N_STEPS_RELEASED = 10

    scene = gs.Scene(
        sim_options=gs.options.SimOptions(
            dt=DT,
            substeps=SUBSTEPS,
            gravity=(0.0, 0.0, -GRAVITY),
        ),
        rigid_options=gs.options.RigidOptions(
            integrator=gs.integrator.Euler,
            max_dynamic_constraints=8,
        ),
        vis_options=gs.options.VisOptions(
            debug=True,
        ),
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(3.0, -5.0, 1.85),
            camera_lookat=(3.0, 0.0, 0.5),
        ),
        show_viewer=show_viewer,
    )
    # Every nut is screwed to a post going through it, the two staying overlapped because the screw stops their
    # collision. Each post is a box lying along its y axis, stood up by an orientation offset like an asset authored
    # Y-up, so the upright screw axis given in its frame differs from the axis of the box.
    post_helix, post_free, post_held, post_stopped = (
        scene.add_entity(
            gs.morphs.Box(
                size=(0.02, POST_HEIGHT, 0.02),
                pos=(x, 0.0, 0.5 * POST_HEIGHT),
                offset_euler=(90.0, 0.0, 0.0),
                fixed=True,
            ),
        )
        for x in (0.0, 1.0, 2.0, 3.0)
    )
    nut_helix, nut_free, nut_held, nut_stopped = (
        scene.add_entity(
            gs.morphs.Box(
                size=(0.1, 0.1, 0.02),
                pos=(x, 0.0, NUT_Z),
            ),
        )
        for x in (0.0, 1.0, 2.0, 3.0)
    )
    # The resting nut starts above the tip of its post, onto which it falls and rests until a screw takes it down
    post_resting = scene.add_entity(
        gs.morphs.Box(
            size=(0.02, 0.02, POST_HEIGHT),
            pos=(4.0, 0.0, 0.5 * POST_HEIGHT),
            fixed=True,
        ),
    )
    nut_resting = scene.add_entity(
        gs.morphs.Box(
            size=(0.1, 0.1, 0.02),
            pos=(4.0, 0.0, POST_HEIGHT + 0.015),
        ),
    )
    # The spindle swings, carrying a free nut and a nut sharing its kinematic tree, which slides and turns on it
    # through two joints.
    spindle = scene.add_entity(
        gs.morphs.MJCF(
            file=swinging_spindle,
            pos=(6.0, 0.0, 0.0),
        ),
    )
    scene.build(n_envs=2, env_spacing=(0.0, 1.5))

    # Every nut but the helix one is screwed differently in each environment.
    rigid = scene.rigid_solver
    rigid.add_screw_constraint(post_helix.base_link.idx, nut_helix.base_link.idx, axis=(0.0, 0.0, 1.0), pitch=PITCH)

    # The free nut slides in the first environment and spins on a hinge in the second.
    rigid.add_screw_constraint(
        post_free.base_link.idx, nut_free.base_link.idx, axis=(0.0, 0.0, 1.0), pitch=np.inf, envs_idx=[0]
    )
    rigid.add_screw_constraint(
        post_free.base_link.idx, nut_free.base_link.idx, axis=(0.0, 0.0, 1.0), pitch=0.0, envs_idx=[1]
    )
    nut_free.set_dofs_velocity(HINGE_SPIN_RATE, dofs_idx_local=5, envs_idx=[1])

    # The held nut is held by friction against its turn in the first environment, and along its travel in the second.
    rigid.add_screw_constraint(
        post_held.base_link.idx,
        nut_held.base_link.idx,
        axis=(0.0, 0.0, 1.0),
        pitch=PITCH,
        frictionloss=1.0,
        envs_idx=[0],
    )
    rigid.add_screw_constraint(
        post_held.base_link.idx,
        nut_held.base_link.idx,
        axis=(0.0, 0.0, 1.0),
        pitch=np.inf,
        frictionloss=10.0,
        envs_idx=[1],
    )

    # The stopped nut is seated by a lower limit on an axis going through the center of its post in the first
    # environment, and stopped by an upper limit on an axis pointing down in the second.
    rigid.add_screw_constraint(
        post_stopped.base_link.idx,
        nut_stopped.base_link.idx,
        axis=(0.0, 0.0, 1.0),
        pitch=PITCH,
        pos=(0.0, 0.0, 0.0),
        limit=(LIMIT_LOWER, np.inf),
        envs_idx=[0],
    )
    rigid.add_screw_constraint(
        post_stopped.base_link.idx,
        nut_stopped.base_link.idx,
        axis=(0.0, 0.0, -1.0),
        pitch=PITCH,
        limit=(-np.inf, -LIMIT_LOWER),
        envs_idx=[1],
    )

    spindle_link = spindle.get_link("spindle")
    free_nut_link = spindle.get_link("free_nut")
    eccentric_nut_link = spindle.get_link("eccentric_nut")
    for nut_link in (spindle.get_link("nut"), free_nut_link, eccentric_nut_link):
        rigid.add_screw_constraint(spindle_link.idx, nut_link.idx, axis=(0.0, 0.0, 1.0), pitch=PITCH)
    spindle.set_dofs_velocity(SWING_RATE, dofs_idx_local=0)

    with pytest.raises(gs.GenesisException, match="already coupled"):
        rigid.add_screw_constraint(nut_helix.base_link.idx, post_helix.base_link.idx, axis=(0.0, 0.0, 1.0), pitch=PITCH)
    with pytest.raises(gs.GenesisException, match="Invalid screw parameters"):
        rigid.add_screw_constraint(
            post_helix.base_link.idx, nut_helix.base_link.idx, axis=(0.0, 0.0, np.inf), pitch=PITCH
        )

    # The nut descends with the acceleration g_eff of a mass m sliding along the axis while spinning with an axial
    # inertia I, the two being coupled by the travel per radian p: g_eff = g * m * p^2 / (m * p^2 + I). The
    # compliance of the coupling row lets the turn lag the travel slightly, hence the relative tolerances.
    mass = nut_helix.get_links_mass()[0]
    inertia = nut_helix.get_links_inertia()[0, 2, 2]
    pitch_rad = PITCH / (2.0 * np.pi)
    g_eff = GRAVITY * mass * pitch_rad**2 / (mass * pitch_rad**2 + inertia)
    # Semi-implicit Euler moves a body under a constant acceleration a by -a * dt^2 * n * (n + 1) / 2 after n substeps.
    n_substeps = N_STEPS_SCREWED * SUBSTEPS
    fall_factor = (DT / SUBSTEPS) ** 2 * n_substeps * (n_substeps + 1) / 2
    for _ in range(N_STEPS_SCREWED):
        scene.step()
    # The post is fixed and the screw axis is the world z axis, so the travel of a nut is its height change.
    travel_helix = nut_helix.get_pos()[..., 2] - NUT_Z
    assert_allclose(travel_helix, -g_eff * fall_factor, rtol=0.01)
    assert_allclose(
        gu.quat_to_rotvec(tensor_to_array(nut_helix.get_quat()))[..., 2], travel_helix / pitch_rad, tol=0.02
    )

    free_travel = nut_free.get_pos()[..., 2] - NUT_Z
    free_turn = gu.quat_to_rotvec(tensor_to_array(nut_free.get_quat()))[..., 2]
    assert_allclose(free_travel[0], -GRAVITY * fall_factor, tol=tol)
    assert_allclose(free_turn[0], 0.0, atol=1e-3)
    assert_allclose(free_travel[1], 0.0, atol=2e-4)
    assert_allclose(free_turn[1], HINGE_SPIN_RATE * N_STEPS_SCREWED * DT, tol=1e-2)

    held_travel = nut_held.get_pos()[..., 2] - NUT_Z
    assert_allclose(held_travel[0], 0.0, atol=5e-4)
    assert_allclose(held_travel[1], 0.0, atol=2e-3)

    # Both nuts follow the axis of the swinging spindle, and the travel of the jointed one follows its turn.
    swing, travel_spindle, turn_spindle = spindle.get_qpos()[..., :3].unbind(-1)
    assert (swing.abs() > 0.1).all()
    assert_allclose(travel_spindle, turn_spindle * pitch_rad, atol=1e-4)
    free_nut_pos = gu.inv_transform_by_trans_quat(
        free_nut_link.get_pos(), spindle_link.get_pos(), spindle_link.get_quat()
    )
    assert_allclose(free_nut_pos[..., :2], 0.0, atol=2e-5)
    # The swing pulls the eccentric nut radially, and the compliance of the screw rows lets it drift slightly off axis.
    eccentric_nut_pos = gu.inv_transform_by_trans_quat(
        eccentric_nut_link.get_pos(), spindle_link.get_pos(), spindle_link.get_quat()
    )
    assert_allclose(eccentric_nut_pos[..., :2], 0.0, atol=1e-3)

    rest_z = POST_HEIGHT + 0.01
    assert_allclose(nut_resting.get_pos()[..., 2], rest_z, atol=1e-3)

    # In the second environment, the helix nut is released, colliding with its post again while it keeps screwing down
    # in the first, and the resting nut is screwed, descending through its post while it keeps resting on it in the
    # first. Each environment then has its own valid collision pairs.
    rigid.delete_screw_constraint(nut_helix.base_link.idx, post_helix.base_link.idx, envs_idx=[1])
    rigid.add_screw_constraint(
        post_resting.base_link.idx, nut_resting.base_link.idx, axis=(0.0, 0.0, 1.0), pitch=PITCH, envs_idx=[1]
    )
    vel_z = nut_helix.get_vel()[..., 2]
    vel_z_resting = nut_resting.get_vel()[..., 2]
    scene.step()
    assert_equal(nut_helix.get_contacts(with_entity=post_helix)["valid_mask"].any(dim=-1), (False, True))
    assert_equal(nut_resting.get_contacts(with_entity=post_resting)["valid_mask"].any(dim=-1), (True, False))
    for _ in range(N_STEPS_RELEASED - 1):
        scene.step()
    assert_allclose(nut_helix.get_vel()[0, 2] - vel_z[0], -g_eff * N_STEPS_RELEASED * DT, rtol=0.01)
    assert_allclose(nut_resting.get_pos()[0, 2], rest_z, atol=1e-3)
    assert_allclose(nut_resting.get_vel()[1, 2] - vel_z_resting[1], -g_eff * N_STEPS_RELEASED * DT, rtol=0.01)

    # Both limits stop the nut at the same height, the travel being counted down along the axis in the second
    # environment.
    assert_allclose(nut_stopped.get_pos()[..., 2] - NUT_Z, LIMIT_LOWER, tol=5e-4)

    # An environment selected twice gets the screw once.
    rigid.add_screw_constraint(
        post_helix.base_link.idx, nut_helix.base_link.idx, axis=(0.0, 0.0, 1.0), pitch=PITCH, envs_idx=[1, 1]
    )
    n_screws = (rigid.get_equality_constraints()["type"] == gs.EQUALITY_TYPE.SCREW).sum(dim=-1)
    assert_equal(n_screws, (7, 8))
    with pytest.raises(gs.GenesisException, match="max_dynamic_constraints"):
        rigid.add_weld_constraint(post_helix.base_link.idx, nut_helix.base_link.idx, envs_idx=[1])


@pytest.mark.required
def test_dynamic_constraints_reset_and_checkpoint(tmp_path, show_viewer, tol):
    DT = 0.01
    GRAVITY = 9.81
    BOX_Z = 0.5
    N_STEPS = 10

    scene = gs.Scene(
        sim_options=gs.options.SimOptions(
            dt=DT,
            gravity=(0.0, 0.0, -GRAVITY),
        ),
        vis_options=gs.options.VisOptions(
            debug=True,
        ),
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(1.0, -1.0, 0.8),
            camera_lookat=(0.1, 0.0, 0.4),
        ),
        show_viewer=show_viewer,
    )
    fixed_box = scene.add_entity(
        gs.morphs.Box(
            pos=(0.0, 0.0, BOX_Z + 0.2),
            fixed=True,
            size=(0.1, 0.1, 0.1),
        ),
    )
    box = scene.add_entity(
        gs.morphs.Box(
            pos=(0.0, 0.0, BOX_Z),
            size=(0.1, 0.1, 0.1),
        ),
    )
    trajectory_path = tmp_path / f"run{TRAJECTORY_FORMAT}"
    scene.start_recording(
        gs.recorders.TrajectoryFile(
            filename=str(trajectory_path),
            mode="exact",
        ),
    )
    scene.build(n_envs=2)
    rigid = scene.rigid_solver

    rigid.add_weld_constraint(fixed_box.base_link.idx, box.base_link.idx)
    for _ in range(N_STEPS):
        scene.step()
    assert_allclose(box.get_pos()[..., 2], BOX_Z, atol=1e-3)

    # The checkpoint and boundary state of a scene holding the weld, and the run that follows them
    checkpoint = scene.__getstate__()
    state_welded = scene.get_state()
    vel_z0 = box.get_vel(envs_idx=[0])[..., 2]
    for _ in range(N_STEPS):
        scene.step()
    links_pos = rigid.get_links_pos()

    # A reset removes the dynamic constraints of the environments it resets alone, even when restoring a saved state
    # captured while the weld held: the box falls in the first environment, and stays held in the second.
    scene.reset(state=state_welded, envs_idx=[0])
    for _ in range(N_STEPS):
        scene.step()
    assert_allclose(box.get_vel(envs_idx=[0])[..., 2] - vel_z0, -GRAVITY * N_STEPS * DT, tol=tol)
    assert_allclose(box.get_pos(envs_idx=[1])[..., 2], BOX_Z, atol=1e-3)
    links_pos_recorded = rigid.get_links_pos()
    scene.stop_recording()

    # A recording replays the reset too: the run from the frame following it lands where the recorded run did
    trajectory = Trajectory(trajectory_path, scene=scene)
    trajectory.seek(2 * N_STEPS)
    for _ in range(N_STEPS):
        scene.step()
    assert_equal(rigid.get_links_pos(), links_pos_recorded)

    # A checkpoint restores the dynamic constraints held when it was saved, whatever was added or removed since: the
    # slider added in the first environment would let the box fall, as would the weld removed in the second.
    rigid.add_screw_constraint(
        fixed_box.base_link.idx, box.base_link.idx, axis=(0.0, 0.0, 1.0), pitch=np.inf, envs_idx=[0]
    )
    rigid.delete_weld_constraint(fixed_box.base_link.idx, box.base_link.idx, envs_idx=[1])
    scene.__setstate__(checkpoint)
    eq = rigid.get_equality_constraints()
    assert_equal((eq["type"] == gs.EQUALITY_TYPE.WELD).sum(dim=-1), (1, 1))
    assert_equal((eq["type"] == gs.EQUALITY_TYPE.SCREW).sum(dim=-1), (0, 0))
    for _ in range(N_STEPS):
        scene.step()
    assert_equal(rigid.get_links_pos(), links_pos)

    # A full reset followed by a checkpoint restore re-arms reset clearing of the restored dynamic constraints.
    scene.reset()
    scene.__setstate__(checkpoint)
    scene.reset(envs_idx=[0])
    eq = rigid.get_equality_constraints()
    assert_equal((eq["type"] == gs.EQUALITY_TYPE.WELD).sum(dim=-1), (0, 1))


@pytest.mark.required
def test_urdf_mimic(show_viewer, tol, scaled_urdf_mimic):
    scene = gs.Scene(
        sim_options=gs.options.SimOptions(
            gravity=(0.0, 0.0, 0.0),
        ),
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(1.0, -1.0, 0.5),
            camera_lookat=(0.0, 0.0, 0.0),
        ),
        show_viewer=show_viewer,
    )
    hand = scene.add_entity(
        gs.morphs.URDF(
            file="urdf/panda_bullet/hand.urdf",
            fixed=True,
        ),
    )
    mimic = scene.add_entity(
        gs.morphs.URDF(
            file=scaled_urdf_mimic,
            scale=2.0,
            fixed=True,
        ),
    )
    scene.build()
    assert scene.rigid_solver.n_equalities == 5

    JOINT_NAMES = (
        "revolute_revolute_driver_joint",
        "revolute_revolute_follower_joint",
        "prismatic_prismatic_driver_joint",
        "prismatic_prismatic_follower_joint",
        "prismatic_revolute_driver_joint",
        "prismatic_revolute_follower_joint",
        "revolute_prismatic_driver_joint",
        "revolute_prismatic_follower_joint",
    )
    qs_idx_local = [idx for name in JOINT_NAMES for idx in mimic.get_joint(name).qs_idx_local]
    hand.set_dofs_velocity((0.0, 1.0))
    for _ in range(80):
        scene.step()

    qpos = mimic.get_qpos(qs_idx_local=qs_idx_local)
    assert_allclose(qpos[..., 1] - 2.0 * qpos[..., 0], 0.25, tol=tol)
    assert_allclose(qpos[..., 3] - 2.0 * qpos[..., 2], 0.5, tol=tol)
    assert_allclose(qpos[..., 5] - qpos[..., 4], 0.25, tol=tol)
    assert_allclose(qpos[..., 7] - 4.0 * qpos[..., 6], 0.5, tol=tol)

    hand_qpos = hand.get_qpos()
    assert_allclose(hand_qpos[..., -1], hand_qpos[..., -2], tol=tol)


@pytest.mark.required
def test_get_constraints_api(show_viewer, tol):
    scene = gs.Scene(
        sim_options=gs.options.SimOptions(
            gravity=(0.0, 0.0, 0.0),
        ),
        show_viewer=show_viewer,
    )
    robot = scene.add_entity(
        gs.morphs.MJCF(
            file="xml/franka_emika_panda/panda.xml",
        ),
    )
    cube = scene.add_entity(
        gs.morphs.Box(
            size=(0.05, 0.05, 0.05),
            pos=(0.2, 0.0, 0.05),
        )
    )
    scene.build(n_envs=2)

    link_a, link_b = robot.base_link.idx, cube.base_link.idx
    scene.rigid_solver.add_weld_constraint(link_a, link_b, envs_idx=[1])
    with pytest.raises(gs.GenesisException, match="already coupled"):
        scene.rigid_solver.add_weld_constraint(link_a, link_b, envs_idx=[1])

    for as_tensor, to_torch in ((True, True), (True, False), (False, True), (False, False)):
        weld_const_info = scene.rigid_solver.get_weld_constraints(as_tensor, to_torch)
        link_a_, link_b_ = weld_const_info["link_a"], weld_const_info["link_b"]
        if as_tensor:
            assert_allclose((link_a_[0], link_b_[0]), ((-1,), (-1,)), tol=0)
        else:
            assert_allclose((link_a_[0], link_b_[0]), ((), ()), tol=0)
        assert_allclose((link_a_[1], link_b_[1]), ((link_a,), (link_b,)), tol=0)


@pytest.mark.required
@pytest.mark.parametrize("n_envs, batched", [(0, False), (3, True)])
def test_set_sol_params(n_envs, batched, tol):
    scene = gs.Scene(
        sim_options=gs.options.SimOptions(
            dt=0.01,
            substeps=1,
        ),
        rigid_options=gs.options.RigidOptions(
            batch_joints_info=batched,
        ),
        show_viewer=False,
        show_FPS=False,
    )
    robot = scene.add_entity(
        gs.morphs.MJCF(
            file="xml/franka_emika_panda/panda.xml",
            pos=(0.0, 0.4, 0.1),
            euler=(0, 0, 90),
        ),
    )
    robot_b = scene.add_entity(
        gs.morphs.MJCF(
            file="xml/franka_emika_panda/panda.xml",
            pos=(0.0, -0.4, 0.1),
        ),
    )
    scene.build(n_envs=2)
    assert scene.sim.substep_dt == 0.01

    for objs, batched in ((robot.joints, batched), (robot.geoms, False), (robot.equalities, True)):
        for obj in objs:
            sol_params = obj.get_sol_params() + 1.0
            obj.set_sol_params(sol_params)
            with pytest.raises(AssertionError):
                assert_allclose(obj.get_sol_params(), sol_params, tol=tol)
            obj.set_sol_params([0.0, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0])
            assert_allclose(obj.get_sol_params(), [2.0e-02, 0.5, 1e-4, 1e-4, 0.0, 1e-4, 1.0], tol=tol)

    # Each entity reads and writes the parameters of its own equality constraints
    (equality_a,), (equality_b,) = robot.equalities, robot_b.equalities
    equality_a.set_sol_params([0.03, 0.6, 0.0, 0.0, 0.0, 0.0, 0.0])
    equality_b.set_sol_params([0.04, 0.7, 0.0, 0.0, 0.0, 0.0, 0.0])
    assert_allclose(equality_a.get_sol_params(), [0.03, 0.6, 1e-4, 1e-4, 0.0, 1e-4, 1.0], tol=tol)
    assert_allclose(equality_b.get_sol_params(), [0.04, 0.7, 1e-4, 1e-4, 0.0, 1e-4, 1.0], tol=tol)


@pytest.mark.required
# The AMDGPU paths are compiled in performance mode only, above the cooperative bound, which a core count of 1 brings
# down to a few envs as in test_monolith_seed_oversaturated.
@pytest.mark.performance_mode(True)
@pytest.mark.parametrize("robot_kind", ["go2", "box", "franka"])
@pytest.mark.parametrize("backend", [gs.gpu])
def test_amdgpu_monolith_register_solve(robot_kind, monkeypatch, show_viewer):
    # 100 envs span a full block of 64 envs and a partial one, started from distinct states then from the same ones
    # permuted across the batch. The go2 (18 dofs) keeps the generic M @ search, the fixed Franka arm (9 dofs, one mass
    # block) takes the register one, and the 1 cm box (6 dofs, split mass blocks) the Jacobi equilibration of the Newton
    # system.
    if gs.backend != gs.amdgpu:
        pytest.skip("AMDGPU-only path.")
    monkeypatch.setattr(rigid_solver, "get_gpu_core_count", lambda: 1)
    # Pin the monolith arm, which the performance dispatch could otherwise switch between the two rollouts
    _orig_config_init = RigidConfig.__init__

    def _force_monolith(self, *args, **kwargs):
        kwargs["prefer_decomposed_solver"] = 0
        _orig_config_init(self, *args, **kwargs)

    monkeypatch.setattr(RigidConfig, "__init__", _force_monolith)

    scene = gs.Scene(
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(2.0, -2.0, 1.5),
            camera_lookat=(0.0, 0.0, 0.2),
        ),
        show_viewer=show_viewer,
    )
    scene.add_entity(gs.morphs.Plane())
    if robot_kind == "go2":
        robot = scene.add_entity(
            gs.morphs.URDF(
                file="urdf/go2/urdf/go2.urdf",
                pos=(0.0, 0.0, 0.5),
            ),
        )
    elif robot_kind == "box":
        robot = scene.add_entity(
            gs.morphs.Box(
                size=(0.01, 0.01, 0.01),
                pos=(0.0, 0.0, 0.05),
            ),
        )
    else:
        robot = scene.add_entity(
            gs.morphs.MJCF(
                file="xml/franka_emika_panda/panda.xml",
            ),
        )
    n_envs = 100
    scene.build(n_envs=n_envs)
    solver = scene.rigid_solver
    nt_H = solver.constraint_solver.constraint_state.nt_H
    # Guard against the test silently ceasing to exercise the AMDGPU path
    assert monolith_amdgpu.mono_rank1_cap(solver.rigid_config, nt_H) > 0
    assert (monolith_amdgpu.mono_mv_cap(solver.rigid_config, nt_H) > 0) == (robot_kind != "go2")
    assert solver.rigid_config.enable_jacobi_equilibration == (robot_kind == "box")
    rng = np.random.default_rng(0)
    if robot_kind == "go2":
        dofs_idx = np.arange(6, robot.n_dofs)
    else:
        dofs_idx = np.arange(robot.n_dofs)
    init_pos = tensor_to_array(robot.get_dofs_position(dofs_idx_local=dofs_idx))
    init_pos = init_pos + rng.uniform(-0.1, 0.1, size=init_pos.shape)
    if robot_kind == "box":
        init_pos[:, 2] = rng.uniform(0.01, 0.05, size=n_envs)
    perm = rng.permutation(n_envs)
    results = []
    for order in (np.arange(n_envs), perm):
        scene.reset()
        robot.set_dofs_position(init_pos[order], dofs_idx_local=dofs_idx)
        for _ in range(60):
            scene.step()
        results.append((tensor_to_array(robot.get_qpos()), tensor_to_array(robot.get_dofs_velocity())))
    (qpos, vel), (qpos_perm, vel_perm) = results
    assert np.isfinite(qpos).all() and np.isfinite(vel).all()
    # The robot fell onto the plane and stands on it, the box resting on it, the arm held within its joint limits
    if robot_kind == "go2":
        assert ((qpos[:, 2] > 0.05) & (qpos[:, 2] < 0.5)).all()
    elif robot_kind == "box":
        assert ((qpos[:, 2] > 0.0) & (qpos[:, 2] < 0.01)).all()
    else:
        lower, upper = map(tensor_to_array, robot.get_dofs_limit())
        assert ((qpos > lower - 0.05) & (qpos < upper + 0.05)).all()
    assert_equal(qpos_perm, qpos[perm])
    assert_equal(vel_perm, vel[perm])


@pytest.mark.required
@pytest.mark.performance_mode(True)
@pytest.mark.parametrize("robot_kind, is_fallback", [("go2", False), ("box", False), ("franka", False), ("go2", True)])
@pytest.mark.parametrize("backend", [gs.gpu])
def test_amdgpu_monolith_register_solve_vs_generic(robot_kind, is_fallback, monkeypatch):
    # No static config field turns the register solves off alone (each field they read also changes the generic
    # arithmetic), so the generic run turns their gates off and changes a field unused by these scenes (the hibernation
    # step count), which keys a fresh compilation of the kernels.
    if gs.backend != gs.amdgpu:
        pytest.skip("AMDGPU-only path.")
    monkeypatch.setattr(rigid_solver, "get_gpu_core_count", lambda: 1)
    rigid_config_init_orig = RigidConfig.__init__
    n_envs = 100
    rng = np.random.default_rng(0)
    values = []
    for is_register_solve in (True, False):

        def rigid_config_init(self, **kwargs):
            kwargs["prefer_decomposed_solver"] = 0
            if not is_register_solve:
                kwargs["hibernation_min_steps"] = 11
            elif is_fallback:
                # The patched register solves below compile kernels of their own
                kwargs["hibernation_min_steps"] = 12
            rigid_config_init_orig(self, **kwargs)

        monkeypatch.setattr(RigidConfig, "__init__", rigid_config_init)
        if is_register_solve and is_fallback:
            # Every incremental update asks for a direct refactor

            @qd.func
            def func_factor_incremental_degenerated(
                i_b: int,
                constraint_state: ConstraintState,
                rigid_info: RigidInfo,
                rigid_config: qd.template(),
                N: qd.template(),
            ) -> bool:
                return constraint_state.n_rows[i_b] >= 0

            monkeypatch.setattr(
                monolith_amdgpu, "func_factor_incremental_dense_regs", func_factor_incremental_degenerated
            )
        if not is_register_solve:
            for gate in ("mono_rank1_cap", "mono_mv_cap"):
                monkeypatch.setattr(monolith_amdgpu, gate, lambda rigid_config, nt_H: 0)
            monkeypatch.setattr(monolith_amdgpu, "iter_rebase", lambda rigid_config, nt_H: False)
        scene = gs.Scene(
            rigid_options=gs.options.RigidOptions(
                constraint_solver=gs.constraint_solver.Newton,
                iterations=1,
            ),
            show_viewer=False,
        )
        scene.add_entity(gs.morphs.Plane())
        if robot_kind == "go2":
            robot = scene.add_entity(
                gs.morphs.URDF(
                    file="urdf/go2/urdf/go2.urdf",
                    pos=(0.0, 0.0, 0.3),
                ),
            )
            dofs_idx = np.arange(6, robot.n_dofs)
        elif robot_kind == "box":
            robot = scene.add_entity(
                gs.morphs.Box(
                    size=(0.01, 0.01, 0.01),
                    pos=(0.0, 0.0, 0.0045),
                ),
            )
            dofs_idx = np.arange(3, robot.n_dofs)
        else:
            robot = scene.add_entity(
                gs.morphs.MJCF(
                    file="xml/franka_emika_panda/panda.xml",
                ),
            )
            dofs_idx = np.arange(robot.n_dofs)
        scene.build(n_envs=n_envs)
        solver = scene.rigid_solver
        constraint_state = solver.constraint_solver.constraint_state
        assert (monolith_amdgpu.mono_rank1_cap(solver.rigid_config, constraint_state.nt_H) > 0) == is_register_solve
        if is_register_solve:
            init_pos = tensor_to_array(robot.get_dofs_position(dofs_idx_local=dofs_idx))
            init_pos = init_pos + rng.uniform(-0.2, 0.2, size=init_pos.shape)
        robot.set_dofs_position(init_pos, dofs_idx_local=dofs_idx)
        scene.step()
        assert (qd_to_numpy(constraint_state.n_rows) > 0).all()
        values.append(
            [
                np.tril(qd_to_numpy(constraint_state.nt_H)),
                qd_to_numpy(constraint_state.Mgrad),
                qd_to_numpy(constraint_state.qfrc_constraint),
                qd_to_numpy(constraint_state.cost),
                qd_to_numpy(constraint_state.qacc),
            ]
        )
    nt_H, Mgrad, qfrc_constraint, cost, qacc = zip(*values)
    if is_fallback:
        # The direct refactor sums each factor entry in its own order, so every quantity agrees to float32 rounding
        # relative to its magnitude
        for value_fallback, value_generic in (nt_H, Mgrad, qfrc_constraint, cost, qacc):
            assert_allclose(value_fallback, value_generic, atol=2e-5 * np.abs(value_generic).max())
    else:
        # The factor, the gradient solve, the constraint forces and the acceleration are bitwise equal. The cost, a sum
        # the iterations read nowhere and the compiler regroups by kernel, agrees to float32 rounding relative to its
        # magnitude.
        for value_register, value_generic in (nt_H, Mgrad, qfrc_constraint, qacc):
            assert_equal(value_register, value_generic)
        assert_allclose(cost[0], cost[1], atol=1e-6 * np.abs(cost[1]).max())


@pytest.mark.required
@pytest.mark.performance_mode(True)
@pytest.mark.parametrize("backend", [gs.gpu])
def test_amdgpu_monolith_register_rank1_update(monkeypatch):
    if gs.backend != gs.amdgpu:
        pytest.skip("AMDGPU-only path.")
    monkeypatch.setattr(rigid_solver, "get_gpu_core_count", lambda: 1)
    scene = gs.Scene()
    scene.add_entity(gs.morphs.Plane())
    scene.add_entity(
        gs.morphs.MJCF(
            file="xml/franka_emika_panda/panda.xml",
        ),
    )
    scene.build(n_envs=4)
    solver = scene.rigid_solver
    constraint_state = solver.constraint_solver.constraint_state
    n_dofs = monolith_amdgpu.mono_rank1_cap(solver.rigid_config, constraint_state.nt_H)
    assert n_dofs == solver.n_dofs
    assert not solver.rigid_config.enable_jacobi_equilibration

    # Two constraint rows per env, flipping as follows: env 0 activates its first row, env 1 deactivates it, env 3
    # activates its first row and deactivates its second one, and env 2 deactivates the row that alone holds up the
    # first dof of its Hessian, whose downdate pivot vanishes
    rng = np.random.default_rng(0)
    jac = rng.uniform(-1.0, 1.0, size=(4, 2, n_dofs))
    jac[2] = np.eye(2, n_dofs)
    efc_D = rng.uniform(0.5, 2.0, size=(4, 2))
    efc_D[2] = 1.0
    is_active = np.array([[1, 1], [0, 1], [0, 0], [1, 0]])
    was_active = np.array([[0, 1], [1, 1], [1, 0], [0, 1]])
    rows_term = np.einsum("bc,bci,bcj->bcij", efc_D, jac, jac)
    hessian_base = rng.uniform(-1.0, 1.0, size=(4, n_dofs, n_dofs))
    hessian_base = hessian_base @ hessian_base.transpose(0, 2, 1) + n_dofs * np.eye(n_dofs)
    hessian_base[2] = np.eye(n_dofs) - rows_term[2, 0]
    # The Hessian before (was_active) and after (is_active) the flips, both positive definite
    hessian_prev = hessian_base + np.einsum("bc,bcij->bij", was_active, rows_term)
    hessian = hessian_base + np.einsum("bc,bcij->bij", is_active, rows_term)

    @qd.kernel
    def kernel_rank1_update(
        L: qd.types.ndarray(),
        jac: qd.types.ndarray(),
        efc_D: qd.types.ndarray(),
        is_active: qd.types.ndarray(),
        was_active: qd.types.ndarray(),
        is_degenerated: qd.types.ndarray(),
        constraint_state: ConstraintState,
        rigid_info: RigidInfo,
        rigid_config: qd.template(),
        N: qd.template(),
    ):
        for i_b in range(L.shape[0]):
            constraint_state.n_rows[i_b] = jac.shape[1]
            constraint_state.n_rows_equality[i_b] = 0
            constraint_state.island.is_factor_shifted[0, i_b] = False
            for i_d1 in qd.static(range(N)):
                for i_d2 in qd.static(range(N)):
                    constraint_state.nt_H[i_b, i_d1, i_d2] = L[i_b, i_d1, i_d2]
            for i_row in range(jac.shape[1]):
                constraint_state.efc_D[i_row, i_b] = efc_D[i_b, i_row]
                constraint_state.is_active[i_row, i_b] = is_active[i_b, i_row] != 0
                constraint_state.was_active[i_row, i_b] = was_active[i_b, i_row] != 0
                for i_d in qd.static(range(N)):
                    constraint_state.jac[i_row, i_d, i_b] = jac[i_b, i_row, i_d]
            is_degenerated[i_b] = monolith_amdgpu.func_factor_incremental_dense_regs(
                i_b, constraint_state, rigid_info, rigid_config, N
            )

    is_degenerated = np.zeros(4, dtype=gs.np_int)
    kernel_rank1_update(
        np.linalg.cholesky(hessian_prev).astype(gs.np_float),
        jac.astype(gs.np_float),
        efc_D.astype(gs.np_float),
        is_active,
        was_active,
        is_degenerated,
        constraint_state,
        solver.rigid_info,
        solver.rigid_config,
        n_dofs,
    )
    assert_equal(is_degenerated, [0, 0, 1, 0])
    # The updated factor of every non-degenerate env is the Cholesky factor of its Hessian after the flips, to float32
    # rounding relative to its magnitude
    L = np.tril(qd_to_numpy(constraint_state.nt_H)[[0, 1, 3]])
    L_ref = np.linalg.cholesky(hessian[[0, 1, 3]])
    assert_allclose(L, L_ref, atol=2e-7 * np.abs(L_ref).max())


@pytest.mark.required
def test_amdgpu_monolith_register_solve_dispatch(monkeypatch):
    # The static configuration taking the register solves (single precision), then each option or Hessian shape (envs,
    # dofs, dofs) that keeps the generic ones
    monkeypatch.setattr(gs, "qd_float", qd.f32)
    config_kwargs = dict(
        backend=gs.amdgpu,
        para_level=gs.PARA_LEVEL.ALL,
        enable_collision=True,
        use_hibernation=False,
        batch_links_info=False,
        batch_dofs_info=False,
        batch_joints_info=False,
        enable_mujoco_compatibility=False,
        enable_elliptic_friction=False,
        enable_signorini_contact=False,
        enable_multi_contact=True,
        enable_joint_limit=True,
        box_box_detection=False,
        sparse_solve=False,
        integrator=gs.integrator.approximate_implicitfast,
        solver_type=gs.constraint_solver.Newton,
        requires_grad=False,
        is_single_island=True,
    )
    rigid_config = RigidConfig(**config_kwargs)
    nt_H = torch.zeros((4, 12, 12))
    assert monolith_amdgpu.mono_rank1_cap(rigid_config, nt_H) == 12
    assert monolith_amdgpu.mono_update_cap(rigid_config, nt_H) == 12
    assert monolith_amdgpu.mono_mv_cap(rigid_config, nt_H) == 12
    assert monolith_amdgpu.iter_rebase(rigid_config, nt_H)
    # The M @ search of the line search stays generic above the scalar loop of the generic path
    assert monolith_amdgpu.mono_update_cap(rigid_config, torch.zeros((4, 18, 18))) == 18
    assert monolith_amdgpu.mono_mv_cap(rigid_config, torch.zeros((4, 18, 18))) == 0
    for key, value in (
        ("backend", gs.cpu),
        ("requires_grad", True),
        ("solver_type", gs.constraint_solver.CG),
        ("is_single_island", False),
        ("sparse_solve", True),
        ("enable_signorini_contact", True),
    ):
        rigid_config = RigidConfig(**{**config_kwargs, key: value})
        assert monolith_amdgpu.mono_rank1_cap(rigid_config, nt_H) == 0
        assert monolith_amdgpu.mono_mv_cap(rigid_config, nt_H) == 0
        # The generic iteration addresses its env by the loop index
        assert not monolith_amdgpu.iter_rebase(rigid_config, nt_H)
    # The elliptic cone refactors instead of updating, and searches through the generic path
    rigid_config = RigidConfig(**{**config_kwargs, "enable_elliptic_friction": True})
    assert monolith_amdgpu.mono_rank1_cap(rigid_config, nt_H) == 0
    assert monolith_amdgpu.mono_update_cap(rigid_config, nt_H) == 0
    assert not monolith_amdgpu.iter_rebase(rigid_config, nt_H)
    for key in ("enable_constraint_env_first", "enable_cooperative_constraint_kernels"):
        assert monolith_amdgpu.mono_update_cap(RigidConfig(**{**config_kwargs, key: True}), nt_H) == 0
    # Beyond the register budget, not square, no dof, no dof axis
    rigid_config = RigidConfig(**config_kwargs)
    for nt_H in (torch.zeros((4, 30, 30)), torch.zeros((4, 12, 11)), torch.zeros((4, 0, 0)), torch.zeros((4, 12))):
        assert monolith_amdgpu.mono_rank1_cap(rigid_config, nt_H) == 0
    # Double precision keeps the generic passes
    monkeypatch.setattr(gs, "qd_float", qd.f64)
    assert monolith_amdgpu.mono_rank1_cap(rigid_config, torch.zeros((4, 12, 12))) == 0

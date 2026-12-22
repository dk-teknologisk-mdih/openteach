"""
This script is for replaying demonstrations from .pkl files and from the RLDS files
for verification and debugging purposes.

In order to run this script, you need to have the following running on the NUC

cd deoxys_control/deoxys && ./auto_scripts/auto_arm.sh config/charmander.yml
cd deoxys_control/deoxys && ./auto_scripts/auto_gripper.sh config/charmander.yml

"""

# deoxys_control
from deoxys.franka_interface import FrankaInterface
import deoxys.proto.franka_interface.franka_controller_pb2 as franka_controller_pb2
from deoxys.utils.config_utils import YamlConfig, get_default_controller_config, verify_controller_config
from deoxys.utils.log_utils import get_deoxys_example_logger
# from examples.osc_control import move_to_target_pose, deltas_move
from deoxys.experimental.motion_utils import reset_joints_to
from deoxys.utils.transform_utils import quat2axisangle, mat2euler, mat2quat, quat_distance, quat2mat, euler2mat, axisangle2quat, quat_multiply, clip_translation

# General
import numpy as np
import pickle as pkl
import h5py
import tensorflow_datasets as tfds
import math
import argparse
import cv2
from time import sleep
import sys
import importlib
from scipy.spatial.transform import Rotation as R
import os
import time
from openteach.utils.timer import FrequencyTimer
from easydict import EasyDict
from matplotlib import pyplot as plt

# Directory containing charmander.yml and other configs (next to this script).
CONFIG_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "configs")
# Teleop controller config and per-tick clips (openteach franka.py), mirrored by 5_control_robot_using_VLA.py.
TELEOP_CONTROLLER_CFG = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "config", "controllers", "osc-pose-controller-velocity.yml",
)
TRANSLATION_VELOCITY_LIMIT = 0.1
ROTATION_VELOCITY_LIMIT = 0.5
RESET_JOINT_POSITIONS = [
    0.09162008114028396,
    -0.19826458111314524,
    -0.01990020486871322,
    -2.4732269941140346,
    -0.01307073642274261,
    2.30396583422025,
    0.8480939705504309,
]

parser = argparse.ArgumentParser(description="Replay demonstrations from .pkl or RLDS files.")
parser.add_argument(
    "--source", choices=["pkl", "rlds"], default="pkl",
    help="Replay from a .pkl file or from an RLDS dataset.",
)
parser.add_argument(
    "--pkl", type=str, default=None,
    help="Path to the .pkl demonstration file (used when --source pkl).",
)
parser.add_argument(
    "--rlds-dataset", type=str, default="openteach_franka",
    help="Name of the RLDS dataset to load (used when --source rlds).",
)
parser.add_argument(
    "--rlds-builder-dir", type=str, default=None,
    help="Optional path to the RLDS dataset builder to add to sys.path (used when --source rlds).",
)
parser.add_argument(
    "--rlds-data-dir", type=str,
    default=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "vla_data", "rlds"),
    help="TFDS data directory to load the RLDS dataset from (default: vla_data/rlds).",
)
parser.add_argument(
    "--demo-name", type=str, default=None,
    help="Which RLDS episode to replay, identified by its source demo name "
         "(used when --source rlds). This is the '<name>' in the source "
         "'demo_<name>.pkl' file, e.g. 'red_block_in_cardboard_19'. The dataset "
         "is scanned and the matching episode is replayed. If omitted, the "
         "first episode is replayed.",
)
parser.add_argument(
    "--config-dir", type=str, default=CONFIG_DIR,
    help="Directory containing charmander.yml.",
)
parser.add_argument(
    "--control-freq", type=float, default=30.0,
    help="Control command rate (Hz). Default 30, the teleop command rate.",
)
parser.add_argument(
    "--step-period", type=float, default=0.167,
    help="(rlds) Duration of one RLDS step in seconds; use the step period "
         "printed by 3_convert_data_to_rlds.py.",
)

DEFAULT_CONTROLLER = EasyDict({
    'controller_type': 'OSC_POSE',
    'is_delta': False,
    'traj_interpolator_cfg': {
        'traj_interpolator_type': 'LINEAR_POSE',
        'time_fraction': 0.3
    },
    'Kp': {
        'translation': [250.0, 250.0, 250.0],
        'rotation': [250.0, 250.0, 250.0]
    },
    'action_scale': {
        'translation': 1.0,
        'rotation': 1.0
    },
    'residual_mass_vec': [0.0, 0.0, 0.0, 0.0, 0.1, 0.5, 0.5],
    'state_estimator_cfg': {
        'is_estimation': False,
        'state_estimator_type': 'EXPONENTIAL_SMOOTHING',
        'alpha_q': 0.9,
        'alpha_dq': 0.9,
        'alpha_eef': 1.0,
        'alpha_eef_vel': 1.0
    }
})

def _track_target(robot_interface, controller_cfg, target_pos, target_rot, gripper_cmd, num_steps):
    """Send `num_steps` full pose-error commands toward the target, like teleop and 5_control."""
    target_quat = mat2quat(target_rot)
    for _ in range(num_steps):
        pose = robot_interface.last_eef_pose
        current_quat = mat2quat(pose[:3, :3])
        if np.dot(target_quat, current_quat) < 0.0:
            current_quat = -current_quat
        axis_angle = quat2axisangle(quat_distance(target_quat, current_quat)).flatten()
        action_pos, _ = clip_translation(target_pos - pose[:3, 3], TRANSLATION_VELOCITY_LIMIT)
        action_rot = np.clip(axis_angle, -ROTATION_VELOCITY_LIMIT, ROTATION_VELOCITY_LIMIT)
        robot_interface.control(
            controller_type="OSC_POSE",
            action=action_pos.tolist() + action_rot.tolist() + [gripper_cmd],
            controller_cfg=controller_cfg,
        )


def _reset_to_demo_start(robot_interface, demo_pkl_path):
    """Move to the demo's first recorded joint config (falls back to the default home)."""
    joints = RESET_JOINT_POSITIONS
    if os.path.isfile(demo_pkl_path):
        with open(demo_pkl_path, "rb") as f:
            joints = list(np.asarray(pkl.load(f)["joint_pos"][0]).flatten())
    else:
        print(f"Source pkl {demo_pkl_path} not found; starting from the default home pose.")
    reset_joints_to(robot_interface, joints)


def replay_from_rlds(args):
    """Replay RLDS actions open-loop through the same executor as 5_control_robot_using_VLA.py.

    Reports how far the achieved trajectory drifts from the recorded one, which
    measures executor fidelity independently of the model.
    """
    robot_interface = FrankaInterface(
        os.path.join(args.config_dir, 'charmander.yml'), use_visualizer=False,
        control_freq=args.control_freq,
        state_freq=200
    )
    controller_cfg = verify_controller_config(YamlConfig(TELEOP_CONTROLLER_CFG).as_easydict())
    steps_per_action = max(1, round(args.step_period * args.control_freq))

    # Load demonstration data
    if args.rlds_builder_dir:
        sys.path.append(args.rlds_builder_dir)
    ds = tfds.load(args.rlds_dataset, split='train', data_dir=args.rlds_data_dir)

    def _file_path(episode):
        fp = episode['episode_metadata']['file_path'].numpy()
        return fp.decode('utf-8') if isinstance(fp, bytes) else fp

    # Select the episode to replay. TFDS shuffles episodes, so the demo name
    # does not correspond to a fixed index; scan the dataset and match on the
    # source pkl basename ('demo_<name>.pkl').
    if args.demo_name is not None:
        target = f"demo_{args.demo_name}.pkl"
        chosen = None
        for episode in ds:
            if os.path.basename(_file_path(episode)) == target:
                chosen = episode
                break
        if chosen is None:
            raise SystemExit(
                f"No episode found for demo '{args.demo_name}' "
                f"(looking for '{target}') in dataset '{args.rlds_dataset}'."
            )
        episodes = [chosen]
    else:
        episodes = ds.take(1)

    for episode in episodes:
        print(f"Replaying RLDS episode from: {_file_path(episode)}")
        print(f"{steps_per_action} commands at {args.control_freq:g} Hz per step.")
        steps = list(episode['steps'])
        _reset_to_demo_start(robot_interface, _file_path(episode))

        pose = robot_interface.last_eef_pose
        target_pos, target_rot = pose[:3, 3].copy(), pose[:3, :3].copy()
        start_measured = target_pos.copy()
        start_recorded = steps[0]['observation']['state'].numpy()[:3]
        errors = []
        for k, st in enumerate(steps):
            action = st['action'].numpy()  # [dxyz (world), deuler xyz (body), gripper (1 open)]
            cv2.imshow("image", st['observation']['image'].numpy()[:, :, ::-1])
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

            target_pos = target_pos + action[:3]
            target_rot = target_rot @ R.from_euler("xyz", action[3:6]).as_matrix()
            # RLDS gripper: 1.0 == open, 0.0 == close; deoxys: -1 open, +1 close.
            gripper_cmd = -1.0 if action[6] >= 0.5 else 1.0
            _track_target(
                robot_interface, controller_cfg, target_pos, target_rot, gripper_cmd, steps_per_action
            )

            if k + 1 < len(steps):
                recorded = steps[k + 1]['observation']['state'].numpy()[:3] - start_recorded
                measured = robot_interface.last_eef_pose[:3, 3] - start_measured
                errors.append(np.linalg.norm(measured - recorded))
                print(f"step {k:03d} action "
                      + " ".join(f"{v:+8.4f}" for v in action)
                      + f" | pos err vs recording {errors[-1] * 1000:6.1f} mm")

        if errors:
            errors = np.asarray(errors) * 1000
            print(f"Position error vs recording (relative to start): mean {errors.mean():.1f} mm, "
                  f"max {errors.max():.1f} mm, final {errors[-1]:.1f} mm")



def replay_from_pkl(args):
    if args.pkl is None:
        raise ValueError("--pkl must be provided when --source pkl")
    filename = os.path.expanduser(args.pkl)
    if not os.path.exists(filename):
        raise FileNotFoundError(f"Demonstration file {filename} does not exist.")
    with open(filename, 'rb') as dbfile:
        db = pkl.load(dbfile)
    # breakpoint()
    pos = db['eef_pos'].squeeze() + db['arm_action'][:, :3]
    quat_rot_actions = [axisangle2quat(x) for x in db['arm_action'][:, 3:]]
    rot = np.array([
        quat2axisangle(quat_multiply(i, j)) for i,j in \
            zip(quat_rot_actions, db['eef_quat'])
            ])
    arm_action = np.hstack((pos, rot))

    # breakpoint()

    # images = []
    # for i in db['rgb_frames'][:, 2]: # grab from the right camera
    #     images.append(cv2.cvtColor(i, cv2.COLOR_BGR2RGB))
    #     cv2.imshow("Camera", i)  # convert back to BGR for cv2
    #     if cv2.waitKey(30) & 0xFF == ord('q'):
    #         break
    # cv2.destroyAllWindows()
    # image_strip = np.concatenate(images[::4], axis=1)
    # plt.figure()
    # plt.imshow(image_strip)
    # plt.show()
    # breakpoint()
    robot_interface = FrankaInterface(
        os.path.join(args.config_dir, 'charmander.yml'), use_visualizer=False,
        control_freq=args.control_freq,  # setting control frequency here so we don't have to handle it with a timer
        state_freq=200
    )
    # timer = FrequencyTimer(15)

    # move robot to start position
    reset_joints_to(robot_interface, db['joint_pos'][0])
    for i in range(0, len(arm_action)):
        # timer.start_loop()

        deltas = arm_action[i]
        full_action = np.concatenate([deltas, [db["gripper_action"][i]]])  # include the gripper value too
        print(" ".join(f"{v:+8.4f}" for v in full_action))
        robot_interface.control(
                controller_type=DEFAULT_CONTROLLER["controller_type"],
                action=deltas,
                controller_cfg=DEFAULT_CONTROLLER,
            )

        robot_interface.gripper_control(db["gripper_action"][i])
        # timer.end_loop()


if __name__ == "__main__":
    args = parser.parse_args()
    if args.source == "rlds":
        replay_from_rlds(args)
    else:
        replay_from_pkl(args)

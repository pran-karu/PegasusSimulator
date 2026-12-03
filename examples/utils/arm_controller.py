#!/usr/bin/env python
"""Force-based arm controller for a Pegasus multirotor articulation.

This controller is intentionally separate from the flight controller. The
first backend controls rotor speeds; this backend applies joint-space PD
efforts to the arm joints.
"""

import numpy as np
from omni.isaac.core.articulations import Articulation
from omni.isaac.core.utils.types import ArticulationAction
from omni.isaac.dynamic_control import _dynamic_control

from pegasus.simulator.logic.backends import Backend


class ArmController(Backend):
    """Move one or more arm joints using explicit PD effort control."""

    def __init__(
        self,
        joint_name=None,
        joint_names=None,
        start_position=-0.25,
        end_position=-0.75,
        start_positions=None,
        end_positions=None,
        move_duration=3.0,
        stiffness=500.0,
        damping=50.0,
        max_effort=100.0,
        max_efforts=None,
        effort_ramp_time=3.0,
        stiffnesses=None,
        dampings=None,
    ):
        super().__init__(config=None)

        if joint_names is None:
            joint_names = [joint_name or "dof_shoulder"]
        self.joint_names = list(joint_names)

        if start_positions is None:
            start_positions = [start_position] * len(self.joint_names)
        if end_positions is None:
            end_positions = [end_position] * len(self.joint_names)

        if len(start_positions) != len(self.joint_names):
            raise ValueError("start_positions must match joint_names")
        if len(end_positions) != len(self.joint_names):
            raise ValueError("end_positions must match joint_names")

        self.start_positions = np.asarray(start_positions, dtype=float)
        self.end_positions = np.asarray(end_positions, dtype=float)
        self.move_duration = max(float(move_duration), 1e-3)

        # Temporary runtime PD gains.
        # TODO: Tune and bake final gains into the USD during USD cleanup.
        if stiffnesses is None:
            stiffnesses = [stiffness] * len(self.joint_names)
        if dampings is None:
            dampings = [damping] * len(self.joint_names)
        if len(stiffnesses) != len(self.joint_names):
            raise ValueError("stiffnesses must match joint_names")
        if len(dampings) != len(self.joint_names):
            raise ValueError("dampings must match joint_names")
        self.stiffnesses = np.asarray(stiffnesses, dtype=float)
        self.dampings = np.asarray(dampings, dtype=float)
        if max_efforts is None:
            max_efforts = [max_effort] * len(self.joint_names)
        if len(max_efforts) != len(self.joint_names):
            raise ValueError("max_efforts must match joint_names")
        self.max_efforts = np.asarray(max_efforts, dtype=float)
        self.effort_ramp_time = max(float(effort_ramp_time), 0.0)

        self._articulation = None
        self._joint_handles = None
        self._dof_indices = None
        self._arm_articulation = None
        self._arm_controller = None
        self._elapsed = 0.0
        self._debug_elapsed = 0.0

    def _resolve_joints(self):
        if (
            self._articulation is not None
            and self._joint_handles is not None
            and self._dof_indices is not None
            and self._arm_articulation is not None
            and self._arm_controller is not None
        ):
            return

        dc = self.vehicle.get_dc_interface()
        self._articulation = dc.get_articulation(self.vehicle._stage_prefix)
        if self._articulation == _dynamic_control.INVALID_HANDLE:
            raise RuntimeError(
                f"Could not find articulation '{self.vehicle._stage_prefix}'."
            )

        handles = []
        indices = []
        for name in self.joint_names:
            handle = dc.find_articulation_dof(self._articulation, name)
            index = dc.find_articulation_dof_index(
                self._articulation,
                name,
            )
            if handle == _dynamic_control.INVALID_HANDLE or index < 0:
                raise RuntimeError(
                    f"Could not find valid DOF '{name}' on "
                    f"'{self.vehicle._stage_prefix}': "
                    f"index={index}, handle={handle}"
                )
            handles.append(handle)
            indices.append(index)

        self._joint_handles = handles
        self._dof_indices = np.asarray(indices, dtype=np.int32)

        self._arm_articulation = Articulation(
            prim_path=self.vehicle._stage_prefix,
            name="pegasus_arm_articulation",
        )
        self._arm_articulation.initialize()
        self._arm_controller = (
            self._arm_articulation.get_articulation_controller()
        )

        for index in self._dof_indices:
            self._arm_controller.switch_dof_control_mode(
                int(index),
                "effort",
            )

        print(
            f"[ArmController] Connected joints={self.joint_names} "
            f"on {self.vehicle._stage_prefix}; "
            f"indices={self._dof_indices.tolist()}, "
            f"dof_count={dc.get_articulation_dof_count(self._articulation)}"
        )
        print(
            f"[ArmController] Effort mode enabled; "
            f"PD gains: stiffnesses={self.stiffnesses.tolist()}, "
            f"dampings={self.dampings.tolist()}, "
            f"max_efforts={self.max_efforts.tolist()}"
        )

    @staticmethod
    def _smoothstep(alpha):
        alpha = np.clip(alpha, 0.0, 1.0)
        return alpha * alpha * (3.0 - 2.0 * alpha)

    def _clear_handles(self):
        self._articulation = None
        self._joint_handles = None
        self._dof_indices = None
        self._arm_articulation = None
        self._arm_controller = None

    def start(self):
        self._elapsed = 0.0
        self._debug_elapsed = 0.0
        self._clear_handles()

    def stop(self):
        pass

    def reset(self):
        self._elapsed = 0.0
        self._clear_handles()

    def update_sensor(self, sensor_type, data):
        pass

    def update_graphical_sensor(self, sensor_type, data):
        pass

    def update_state(self, state):
        pass

    def input_reference(self):
        # This backend does not provide rotor commands.
        return []

    def update(self, dt):
        if self.vehicle is None:
            return

        self._resolve_joints()
        self._elapsed += float(dt)

        cycle = 2.0 * self.move_duration
        phase = self._elapsed % cycle
        if phase <= self.move_duration:
            alpha = phase / self.move_duration
            blend = self._smoothstep(alpha)
            targets = self.start_positions + (
                self.end_positions - self.start_positions
            ) * blend
        else:
            alpha = (phase - self.move_duration) / self.move_duration
            blend = self._smoothstep(alpha)
            targets = self.end_positions + (
                self.start_positions - self.end_positions
            ) * blend

        positions = self._arm_articulation.get_joint_positions()
        velocities = self._arm_articulation.get_joint_velocities()
        current_positions = positions[self._dof_indices]
        current_velocities = velocities[self._dof_indices]

        efforts = (
            self.stiffnesses * (targets - current_positions)
            - self.dampings * current_velocities
        )
        if self.effort_ramp_time > 0.0:
            effort_scale = np.clip(
                self._elapsed / self.effort_ramp_time,
                0.0,
                1.0,
            )
            efforts *= effort_scale

        efforts = np.clip(
            efforts,
            -self.max_efforts,
            self.max_efforts,
        ).astype(np.float32)

        action = ArticulationAction(
            joint_efforts=efforts,
            joint_indices=self._dof_indices,
        )
        self._arm_controller.apply_action(action)

        self._debug_elapsed += float(dt)
        if self._debug_elapsed >= 1.0:
            self._debug_elapsed = 0.0
            details = ", ".join(
                f"{name}: target={target:.3f}, actual={actual:.3f}, "
                f"effort={effort:.3f}"
                for name, target, actual, effort in zip(
                    self.joint_names,
                    targets,
                    current_positions,
                    efforts,
                )
            )
            print(
                f"[ArmController] {details}, "
                f"elapsed={self._elapsed:.2f} s"
            )

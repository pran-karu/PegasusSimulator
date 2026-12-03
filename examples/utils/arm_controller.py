#!/usr/bin/env python
"""Small arm/gripper controller for a Pegasus multirotor articulation.

This is intentionally separate from the flight controller.  Pegasus uses the
first backend's input_reference() for rotor speeds; this backend applies
joint effort using a PD controller through dynamic-control.
"""

import numpy as np
from omni.isaac.core.articulations import Articulation
from omni.isaac.core.utils.types import ArticulationAction
from omni.isaac.dynamic_control import _dynamic_control

from pegasus.simulator.logic.backends import Backend


class ArmController(Backend):
    """Move one arm joint through a smooth, bounded test motion."""

    def __init__(
        self,
        joint_name="dof_shoulder",
        start_position=-0.25,
        end_position=-0.75,
        move_duration=3.0,
        stiffness=500.0,
        damping=50.0,
        max_effort=100.0,
    ):
        super().__init__(config=None)
        self.joint_name = joint_name
        self.start_position = float(start_position)
        self.end_position = float(end_position)
        self.move_duration = max(float(move_duration), 1e-3)

        # Temporary runtime PhysX drive gains.
        # TODO: Bake these into the config2 USD during the USD cleanup phase.
        self.stiffness = float(stiffness)
        self.damping = float(damping)
        self.max_effort = float(max_effort)

        self._articulation = None
        self._joint = None
        self._dof_index = None
        self._arm_articulation = None
        self._arm_controller = None
        self._elapsed = 0.0
        self._debug_elapsed = 0.0

    def _resolve_joint(self):
        if (
            self._articulation is not None
            and self._joint is not None
            and self._dof_index is not None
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

        self._joint = dc.find_articulation_dof(
            self._articulation,
            self.joint_name,
        )
        dof_index = dc.find_articulation_dof_index(
            self._articulation,
            self.joint_name,
        )

        if self._joint == _dynamic_control.INVALID_HANDLE or dof_index < 0:
            raise RuntimeError(
                f"Could not find a valid DOF named '{self.joint_name}' "
                f"on articulation '{self.vehicle._stage_prefix}'. "
                f"DOF index={dof_index}, handle={self._joint}"
            )

        self._dof_index = dof_index

        print(
            f"[ArmController] Connected to '{self.joint_name}' "
            f"on {self.vehicle._stage_prefix}; "
            f"dof_index={dof_index}, handle={self._joint}, "
            f"dof_count={dc.get_articulation_dof_count(self._articulation)}"
        )

        # Use Isaac Sim's articulation controller and explicitly switch
        # this DOF to effort mode.  This prevents position targets from
        # competing with the torque command.
        self._arm_articulation = Articulation(
            prim_paths_expr=self.vehicle._stage_prefix,
            name="pegasus_arm_articulation",
        )
        self._arm_articulation.initialize()
        self._arm_controller = (
            self._arm_articulation.get_articulation_controller()
        )
        self._arm_controller.switch_dof_control_mode(
            self._dof_index,
            "effort",
        )

        print(
            f"[ArmController] Effort mode enabled for dof_index={self._dof_index}; "
            f"PD gains: stiffness={self.stiffness}, "
            f"damping={self.damping}, max_effort={self.max_effort}"
        )


    @staticmethod
    def _smoothstep(alpha):
        alpha = np.clip(alpha, 0.0, 1.0)
        return alpha * alpha * (3.0 - 2.0 * alpha)

    def start(self):
        self._elapsed = 0.0
        self._debug_elapsed = 0.0
        self._articulation = None
        self._joint = None
        self._dof_index = None
        self._arm_articulation = None
        self._arm_controller = None

    def stop(self):
        pass

    def reset(self):
        self._elapsed = 0.0
        self._articulation = None
        self._joint = None
        self._dof_index = None
        self._arm_articulation = None
        self._arm_controller = None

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

        self._resolve_joint()
        self._elapsed += float(dt)

        # Smoothly move from start -> end -> start.
        cycle = 2.0 * self.move_duration
        phase = self._elapsed % cycle

        if phase <= self.move_duration:
            alpha = phase / self.move_duration
            target = self.start_position + (
                self.end_position - self.start_position
            ) * self._smoothstep(alpha)
        else:
            alpha = (phase - self.move_duration) / self.move_duration
            target = self.end_position + (
                self.start_position - self.end_position
            ) * self._smoothstep(alpha)

        # Joint-space PD effort control through ArticulationController.
        positions = self._arm_articulation.get_joint_positions()
        velocities = self._arm_articulation.get_joint_velocities()
        position = float(positions[self._dof_index])
        velocity = float(velocities[self._dof_index])

        error = float(target) - position
        effort = self.stiffness * error - self.damping * velocity
        effort = float(np.clip(effort, -self.max_effort, self.max_effort))

        action = ArticulationAction(
            joint_efforts=np.array([effort], dtype=np.float32),
            joint_indices=np.array([self._dof_index], dtype=np.int32),
        )
        self._arm_controller.apply_action(action)

        self._debug_elapsed += float(dt)
        if self._debug_elapsed >= 1.0:
            self._debug_elapsed = 0.0
            print(
                f"[ArmController] joint={self.joint_name}, "
                f"target={target:.3f} rad, actual={position:.3f} rad, "
                f"effort={effort:.3f}, elapsed={self._elapsed:.2f} s"
            )

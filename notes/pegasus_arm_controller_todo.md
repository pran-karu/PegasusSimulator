# Pegasus arm-controller development notes

## Temporary runtime joint gains

The arm controller currently applies PhysX drive gains at runtime in
`examples/utils/arm_controller.py`:

- stiffness: 500.0
- damping: 50.0
- maximum effort: 100.0

This is intentional for the current controller-development phase because the
config2 Pegasus USD does not yet contain the final joint-drive configuration.

## Future USD cleanup phase

Bake the arm and gripper drive settings into the config2 USD, verify them in
Isaac Sim, and then remove the temporary runtime gain override from
`arm_controller.py`. Re-tune the values after the final USD articulation,
joint limits, payload, and controller design are settled.


Current diagnostic implementation: the arm test uses an explicit per-step PD effort command through dynamic-control because position targets alone did not move the joint. After the final config2 USD has proper PhysX joint-drive settings, remove or simplify this runtime effort path and validate the USD-authored gains.

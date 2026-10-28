# Vendored RoboTwin

This directory vendors code from the upstream RoboTwin repository:

- Upstream project: https://github.com/RoboTwin-Platform/RoboTwin
- Upstream commit: `bf44be51cf5717a5595ce59447f2cf5263d2aa95`
- Upstream license: MIT License

License compliance notes:

- The original upstream license is preserved in [`LICENSE`](./LICENSE).
- Files copied from RoboTwin remain subject to the MIT License in this directory.
- For this project, the only policy implementation is `policy/slap_policy`, a symlink to `experiments/robotwin/slap_policy` created by `experiments/robotwin/eval_robotwin_single.py`.
- `slap_policy` contains project-specific code authored for this repository and is not copied from the upstream `policy/*` subprojects.
- If code is later copied from any upstream subdirectory with an additional license notice, the corresponding license file and attribution must also be preserved.

Local modifications:

- RoboTwin is vendored under `third_party/RoboTwin` for easier integration with this project.
- Unused upstream policy implementations under `policy/` may be removed for redistribution.
- `script/eval_policy.py`: `eval_output_dir`, `resume` (skip finished episodes) and `skip_get_obs_within_replan` (only render observations when the policy replans).
- `envs/robot/robot.py`, `envs/robot/planner.py`: fall back to the mplib planner when cuRobo is not installed (`MplibPlanner.plan_batch`, `constraint_pose` accepted and ignored).

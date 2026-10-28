# SLAP: Predicting Semantic Latents for Robust and Efficient World-Action Models

SLAP (**S**emantic **L**atent **A**ction **P**rediction) is a world-action model on top of the
Wan2.2-TI2V-5B video diffusion transformer. Instead of denoising future video, a video expert reads
heavily-noised future frames together with the clean current observation, and at an intermediate
**readout layer K** two things are read out:

- **semantic latents**: a light per-camera decoder maps the video tokens to the features of a frozen
  vision encoder (DINOv3 by default; SigLIP2 / V-JEPA2 as ablations), trained with a cosine loss `L_REP`;
- **actions**: an action expert (hidden size 1024) shares joint attention with the video expert in a
  Mixture-of-Transformers and is trained with flow matching `L_Action`.

Only layers `[0, K]` of both experts are kept, and at inference the video expert runs **once** per
action chunk (its K/V are cached), so only the small action expert is iterated over the denoising steps.

## Code map

| Paper | Code |
| --- | --- |
| SLAP model, losses, inference | `src/slap/models/slap.py` (`SLAP`) |
| Video expert (Wan2.2 DiT) | `src/slap/models/wan/wan_video_dit.py` (`WanVideoDiT`) |
| Action expert | `src/slap/models/action_expert.py` (`ActionExpert`) |
| Mixture-of-Transformers, video K/V cache | `src/slap/models/vision_action_mot.py` (`VisionActionMoT`) |
| Semantic latent decoder, frozen encoders, `L_REP` | `src/slap/models/semantic_decoder.py` |
| Action-expert warm start | `scripts/init_action_expert.py` |
| Training loop | `src/slap/trainer.py` (`SLAPTrainer`), `src/slap/runtime.py` |

Attention mask: video tokens never attend to action tokens; the clean first frame does not attend to
future frames; action tokens attend to all video and action tokens.

## Setup

```bash
pip install -e .            # Python >= 3.10, CUDA GPU
```

Environment variables (all optional, with the defaults shown):

| Variable | Used for | Default |
| --- | --- | --- |
| `DIFFSYNTH_MODEL_BASE_PATH` | Wan2.2-TI2V-5B / VAE / T5 weights (downloaded on first use) | `./checkpoints` |
| `DIFFSYNTH_SKIP_DOWNLOAD` | `true`: never download, use the local weights only | `false` |
| `LIBERO_LEROBOT_ROOT` | LIBERO LeRobot datasets (`libero_*_no_noops_lerobot`) | `data/lerobot_libero` |
| `ROBOTWIN_LEROBOT_ROOT` | RoboTwin 2.0 LeRobot dataset | `data/robotwin2.0-lerobot` |
| `UR5E_LEROBOT_ROOT` | UR5e LeRobot dataset | `data/real_robot_lerobot` |
| `SLAP_OUTPUT_ROOT` | training runs and evaluation results | `./runs` |
| `ROBOTWIN_ROOT` | RoboTwin 2.0 checkout with assets | `third_party/RoboTwin` |
| `LIBERO_PLUS_ROOT` | LIBERO-Plus checkout | `third_party/LIBERO-plus` |
| `WANDB_ENTITY` | wandb workspace (`wandb.enabled=true`) | none |

Credentials (`HF_TOKEN`, `WANDB_API_KEY`) are read from the environment and are never stored in this repo.

## Training

```bash
# 1. Action-expert warm start (once): interpolate the 5B video DiT to hidden size 1024.
python scripts/init_action_expert.py --output checkpoints/action_expert_init_1024.pt

# 2. T5 prompt embeddings (once per dataset).
bash scripts/precompute_text_embeds.sh 8 task=slap_libero

# 3. Train (accelerate + DeepSpeed ZeRO-2). The dataset statistics are written next to the run.
bash scripts/train.sh 8 task=slap_libero
bash scripts/train.sh 8 task=slap_robotwin
# multi-node: NNODES=2 NODE_RANK=<rank> MASTER_ADDR=<host> RUN_ID=<shared id> bash scripts/train.sh 8 task=slap_libero
```

Resume with `resume=<run>/checkpoints/state/step_xxx` (full state) or initialize from weights only
with `resume=<run>/checkpoints/weights/step_xxx.pt`.

### Experiment configs (`configs/task/`)

| Config | Setting |
| --- | --- |
| `slap_libero` | SLAP, LIBERO, DINOv3 targets, K=15, agent + wrist camera |
| `slap_libero_{10,20,30}demos` | demonstrations per task |
| `slap_libero_readout{8,29}` | readout layer K |
| `slap_libero_siglip2`, `slap_libero_vjepa2` | semantic encoder |
| `slap_libero_action_only` | no semantic latent prediction (`L_Action` only) |
| `slap_libero_video_fm` | conventional WAM: latent video flow matching, K=29, joint video + action denoising |
| `slap_robotwin` | RoboTwin 2.0, 3 cameras |
| `slap_ur5e`, `slap_ur5e_finetune` | UR5e real robot (from scratch / from LIBERO weights) |

## Evaluation

Pass the training task with `TASK=...` so the evaluation model matches the checkpoint (e.g. its readout layer).

```bash
CKPT=runs/slap_libero/<run>/checkpoints/weights/step_xxx.pt

# LIBERO (50 trials per task, one persistent worker per GPU; re-running resumes)
bash scripts/eval_libero.sh $CKPT libero_spatial libero_object libero_goal libero_10
TASK=slap_libero_readout8 bash scripts/eval_libero.sh $CKPT libero_10

# LIBERO-Plus (1 trial per perturbed task, summarized per perturbation dimension)
LIBERO_PLUS_ROOT=/path/to/LIBERO-plus bash scripts/eval_libero_plus.sh $CKPT
TASK_FILE=experiments/libero_plus/task_lists/tasks_camera.txt bash scripts/eval_libero_plus.sh $CKPT libero_spatial

# RoboTwin 2.0 (clean + randomized for every task)
bash scripts/eval_robotwin.sh runs/slap_robotwin/<run>/checkpoints/weights/step_xxx.pt

# Inference latency (random weights, no checkpoint)
python benchmark/benchmark_latency.py --readout-layers 8 15 29
```

`third_party/RoboTwin` is a vendored copy of RoboTwin 2.0 with the local changes listed in
`third_party/RoboTwin/README.vendor.md`; download its assets as described in its README (or point
`ROBOTWIN_ROOT` to an existing installation). The SLAP policy plugin lives in
`experiments/robotwin/slap_policy` and is symlinked into `RoboTwin/policy/` automatically.

## Checkpoints

`SLAP.save_checkpoint` stores the MoT (only layers `[0, K]`), the proprio encoder and the semantic
decoder; the frozen vision encoder is not saved. `SLAP.load_checkpoint` also loads checkpoints from
the earlier FastWAM / REPA code base: blocks above K are dropped and the REPA projection heads are
mapped onto the semantic decoder.

## License

MIT; see `LICENSE`. This code builds on [FastWAM](https://github.com/yuantianyuan01/FastWAM) (MIT). `third_party/RoboTwin` keeps its own license.

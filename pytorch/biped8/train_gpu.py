# Starts PPO or SAC training of the 8-joint biped on a GPU machine.
#
# One-time setup on the other laptop (from the repo root):
#   pip install -r requirements.txt
#   pip install torch --index-url https://download.pytorch.org/whl/cu124   # a CUDA build of PyTorch
#                                                                           # (plain `pip install torch` on
#                                                                           # Windows gives a CPU-only build)
# Then, from this folder (pytorch/biped8):
#   python train_gpu.py                       # continue from the shipped easier-stairs checkpoint
#   python train_gpu.py --fresh               # start from a new random network instead
#   python train_gpu.py --resume runs/<run>/checkpoints/checkpoint-N.pt
#   python train_gpu.py --watch               # also open the MuJoCo viewer
#   python train_gpu.py -- --parallel-size 8  # anything after "--" goes to the training script
#   python train_gpu.py --algo sac            # SAC (sac_continuous_action.py), new networks
#   python train_gpu.py --algo sac --resume runs/<sac run>/checkpoints/checkpoint-N.pt
#
# What the GPU does and doesn't speed up: the network forward/backward passes
# run on it, but the MuJoCo simulation always runs on the CPU. PPO with one env
# and its small network gains little; it pays off with more envs per update
# (--parallel-size). SAC does a gradient update on a 256-sample batch through
# five 256-wide networks after *every* env step, so it gains much more.
#
# Output goes to runs/Biped8-v0__<exp-name>__<seed>__<time>/ like every other run;
# copy a checkpoint from there back to this laptop to replay it with
# ppo_replay.py / sac_replay.py.
import argparse
import os
import subprocess
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_PPO_CHECKPOINT = os.path.join("pretrained", "easier_stairs_ppo_easier3_163840.pt")
SCRIPTS = {"ppo": "ppo_continuous_action.py", "sac": "sac_continuous_action.py"}
DEFAULT_SCENE = "8dof_biped_stable_fusion_easier_stairs.xml"


def main():
    parser = argparse.ArgumentParser(description="PPO or SAC training of the biped on a GPU")
    parser.add_argument("--algo", choices=list(SCRIPTS), default="ppo")
    parser.add_argument("--exp-name", default=None, help="default: ppo_gpu / sac_gpu")
    parser.add_argument("--seed", type=int, default=2, help="differs from this laptop's runs (seed 1)")
    parser.add_argument("--xml-file", default=DEFAULT_SCENE, help="scene in robots/8dof_biped/")
    parser.add_argument("--resume", default=None,
                        help="checkpoint to continue from (PPO default: the shipped easier-stairs one; "
                             "SAC default: none, it can't load PPO checkpoints)")
    parser.add_argument("--fresh", action="store_true", help="ignore --resume, start a new network")
    parser.add_argument("--watch", action="store_true", help="open the training window (PPO only)")
    parser.add_argument("--allow-cpu", action="store_true", help="run even if no GPU is found")
    args, extra = parser.parse_known_args()
    extra = [a for a in extra if a != "--"]
    exp_name = args.exp_name or f"{args.algo}_gpu"
    resume = args.resume or (DEFAULT_PPO_CHECKPOINT if args.algo == "ppo" else None)
    if args.watch and args.algo != "ppo":
        sys.exit("--watch is only available for PPO")

    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}  (PyTorch {torch.__version__}, CUDA {torch.version.cuda})")
    elif args.allow_cpu:
        print("no GPU found -- training on the CPU (--allow-cpu)")
    else:
        sys.exit(f"PyTorch {torch.__version__} can't see a GPU (torch.version.cuda={torch.version.cuda}).\n"
                 "Install a CUDA build, e.g.\n"
                 "  pip install torch --index-url https://download.pytorch.org/whl/cu124\n"
                 "or pass --allow-cpu to train on the CPU anyway.")

    command = [sys.executable, "-u", SCRIPTS[args.algo],
               "--exp-name", exp_name, "--seed", str(args.seed),
               "--xml-file", args.xml_file, "--cuda"]
    if resume and not args.fresh:
        # accept a path relative to where you are or to this folder
        candidates = [os.path.abspath(resume), os.path.join(HERE, resume)]
        found = [p for p in candidates if os.path.exists(p)]
        if not found:
            sys.exit(f"checkpoint not found: {resume} (use --fresh to start from scratch)")
        command += ["--resume-checkpoint", found[0]]
    if args.watch:
        command.append("--watch")
    command += extra
    print("running:", " ".join(command))
    sys.exit(subprocess.call(command, cwd=HERE))


if __name__ == "__main__":
    main()

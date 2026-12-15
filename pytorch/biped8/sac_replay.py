# Replays a trained sac_continuous_action.py policy on the 8-joint biped --
# ppo_replay.py with the newest *SAC* run as the default checkpoint. Same
# options (--checkpoint, --xml-file, --episodes, --max-steps, --video, --speed).
#
#   python sac_replay.py --xml-file 8dof_biped_stable_fusion_easier_stairs.xml
#
# The actor acts greedily: tanh(mean), scaled to the joint limits, no sampling.
from ppo_replay import main

if __name__ == "__main__":
    main(algo="sac")

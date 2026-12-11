#pragma once

// One policy step: raw observation (OBS_SIZE floats) -> action (ACTION_SIZE floats).
void policy_step(const float *obs, float *action);

// Runs every recorded test observation; returns the largest |C - PyTorch| action difference.
float policy_max_error(void);

// Runs `steps` policy steps (the timed part of every benchmark); returns a checksum.
float policy_run(int steps);

// Working memory (activations) and the network's constant data, in bytes.
int policy_ram_bytes(void);
long policy_flash_bytes(void);

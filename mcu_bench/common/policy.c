// The PPO policy as plain C, shared by every target (ESP32s, Pi Pico, Arduinos, Linux Pis).
// Same maths as ppo_replay.py: normalise the observation, run mean_net
// (27 -> 64 -> 64 -> 8, tanh between layers), clip to the action limits.
#include <math.h>

// The weights are constant data. Most chips read constants straight from flash,
// but an AVR (Arduino Uno/Nano/Mega) has separate program and data memories: its
// 2-8 KB of RAM can't hold 25 KB of weights, so they stay in flash (PROGMEM) and
// are fetched with pgm_read_float.
#if defined(__AVR__)
#include <avr/pgmspace.h>
#define POLICY_CONST PROGMEM
#define LOADF(p) pgm_read_float(p)
#else
#define POLICY_CONST
#define LOADF(p) (*(p))
#endif

#include "policy.h"
#include "policy_data.h"

static float x[OBS_SIZE], h1[HIDDEN_SIZE], h2[HIDDEN_SIZE];

static void dense(const float *w, const float *b, const float *in, int n_in, float *out, int n_out, int use_tanh) {
  for (int o = 0; o < n_out; o++) {
    const float *row = w + o * n_in;
    float sum = LOADF(&b[o]);
    for (int i = 0; i < n_in; i++) sum += LOADF(&row[i]) * in[i];
    out[o] = use_tanh ? tanhf(sum) : sum;
  }
}

void policy_step(const float *obs, float *action) {
  for (int i = 0; i < OBS_SIZE; i++) {
    float v = (obs[i] - LOADF(&OBS_MEAN[i])) * LOADF(&OBS_INV_STD[i]);
    x[i] = v > 10.0f ? 10.0f : (v < -10.0f ? -10.0f : v);
  }
  dense(W1, B1, x, OBS_SIZE, h1, HIDDEN_SIZE, 1);
  dense(W2, B2, h1, HIDDEN_SIZE, h2, HIDDEN_SIZE, 1);
  dense(W3, B3, h2, HIDDEN_SIZE, action, ACTION_SIZE, 0);
  for (int a = 0; a < ACTION_SIZE; a++) {
    float low = LOADF(&ACTION_LOW[a]), high = LOADF(&ACTION_HIGH[a]);
    if (action[a] < low) action[a] = low;
    if (action[a] > high) action[a] = high;
  }
}

#ifndef POLICY_NO_TESTS
// copies recorded test observation t into RAM (it may live in flash)
static void load_test_obs(int t, float *obs) {
  for (int i = 0; i < OBS_SIZE; i++) obs[i] = LOADF(&TEST_OBS[t * OBS_SIZE + i]);
}

float policy_max_error(void) {
  float obs[OBS_SIZE], action[ACTION_SIZE], worst = 0.0f;
  for (int t = 0; t < N_TESTS; t++) {
    load_test_obs(t, obs);
    policy_step(obs, action);
    for (int a = 0; a < ACTION_SIZE; a++) {
      float err = fabsf(action[a] - LOADF(&TEST_ACTIONS[t * ACTION_SIZE + a]));
      if (err > worst) worst = err;
    }
  }
  return worst;
}

float policy_run(int steps) {
  // `steps` policy steps over the recorded observations; returns a checksum so
  // the compiler can't drop the work
  float obs[OBS_SIZE], action[ACTION_SIZE], checksum = 0.0f;
  for (int s = 0; s < steps; s++) {
    load_test_obs(s % N_TESTS, obs);
    policy_step(obs, action);
    checksum += action[s % ACTION_SIZE];
  }
  return checksum;
}
#endif

int policy_ram_bytes(void) { return (int)(sizeof(x) + sizeof(h1) + sizeof(h2)); }

long policy_flash_bytes(void) {
  // the network only: weights, biases, normaliser, limits (not the test data)
  return (long)(sizeof(W1) + sizeof(B1) + sizeof(W2) + sizeof(B2) + sizeof(W3) + sizeof(B3) +
                sizeof(OBS_MEAN) + sizeof(OBS_INV_STD) + sizeof(ACTION_LOW) + sizeof(ACTION_HIGH));
}

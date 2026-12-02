# Simple Biped Environment — Plan (Short Version, Simplified English)

This document uses short sentences and simple words. This is the style of
ASD-STE100 (Simplified Technical English). One idea is in each sentence.

## Goal

The project has code to train a robot with the A3C method. Today the code
uses a standard robot, Walker2d-v5. You want the code to use your own
robot instead. The robot file is here: `simple_biped/simple_biped_stable.xml`.

Do this work in a new folder: `pytorch/biped/`. Do not change the old
folder `pytorch/mujoco/`. The old folder must still work.

## Rules

- The robot must try to stand. The robot must not try to walk yet.
- The observation has 19 numbers. The action has 4 numbers.
- The environment ID is `SimpleBiped-v0`.
- The robot falls when its tilt is more than 50 degrees. 50 degrees is
  0.8727 radians.
- The robot falls when its height is below -0.1 m or above 0.1 m.
- One episode has at most 1500 steps.
- Use the robot file at `simple_biped/simple_biped_stable.xml`. Do not
  copy this file to a new place.
- The reward has three parts. Add a reward for staying up. Add a reward
  for forward speed. Subtract a cost for big actions.

## Part 1: Make the settings file

Make the file `pytorch/biped/constants.py`. Put all the numbers from the
Rules section into this file.

Copy two files with no changes:
- Copy `pytorch/mujoco/model.py` to `pytorch/biped/model.py`.
- Copy `pytorch/mujoco/shared_optim.py` to `pytorch/biped/shared_optim.py`.

Steps:
1. Write a test for the numbers in `constants.py`.
2. Run the test. The test must fail. The file does not exist yet.
3. Make the file.
4. Run the test again. The test must pass now.
5. Save your work with git.

## Part 2: Make two math functions

Make the file `pytorch/biped/biped_env.py`. Put two functions in this
file.

Function 1: `rotate_vector_by_quat`. This function turns a vector with a
quaternion.

Function 2: `tilt_from_quat`. This function finds the tilt angle of the
robot. Use this formula:
1. Turn the vector `(0, 0, -1)` with the opposite quaternion.
2. Take the z-part of the result. Call it `gz`.
3. The tilt angle is `arccos(-gz)`.

Steps:
1. Write three tests for these functions.
   - Test A: a robot with no tilt has a tilt angle of 0.
   - Test B: a robot that only turns left or right has a tilt angle of 0.
   - Test C: a robot tilted 30 degrees one way, then 30 degrees another
     way, has a tilt angle of 41.41 degrees. This number comes from real
     checks done before.
2. Run the tests. The tests must fail. The functions do not exist yet.
3. Write the two functions.
4. Run the tests again. The tests must pass now.
5. Save your work with git.

## Part 3: Make the robot environment

Add a class to `pytorch/biped/biped_env.py`. Call it `BipedEnv`.

The class must do five things:
- Load the robot file and set the observation size to 19.
- Build the observation: the height, the quaternion, the 4 joint angles,
  and the 10 velocity values.
- Add random noise to the start position. Use the noise value from the
  settings file.
- Compute the reward with the formula from the Rules section.
- End the episode when the robot falls. The robot falls when the height
  is wrong, or when the tilt angle is too big.

After the class, add one line of code. This line registers the
environment under the ID `SimpleBiped-v0`. Check first if the ID is
already registered. This stops an error on a second import.

Steps:
1. Write tests for the class. Add these tests:
   - The environment loads. The sizes are correct.
   - A reset gives a normal, finite observation.
   - Two resets with different seeds give different results.
   - A zero action does not end the episode. The reward is near 1.
   - An action at the max value does not break the step.
   - 200 random steps do not break. Numbers stay finite.
   - A tilt of 49.9 degrees does not end the episode.
   - A tilt of 50.1 degrees ends the episode.
   - A second import of the file does not cause an error.
2. Run the tests. The tests must fail. The class does not exist yet.
3. Write the class.
4. Run the tests again. The tests must pass now.
5. Save your work with git.

## Part 4: Connect the robot to the training code

Copy `pytorch/mujoco/worker.py` to `pytorch/biped/worker.py`. Add one new
line: `import biped_env`. Put this line before the line `gym.make(...)`.

Copy `pytorch/mujoco/train.py` to `pytorch/biped/train.py`. Do not
change this file.

Steps:
1. Write four tests.
   - A test that `worker.py` imports `biped_env` on its own.
   - A test for the learning-rate function. Check the math is correct.
   - A test that `train.py` can load with no error.
   - A test that the robot and the neural network work together. Send
     one observation in. Get one action out. Take one step.
2. Run the tests. The tests must fail. The files do not exist yet.
3. Copy and edit the files.
4. Run the tests again. The tests must pass now.
5. Save your work with git.

## Done

After Part 4, the new robot can train with the same training code as
Walker2d-v5. The task for now is only "stand up." Walking is a later
task.

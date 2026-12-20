# Assignment 2 · Treasure Hunt and Highway Simulation

Part A uses value iteration to choose ship movements in a stochastic treasure-hunt grid. The state tracks the ship, both pirates, and the remaining treasure. Part B includes a highway simulator with a starter agent and a fixed-action demo.

## Problem statement

Open `A2-Intro-to-AI-Release.pdf` at the top of the original `A2` folder. If you are browsing this repository on GitHub, use the copy distributed with the course materials.

## Methodology and demos

### Part A · Treasure Hunt

The agent models the grid as a Markov decision process. Each state records the ship position, the two pirate positions, and a bitmask of uncollected treasures. It precomputes transition probabilities for the ship and pirates to account for wind, movement boundaries, and pirate behavior.

Value iteration estimates the expected discounted return for each action, using the rewards for movement, treasure, reaching the fort, and encountering pirates. The agent keeps the best action at each state and stops when the values converge or the planning time is nearly exhausted. The runner reports the mean discounted score over multiple episodes.

![Treasure Hunt agent navigating the grid in a recorded episode](docs/media/treasure-hunt.gif)

### Part B · Highway simulator

The simulator gives the agent its current speed, lane, and nearest-vehicle distances by lane. The action space covers speed changes, lane changes, and a no-op. The demo selects the no-op at every step while the surrounding traffic moves. The starter file contains the interface for implementing a learned driving policy.

![Highway demo with the green controlled car and red traffic cars](docs/media/highway-demo.gif)

## Setup

Use Python 3.10 or 3.11. Run these commands from the repository root. In Windows PowerShell, use `py -3.10` in place of `python` for the first command if you use the Python launcher.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r A2-starter-code/requirements.txt
```

On Linux or macOS, install with `.venv/bin/python -m pip install -r A2-starter-code/requirements.txt` and replace `.\.venv\Scripts\python.exe` with `.venv/bin/python` below.

## Part A · Treasure Hunt

```powershell
.\.venv\Scripts\python.exe A2-starter-code/part_a/run.py --layout_file A2-starter-code/part_a/tests/1/layout.txt --prob_file A2-starter-code/part_a/tests/1/prob.txt --num_runs 3 --T 15 --output_dir outputs/treasure-hunt
```

Open `outputs/treasure-hunt/0.gif`, `1.gif`, or `2.gif` in a browser. The terminal prints the mean discounted score. Swap both `tests/1` paths for `tests/2` or `tests/3` to try a different map.

## Part B · Highway simulator

```powershell
.\.venv\Scripts\python.exe A2-starter-code/part_b/run.py --demo --num_runs 1 --T 15 --df 0.99 --output_dir outputs/highway
```

Open `outputs/highway/0.gif` in a browser. Demo mode keeps the controlled car in its initial lane at its initial speed. The starter agent still needs a driving policy.

# Assignment 2 · Treasure Hunt and Highway Simulation

Part A uses value iteration to choose ship movements in a stochastic treasure-hunt grid. The state tracks the ship, both pirates, and the remaining treasure. Part B includes a highway simulator with a starter agent and a fixed-action demo.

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

## Screenshots

- `screenshots/treasure-hunt.png` · Capture a GIF frame showing the ship, a pirate, treasure, and the fort. Pick a frame where the route is visible.
- `screenshots/treasure-hunt-score.png` · Capture the terminal command and the printed `score` together.
- `screenshots/highway-demo.png` · Capture the green controlled car alongside red traffic cars. Caption it as a fixed-action simulator demo.

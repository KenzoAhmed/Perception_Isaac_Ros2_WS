"""
Noisy Track Data Generator
===========================
Reads track JSON files from inputs/JSON/train/ and generates noisy variants
in inputs/JSON/noisy_inputs/ across 6 categories:
  1. missing_colors   – some cone colors set to "unknown"
  2. swapped_colors   – blue<->yellow swapped on ~70% of one color randomly
  3. missing_cones    – some cones removed entirely
  4. ghost_cones      – fake cones inserted near existing ones
  5. noise_in_position– Gaussian noise added to x,y coordinates
  6. combinations     – 2-3 of the above applied together
"""

import json
import os
import sys
import copy
import random
import math

# ──────────────────────── Configuration ────────────────────────
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
INPUT_DIR = os.path.join(SCRIPT_DIR, "inputs", "JSON", "train")
OUTPUT_BASE = os.path.join(SCRIPT_DIR, "inputs", "JSON", "noisy_inputs")

SUBFOLDER_NAMES = [
    "missing_colors",
    "swapped_colors",
    "missing_cones",
    "ghost_cones",
    "noise_in_position",
    "combinations",
]

# Noise parameters
MISSING_COLOR_RATIO = (0.10, 0.30)   # fraction of cones whose color -> "unknown"
SWAP_COLOR_RATIO = 0.70              # 70% of one randomly-chosen color get swapped
MISSING_CONE_RATIO = (0.05, 0.20)    # fraction of cones to remove
GHOST_CONE_RATIO = 0.25              # fraction of extra cones to insert
GHOST_OFFSET_MAX = 5.0               # max offset (metres) for ghost cones
POSITION_NOISE_SIGMA = (0.3, 1.0)    # Gaussian σ range (metres)

VALID_SWAP_COLORS = {"blue", "yellow"}
ALL_NOISE_FUNCTIONS = []              # populated by decorator below


# ──────────────────────── Helpers ──────────────────────────────

def _register(fn):
    """Decorator that registers a noise function (all except 'combination')."""
    ALL_NOISE_FUNCTIONS.append(fn)
    return fn


def _random_in(low, high):
    return random.uniform(low, high)


def _gauss(sigma):
    return random.gauss(0, sigma)


# ──────────────────────── Noise Functions ──────────────────────

@_register
def apply_missing_colors(track):
    """Set a random 10-30 % of cone colors to 'unknown'."""
    t = copy.deepcopy(track)
    n = len(t["color"])
    if n == 0:
        return t
    ratio = _random_in(*MISSING_COLOR_RATIO)
    count = max(1, int(n * ratio))
    indices = random.sample(range(n), min(count, n))
    for i in indices:
        t["color"][i] = "unknown"
    return t


@_register
def apply_swapped_colors(track):
    """Pick one of blue/yellow at random; swap 70 % of that color to the other."""
    t = copy.deepcopy(track)
    n = len(t["color"])
    if n == 0:
        return t

    # Choose which colour to attack
    target_color = random.choice(["blue", "yellow"])
    other_color = "yellow" if target_color == "blue" else "blue"

    # Collect indices that carry the target colour
    target_indices = [i for i in range(n) if t["color"][i] == target_color]
    if not target_indices:
        return t

    swap_count = max(1, int(len(target_indices) * SWAP_COLOR_RATIO))
    chosen = random.sample(target_indices, min(swap_count, len(target_indices)))
    for i in chosen:
        t["color"][i] = other_color
    return t


@_register
def apply_missing_cones(track):
    """Remove 5-20 % of cones entirely (x, y, and color entries)."""
    t = copy.deepcopy(track)
    n = len(t["color"])
    if n == 0:
        return t
    ratio = _random_in(*MISSING_CONE_RATIO)
    count = max(1, int(n * ratio))
    remove_indices = set(random.sample(range(n), min(count, n)))
    t["x"] = [v for i, v in enumerate(t["x"]) if i not in remove_indices]
    t["y"] = [v for i, v in enumerate(t["y"]) if i not in remove_indices]
    t["color"] = [v for i, v in enumerate(t["color"]) if i not in remove_indices]
    return t


@_register
def apply_ghost_cones(track):
    """Insert ~25 % extra cones near existing ones with random offsets."""
    t = copy.deepcopy(track)
    n = len(t["color"])
    if n == 0:
        return t
    ghost_count = max(1, int(n * GHOST_CONE_RATIO))
    for _ in range(ghost_count):
        ref = random.randint(0, n - 1)
        angle = random.uniform(0, 2 * math.pi)
        dist = random.uniform(0.5, GHOST_OFFSET_MAX)
        gx = t["x"][ref] + dist * math.cos(angle)
        gy = t["y"][ref] + dist * math.sin(angle)
        gc = random.choice(["blue", "yellow"])
        # Insert at a random position to make it harder to detect
        insert_pos = random.randint(0, len(t["x"]))
        t["x"].insert(insert_pos, gx)
        t["y"].insert(insert_pos, gy)
        t["color"].insert(insert_pos, gc)
    return t


@_register
def apply_noise_in_position(track):
    """Add Gaussian noise (σ 0.3–1.0 m) to every cone's x and y."""
    t = copy.deepcopy(track)
    sigma = _random_in(*POSITION_NOISE_SIGMA)
    t["x"] = [v + _gauss(sigma) for v in t["x"]]
    t["y"] = [v + _gauss(sigma) for v in t["y"]]
    return t


def apply_combination(track):
    """Apply 2-3 randomly chosen noise functions in sequence."""
    k = random.randint(2, 3)
    chosen_fns = random.sample(ALL_NOISE_FUNCTIONS, k)
    t = copy.deepcopy(track)
    for fn in chosen_fns:
        t = fn(t)
    return t


# Map subfolder name → generator function
GENERATORS = {
    "missing_colors":    apply_missing_colors,
    "swapped_colors":    apply_swapped_colors,
    "missing_cones":     apply_missing_cones,
    "ghost_cones":       apply_ghost_cones,
    "noise_in_position": apply_noise_in_position,
    "combinations":      apply_combination,
}


# ──────────────────────── Main ─────────────────────────────────

def main():
    # Validate input directory
    if not os.path.isdir(INPUT_DIR):
        print(f"[ERROR] Input directory not found: {INPUT_DIR}")
        sys.exit(1)

    # Collect all JSON files
    json_files = sorted(
        [f for f in os.listdir(INPUT_DIR) if f.endswith(".json")]
    )
    if not json_files:
        print(f"[ERROR] No .json files found in {INPUT_DIR}")
        sys.exit(1)

    print(f"Found {len(json_files)} track files in {INPUT_DIR}")

    # Create output directories
    for name in SUBFOLDER_NAMES:
        out_dir = os.path.join(OUTPUT_BASE, name)
        os.makedirs(out_dir, exist_ok=True)
    print(f"Output directory: {OUTPUT_BASE}")

    # Process each track file
    total_generated = 0
    for idx, fname in enumerate(json_files, 1):
        filepath = os.path.join(INPUT_DIR, fname)
        with open(filepath, "r") as f:
            track = json.load(f)

        for subfolder, gen_fn in GENERATORS.items():
            noisy_track = gen_fn(track)
            out_path = os.path.join(OUTPUT_BASE, subfolder, fname)
            with open(out_path, "w") as f:
                json.dump(noisy_track, f)
            total_generated += 1

        if idx % 20 == 0 or idx == len(json_files):
            print(f"  Processed {idx}/{len(json_files)} tracks ...")

    print(f"\nDone! Generated {total_generated} noisy track files across "
          f"{len(SUBFOLDER_NAMES)} categories.")


if __name__ == "__main__":
    main()

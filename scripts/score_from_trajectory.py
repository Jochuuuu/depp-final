"""Locally reproduce the competition score formula from a run's saved output.

Score = 10000*num_soups + 10*(horizon - last_soup_timestep) + (horizon - first_soup_timestep) - penalty
Penalty = min(100*timeouts, 5000)
Score = 0 if no soup delivered.

Requires the run's config to have set logging.save_trajectory_pickle: true and
logging.save_episode_summary: true (both already set in the configs/test_*.yaml
files in this repo). No changes to src/logging_utils.py or src/runner.py are
needed: env.step()'s info already carries everything used here end-to-end
(info["agent_infos"][i] has elapsed_ms/timeout_action_replaced/
invalid_action_replaced per src/policy_wrappers.py::SafeActionWrapper, and the
terminal step's info["episode"]["ep_game_stats"]["soup_delivery"] has
per-player delivery timesteps).

Ambiguity in the assignment's rules not resolved here: whether "timeouts" in
the penalty formula counts only hard time-budget violations
(timeout_action_replaced) or also invalid-action substitutions
(invalid_action_replaced). This script conservatively counts both, which
overestimates the penalty and gives a lower-bound score estimate.

Usage:
    python -m scripts.score_from_trajectory --run-dir outputs/test_scenario1_state --horizon 250
    python -m scripts.score_from_trajectory --run-dir outputs/test_scenario1_state --horizon 250 --agent-in-config agent_1
"""

from __future__ import annotations

import argparse
import csv
import pickle
from pathlib import Path
from typing import Any

from overcooked_ai_py.mdp.overcooked_mdp import OvercookedGridworld, Recipe


def ensure_recipe_configured(layout_name: str | None):
    """Unpickling a trajectory deserializes Recipe/OvercookedState objects,
    which requires Recipe to have been globally configured first (normally
    done as a side effect of building an mdp). Try to match the run's own
    layout; fall back to a generic default configuration for custom
    layout-file runs where from_layout_name can't find the file by name --
    we only need Recipe's class-level flags set for pickle.load to succeed,
    not an exact reconstruction of the original mdp.
    """
    if Recipe._configured:
        return
    if layout_name:
        try:
            OvercookedGridworld.from_layout_name(layout_name)
            return
        except Exception:
            pass
    Recipe.configure({})


def load_episode_metadata(run_dir: Path) -> tuple[dict[int, bool], str | None]:
    episodes_csv = run_dir / "episodes.csv"
    if not episodes_csv.exists():
        raise FileNotFoundError(
            f"{episodes_csv} not found. Set logging.save_episode_summary: true in the run's config."
        )
    role_swap_by_episode: dict[int, bool] = {}
    layout_name = None
    with episodes_csv.open("r", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            role_swap_by_episode[int(row["episode_id"])] = str(row["role_swap"]).strip().lower() == "true"
            layout_name = layout_name or row.get("layout_name")
    return role_swap_by_episode, layout_name


def score_episode(trajectory: list[tuple], horizon: int, our_agent_index: int) -> dict[str, Any]:
    final_info = trajectory[-1][4] if trajectory else {}
    game_stats = final_info.get("episode", {}).get("ep_game_stats", {})
    soup_delivery = game_stats.get("soup_delivery", [[], []])
    all_soup_timesteps = sorted(list(soup_delivery[0]) + list(soup_delivery[1]))
    num_soups = len(all_soup_timesteps)

    timeout_count = 0
    for (_state, _joint_action, _reward, _done, info) in trajectory:
        agent_infos = info.get("agent_infos", [{}, {}]) if isinstance(info, dict) else [{}, {}]
        if our_agent_index >= len(agent_infos):
            continue
        our_info = agent_infos[our_agent_index] or {}
        if our_info.get("timeout_action_replaced") or our_info.get("invalid_action_replaced"):
            timeout_count += 1

    if num_soups == 0:
        return {"score": 0, "num_soups": 0, "first_soup_timestep": None, "last_soup_timestep": None, "timeout_count": timeout_count}

    first_soup_t = all_soup_timesteps[0]
    last_soup_t = all_soup_timesteps[-1]
    penalty = min(100 * timeout_count, 5000)
    score = 10000 * num_soups + 10 * (horizon - last_soup_t) + (horizon - first_soup_t) - penalty
    return {
        "score": max(score, 0),
        "num_soups": num_soups,
        "first_soup_timestep": first_soup_t,
        "last_soup_timestep": last_soup_t,
        "timeout_count": timeout_count,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=str, required=True, help="e.g. outputs/test_scenario1_state")
    parser.add_argument("--horizon", type=int, required=True)
    parser.add_argument(
        "--agent-in-config",
        type=str,
        default="agent_0",
        choices=["agent_0", "agent_1"],
        help="Which policies.<agent_x> slot StudentAgent occupies in the run's YAML config (before any role_swap).",
    )
    args = parser.parse_args()

    run_dir = Path(args.run_dir)
    traj_dir = run_dir / "trajectories"
    if not traj_dir.exists():
        raise FileNotFoundError(
            f"{traj_dir} not found. Set logging.save_trajectory_pickle: true in the run's config."
        )

    base_index = 0 if args.agent_in_config == "agent_0" else 1
    role_swap_by_episode, layout_name = load_episode_metadata(run_dir)
    ensure_recipe_configured(layout_name)

    results = []
    for pkl_path in sorted(traj_dir.glob("episode_*.pkl")):
        episode_id = int(pkl_path.stem.split("_")[-1])
        role_swap = role_swap_by_episode.get(episode_id, False)
        our_agent_index = (1 - base_index) if role_swap else base_index

        with pkl_path.open("rb") as f:
            trajectory = pickle.load(f)

        result = score_episode(trajectory, args.horizon, our_agent_index)
        result["episode_id"] = episode_id
        result["role_swap"] = role_swap
        results.append(result)

    if not results:
        print("No trajectory pickles found.")
        return

    scores = [r["score"] for r in results]
    soups = [r["num_soups"] for r in results]
    timeouts = [r["timeout_count"] for r in results]

    print(f"{'episode':>8} {'role_swap':>10} {'soups':>6} {'first_t':>8} {'last_t':>7} {'timeouts':>9} {'score':>8}")
    for r in results:
        print(
            f"{r['episode_id']:>8} {str(r['role_swap']):>10} {r['num_soups']:>6} "
            f"{str(r['first_soup_timestep']):>8} {str(r['last_soup_timestep']):>7} "
            f"{r['timeout_count']:>9} {r['score']:>8}"
        )

    print()
    print(f"episodes: {len(results)}")
    print(f"mean score: {sum(scores) / len(scores):.1f}  min: {min(scores)}  max: {max(scores)}")
    print(f"mean soups: {sum(soups) / len(soups):.2f}")
    print(f"total timeout/invalid-action events: {sum(timeouts)}")


if __name__ == "__main__":
    main()

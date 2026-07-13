"""Corre StudentAgent en todos los escenarios y muestra el score oficial.

El agente NUNCA cambia: es siempre policies/template.py. Lo unico que cambia
entre escenarios es el layout y el companero.

Uso:
    python -m scripts.run_scenarios                 # todos los escenarios
    python -m scripts.run_scenarios --scenario 3    # solo uno
    python -m scripts.run_scenarios --seeds 67 68 69 --horizon 400

Score (formula del profesor):
    10000*sopas + 10*(horizon - t_ultima_sopa) + (horizon - t_primera_sopa) - min(100*timeouts, 5000)
    0 si no se entrega ninguna sopa.
"""

from __future__ import annotations

import argparse
import random

import numpy as np
from overcooked_ai_py.agents.agent import Agent, AgentPair
from overcooked_ai_py.mdp.actions import Action

from src.environment import build_env
from src.observations import ObservationBuilder
from src.policy_loader import build_builtin_agent, build_policy
from src.policy_wrappers import wrap_agent

STUDENT = {
    "type": "python_class",
    "path": "policies/template.py",
    "class_name": "StudentAgent",
    "name": "student",
    "config": {},
    "random_action_prob": 0.0,
    "max_action_time_ms": 100,
    "invalid_action": "stay",
    "timeout_action": "stay",
}

# layout_name, layout_file, companero, p_sticky, p_random
SCENARIOS = {
    1: ("asymmetric_advantages", None, "greedy_full_task", 0.00, 0.00),
    2: ("coordination_ring", None, "greedy_full_task", 0.25, 0.00),
    3: ("counter_circuit", None, "greedy_full_task", 0.25, 0.15),
    4: (None, "configs/layouts/scenario_4.layout", "random_motion", 0.00, 0.00),
}


class StickyPartner(Agent):
    """Companero con 'sticky actions': repite su accion anterior con prob p.

    El arnes no trae este wrapper (solo tiene random_action_prob), asi que lo
    simulamos aqui para que los escenarios 2 y 3 se parezcan a la evaluacion
    real en vez de a una aproximacion.
    """

    def __init__(self, base, p_sticky=0.0, p_random=0.0, seed=None):
        self.base = base
        self.p_sticky = float(p_sticky)
        self.p_random = float(p_random)
        self.rng = np.random.default_rng(seed)
        self.prev = None
        super().__init__()

    def set_mdp(self, mdp):
        self.base.set_mdp(mdp)
        super().set_mdp(mdp)

    @property
    def agent_index(self):
        return self.base.agent_index

    @agent_index.setter
    def agent_index(self, value):
        self.base.agent_index = value

    def reset(self):
        if hasattr(self, "base"):
            self.base.reset()
        self.prev = None

    def action(self, state):
        action, info = self.base.action(state)
        if self.prev is not None and self.rng.random() < self.p_sticky:
            action = self.prev
        elif self.rng.random() < self.p_random:
            action = Action.ALL_ACTIONS[int(self.rng.integers(0, len(Action.ALL_ACTIONS)))]
        self.prev = action
        return action, info


def play(layout_name, layout_file, partner, p_sticky, p_random, seed, swap, horizon):
    env_cfg = {
        "layout_name": layout_name,
        "layout_file": layout_file,
        "horizon": horizon,
        "old_dynamics": True,
    }
    obs_cfg = {"type": "featurized", "include_agent_index": True}

    env = build_env(env_cfg)
    obs_builder = ObservationBuilder(env, obs_cfg)

    random.seed(seed)
    np.random.seed(seed)

    student = build_policy(STUDENT, env, obs_builder, seed=seed)
    base_partner = build_builtin_agent(
        partner, env, {"ingredient": "onion", "avoid_teammate": True, "seed": seed}
    )
    if p_sticky or p_random:
        base_partner = StickyPartner(base_partner, p_sticky, p_random, seed=seed)
    mate = wrap_agent(
        base_partner,
        {"max_action_time_ms": 100, "invalid_action": "stay", "timeout_action": "stay"},
        seed=seed,
    )

    a0, a1 = (mate, student) if swap else (student, mate)
    pair = AgentPair(a0, a1)
    env.reset(regen_mdp=False)
    pair.reset()
    pair.set_mdp(env.mdp)

    student_idx = 1 if swap else 0
    timeouts = 0
    done = False
    info = {}
    while not done:
        joint = pair.joint_action(env.state)
        actions, infos = zip(*joint)
        mine = infos[student_idx] or {}
        if mine.get("timeout_action_replaced") or mine.get("invalid_action_replaced"):
            timeouts += 1
        _, _, done, info = env.step(actions, infos)

    stats = info["episode"]["ep_game_stats"]
    times = sorted(t for lst in stats["soup_delivery"] for t in lst)
    soups = len(times)
    reward = int(info["episode"]["ep_sparse_r"])

    if soups == 0:
        return 0, 0, reward, timeouts

    penalty = min(100 * timeouts, 5000)
    score = 10000 * soups + 10 * (horizon - times[-1]) + (horizon - times[0]) - penalty
    return max(score, 0), soups, reward, timeouts


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scenario", type=int, choices=sorted(SCENARIOS), default=None)
    parser.add_argument("--seeds", type=int, nargs="+", default=[67, 68, 69])
    parser.add_argument("--horizon", type=int, default=400)
    args = parser.parse_args()

    wanted = [args.scenario] if args.scenario else sorted(SCENARIOS)

    print(f"Agente: policies/template.py (StudentAgent) -- el mismo en todos los escenarios")
    print(f"Seeds: {args.seeds}   horizon: {args.horizon}   (ambos roles: agent_0 y agent_1)\n")
    print(f"{'Esc':>3} {'layout':24s} {'companero':18s} {'sopas':>6} {'peor':>5} {'score':>9} {'timeouts':>9}")
    print("-" * 82)

    for n in wanted:
        layout_name, layout_file, partner, p_sticky, p_random = SCENARIOS[n]
        label = layout_name or layout_file.split("/")[-1]
        mate_label = partner + (" +sticky" if p_sticky else "") + (" +rnd" if p_random else "")

        scores, soups, tos = [], [], 0
        for seed in args.seeds:
            for swap in (False, True):
                try:
                    sc, sp, _rew, to = play(
                        layout_name, layout_file, partner, p_sticky, p_random,
                        seed, swap, args.horizon,
                    )
                except FileNotFoundError:
                    print(f"{n:>3} {label:24s} FALTA EL LAYOUT: {layout_file}")
                    break
                scores.append(sc)
                soups.append(sp)
                tos += to
            else:
                continue
            break

        if not scores:
            continue

        print(
            f"{n:>3} {label:24s} {mate_label:18s} "
            f"{sum(soups)/len(soups):6.1f} {min(soups):5d} "
            f"{sum(scores)/len(scores):9.0f} {tos:9d}"
        )


if __name__ == "__main__":
    main()

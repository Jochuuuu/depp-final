"""Submission entry point for the Overcooked competition runner.

The runner expects a class called StudentAgent with:

    __init__(self, config: dict)
    reset(self)
    act(self, obs) -> int

Action convention:
    0 = north/up   1 = south/down   2 = east/right
    3 = west/left  4 = stay         5 = interact

SELF-CONTAINED ON PURPOSE: this file imports nothing from the rest of the
repo, so it can be dropped into any harness on its own. Its only dependencies
are numpy and overcooked_ai_py, both of which the runner already requires.

Rule-based, no training, no model weights, no data files.

The grading config -- not us -- decides which observation shape we get, so we
detect it at runtime and normalize both into one `WorldView`, then run a single
BFS planner over it. Same planning quality either way:

- observation.type == "state": {"state", "mdp", "agent_index"} -> the grid is
  handed to us directly.
- observation.type == "featurized": {"obs": ndarray(96,), "agent_index"} (or a
  bare ndarray) -> no grid is given, so we *rebuild* one incrementally. The
  vector carries our own absolute position (trailing 2 floats) and the 4
  immediate wall bits, so every step teaches us a bit of the occupancy map. It
  also carries (dx, dy) deltas to the nearest onion/tomato/dish/soup/serving/
  empty-counter and to the closest pots, and `own_pos + delta` is that
  feature's *absolute* coordinate -- which also marks it as non-walkable
  terrain. Accumulated over an episode this reconstructs enough of the layout
  to plan real paths instead of walking into counters.

Never raises: act() always returns a valid action index in [0, 5].
"""

from __future__ import annotations

from collections import Counter, deque
from typing import Any, NamedTuple

import numpy as np

from overcooked_ai_py.mdp.actions import Action, Direction


class Order(NamedTuple):
    """A recipe the layout will actually pay for."""

    ingredients: tuple  # sorted, e.g. ("onion", "tomato")
    time: float  # cook ticks

    @property
    def contents(self) -> Counter:
        return Counter(self.ingredients)


# Featurized observations carry no recipe information at all, so when a tomato
# dispenser exists we cannot know whether the layout wants pure-onion soups or
# mixed ones -- and getting it wrong means cooking a soup nobody ordered, which
# pays zero. Surveying the bundled layouts: every layout WITHOUT a tomato
# dispenser accepts 3-onion, while several layouts WITH one (counter_circuit,
# soup_coordination, tutorial_1, simple_tomato, you_shall_not_pass) reject it.
# So a tomato dispenser is our only evidence that mixed recipes are wanted, and
# we deliberately drop 3-onion from the guess in that case.
_GUESSED_ORDERS_WITH_TOMATO = [
    Order(("onion", "tomato"), 22),
    Order(("tomato", "tomato", "tomato"), 21),
    Order(("onion", "tomato", "tomato"), 29),
    Order(("onion", "onion", "tomato"), 37),
]
_GUESSED_ORDERS_ONION_ONLY = [Order(("onion", "onion", "onion"), 20)]

# Public action convention (src/constants.py): 0=N,1=S,2=E,3=W,4=stay,5=interact.
STAY = 4
INTERACT = 5

# Featurized own-feature-block layout, verified empirically against
# overcooked_ai_py 1.1.0's featurize_state (field order comes from dict
# insertion order in that function, not from its docstring's prose):
#   orientation(4) objs(4) onion(2) tomato(2) dish(2) soup(2) soup_n_onions(1)
#   soup_n_tomatoes(1) serving(2) empty_counter(2) [pot(10)]*num_pots wall(4)
# then, after both players' blocks: dist_to_other(2) own_abs_pos(2).
_FEAT_BASE_BEFORE_POTS = 22
_FEAT_POT_WIDTH = 10
_FEAT_WALLS_WIDTH = 4

# Held-object one-hot order (overcooked_mdp.IDX_TO_OBJ), not alphabetical.
_IDX_TO_OBJ = ["onion", "soup", "dish", "tomato"]

_INGREDIENTS = ("onion", "tomato")

# Bound for BFS over the featurized map, where tiles we have never observed are
# assumed walkable (optimistic) so we will actually go explore toward a target.
_BFS_MAX_VISITED = 4000


class WorldView:
    """What the planner needs, however the observation arrived.

    `walkable(pos)` is the only map primitive: for the state view it is exact;
    for the featurized view it is optimistic about never-observed tiles (we
    re-plan every step, so a wrong guess self-corrects as soon as we see it).
    """

    def __init__(
        self,
        own_pos,
        own_orientation,
        held,
        other_pos,
        walkable,
        pots,
        locs,
        orders,
    ):
        self.own_pos = own_pos
        self.own_orientation = own_orientation
        self.held = held
        self.other_pos = other_pos
        self.walkable = walkable
        self.pots = pots  # dicts: pos/contents/is_full/is_cooking/is_ready
        self.locs = locs  # name -> list of absolute positions
        self.orders = orders  # list of Order the layout pays for

    def loc(self, name) -> list:
        return self.locs.get(name) or []

    def pots_where(self, **flags) -> list:
        out = []
        for pot in self.pots:
            if all(bool(pot.get(k)) == v for k, v in flags.items()):
                out.append(pot["pos"])
        return out


class StudentAgentCore:
    WAIT_LIMIT = 3  # steps to stand aside for the teammate before forcing past
    BLOCKED_LIMIT = 3  # failed move attempts in a row before breaking out

    def __init__(self, config: dict | None = None):
        self.config = config or {}
        self._offset_cache: dict[int, dict[str, Any]] = {}
        self._reset_episode_state()

    def reset(self):
        self._reset_episode_state()

    def _reset_episode_state(self):
        self._rng = np.random.default_rng(self.config.get("seed"))

        # Deadlock tracking. `_blocked` counts how many times in a row we tried
        # to move and did not actually move (the engine cancels a step into an
        # occupied tile), which is what a standoff with the teammate looks like.
        # `_waited` counts how long we have been deliberately standing still to
        # let them pass.
        self._blocked = 0
        self._waited = 0
        self._prev_pos = None
        self._prev_action = None

        # Incrementally rebuilt map, featurized mode only.
        self._known_wall: set = set()
        self._known_free: set = set()
        self._seen_ingredient: set = set()

    # ------------------------------------------------------------------
    # Entry point
    # ------------------------------------------------------------------

    def act(self, obs) -> int:
        try:
            view = self._build_view(obs)
            if view is None:
                return STAY
            return int(self._decide(view))
        except Exception:
            return STAY

    def _build_view(self, obs):
        if isinstance(obs, dict):
            if "state" in obs and "mdp" in obs:
                return self._view_from_state(obs["state"], obs["mdp"], obs.get("agent_index", 0))
            if "obs" in obs:
                return self._view_from_featurized(np.asarray(obs["obs"], dtype=np.float32).reshape(-1))
        if isinstance(obs, np.ndarray):
            return self._view_from_featurized(np.asarray(obs, dtype=np.float32).reshape(-1))
        return None

    # ------------------------------------------------------------------
    # View construction: full state
    # ------------------------------------------------------------------

    def _view_from_state(self, state, mdp, agent_index: int):
        if agent_index is None:
            agent_index = 0
        if agent_index >= len(state.players):
            return None

        player = state.players[agent_index]
        other = next((p for i, p in enumerate(state.players) if i != agent_index), None)

        pot_states = mdp.get_pot_states(state)
        ready = set(mdp.get_ready_pots(pot_states))
        cooking = set(mdp.get_cooking_pots(pot_states))
        full_idle = set(mdp.get_full_but_not_cooking_pots(pot_states))
        empty = set(mdp.get_empty_pots(pot_states))

        pots = []
        for pos in mdp.get_pot_locations():
            contents = Counter()
            if state.has_object(pos):
                contents = Counter(state.get_object(pos).ingredients)
            pots.append(
                {
                    "pos": pos,
                    "contents": contents,
                    "is_full": pos in full_idle or pos in cooking or pos in ready,
                    "is_cooking": pos in cooking,
                    "is_ready": pos in ready,
                }
            )

        counters = mdp.get_counter_objects_dict(state)
        orders = self._orders_from_state(state, mdp)

        locs = {
            "onion": list(mdp.get_onion_dispenser_locations()) + list(counters.get("onion", [])),
            "tomato": list(mdp.get_tomato_dispenser_locations()) + list(counters.get("tomato", [])),
            "dish": list(mdp.get_dish_dispenser_locations()) + list(counters.get("dish", [])),
            "counter_soup": list(counters.get("soup", [])),
            "serving": list(mdp.get_serving_locations()),
            "empty_counter": list(mdp.get_empty_counter_locations(state)),
        }

        valid = set(mdp.get_valid_player_positions())
        return WorldView(
            own_pos=player.position,
            own_orientation=player.orientation,
            held=None if player.held_object is None else player.held_object.name,
            other_pos=None if other is None else other.position,
            walkable=lambda pos: pos in valid,
            pots=pots,
            locs=locs,
            orders=orders,
        )

    @staticmethod
    def _orders_from_state(state, mdp) -> list:
        """The layout's real orders, keeping only ones we can actually source.

        Cooking anything not on this list delivers a soup worth zero, so this
        is never assumed to be 3-onion -- the unseen competition layouts may
        want tomato or mixed recipes (counter_circuit, for one, pays nothing
        for a pure onion soup).
        """
        available = set()
        if mdp.get_onion_dispenser_locations():
            available.add("onion")
        if mdp.get_tomato_dispenser_locations():
            available.add("tomato")

        orders = []
        for recipe in getattr(state, "all_orders", None) or []:
            ingredients = tuple(recipe.ingredients)
            if not ingredients or not set(ingredients) <= available:
                continue
            orders.append(Order(ingredients, getattr(recipe, "time", 20) or 20))
        return orders

    # ------------------------------------------------------------------
    # View construction: featurized vector (rebuild the map as we go)
    # ------------------------------------------------------------------

    def _view_from_featurized(self, vec: np.ndarray):
        num_pots = self._infer_num_pots(vec.shape[0])
        if num_pots is None or num_pots < 1:
            return None
        idx = self._featurized_offsets(num_pots)
        own = vec[: idx["own_len"]]

        own_pos = (int(round(float(vec[-2]))), int(round(float(vec[-1]))))
        rel_other = (int(round(float(vec[-4]))), int(round(float(vec[-3]))))
        other_pos = (own_pos[0] + rel_other[0], own_pos[1] + rel_other[1])
        if other_pos == own_pos:
            other_pos = None

        orientation_idx = int(np.argmax(own[idx["orientation"]]))
        orientation = Direction.INDEX_TO_DIRECTION[orientation_idx]

        held_block = own[idx["held"]]
        held = _IDX_TO_OBJ[int(np.argmax(held_block))] if float(held_block.sum()) > 0.5 else None

        # --- learn the map from this observation ---
        self._known_free.add(own_pos)
        self._known_free.discard(None)
        if other_pos is not None:
            self._known_free.add(other_pos)

        walls = own[idx["walls"]]
        for action_idx in range(4):
            neighbor = Action.move_in_direction(own_pos, Direction.INDEX_TO_DIRECTION[action_idx])
            if walls[action_idx] > 0.5:
                self._known_wall.add(neighbor)
            else:
                self._known_free.add(neighbor)

        locs: dict[str, list] = {}
        for name, key in (
            ("onion", "onion"),
            ("tomato", "tomato"),
            ("dish", "dish"),
            ("counter_soup", "soup"),
            ("serving", "serving"),
            ("empty_counter", "empty_counter"),
        ):
            abs_pos = self._abs_from_delta(own, idx, key, own_pos, held, name)
            locs[name] = [abs_pos] if abs_pos is not None else []
            if abs_pos is not None:
                # Every feature sits on non-walkable terrain (dispenser,
                # counter, serving hatch), so this also teaches us the map.
                self._known_wall.add(abs_pos)
                self._known_free.discard(abs_pos)

        pots = []
        for j in range(num_pots):
            pot = self._read_pot(own, idx, j, own_pos)
            if pot is None:
                continue
            pots.append(pot)
            self._known_wall.add(pot["pos"])
            self._known_free.discard(pot["pos"])

        for ingredient in _INGREDIENTS:
            if locs.get(ingredient):
                self._seen_ingredient.add(ingredient)
        if held in _INGREDIENTS:
            self._seen_ingredient.add(held)
        for pot in pots:
            self._seen_ingredient.update(pot["contents"])

        # A featurized observation never tells us the layout's orders, so this
        # is a guess (see _GUESSED_ORDERS_*). A tomato dispenser is the only
        # signal that mixed recipes are wanted.
        if "tomato" in self._seen_ingredient:
            orders = _GUESSED_ORDERS_WITH_TOMATO
        else:
            orders = _GUESSED_ORDERS_ONION_ONLY

        known = self._known_free | self._known_wall
        xs = [p[0] for p in known]
        ys = [p[1] for p in known]
        bounds = (min(xs) - 1, max(xs) + 1, min(ys) - 1, max(ys) + 1)

        def walkable(pos, _wall=self._known_wall, _b=bounds):
            if pos in _wall:
                return False
            # Optimistic about never-observed tiles inside the known extent:
            # we must be willing to walk toward a target we have not mapped
            # yet. Wrong guesses self-correct the moment we stand next to
            # them, since the map and the plan are rebuilt every step.
            return _b[0] <= pos[0] <= _b[1] and _b[2] <= pos[1] <= _b[3]

        return WorldView(
            own_pos=own_pos,
            own_orientation=orientation,
            held=held,
            other_pos=other_pos,
            walkable=walkable,
            pots=pots,
            locs=locs,
            orders=orders,
        )

    @staticmethod
    def _abs_from_delta(own, idx, key, own_pos, held, name):
        """Absolute coord of a nearest-feature delta, or None.

        A (0, 0) delta is ambiguous in featurize_state: it means either "I am
        holding this" or "this feature does not exist on the layout". Both
        cases mean there is no position to walk to, so both map to None.
        """
        dx, dy = own[idx[key]]
        dx, dy = int(round(float(dx))), int(round(float(dy)))
        if dx == 0 and dy == 0:
            return None
        return (own_pos[0] + dx, own_pos[1] + dy)

    @staticmethod
    def _read_pot(own, idx, j: int, own_pos):
        start = idx["pot_starts"][j]
        block = own[start : start + _FEAT_POT_WIDTH]
        if block[0] <= 0.5:  # pot_exists == 0 -> this slot encodes no pot
            return None
        dx, dy = int(round(float(block[8]))), int(round(float(block[9])))
        contents = Counter()
        num_onions = int(round(float(block[5])))
        num_tomatoes = int(round(float(block[6])))
        if num_onions:
            contents["onion"] = num_onions
        if num_tomatoes:
            contents["tomato"] = num_tomatoes
        return {
            "pos": (own_pos[0] + dx, own_pos[1] + dy),
            "contents": contents,
            "is_full": bool(block[2] > 0.5),
            "is_cooking": bool(block[3] > 0.5),
            "is_ready": bool(block[4] > 0.5),
        }

    @staticmethod
    def _infer_num_pots(vec_len: int):
        # vec_len = 2*own_len + 4, own_len = 22 + 10*num_pots + 4.
        remainder = vec_len - 4
        if remainder <= 0 or remainder % 2 != 0:
            return None
        own_len = remainder // 2
        pots_len = own_len - _FEAT_BASE_BEFORE_POTS - _FEAT_WALLS_WIDTH
        if pots_len < 0 or pots_len % _FEAT_POT_WIDTH != 0:
            return None
        return pots_len // _FEAT_POT_WIDTH

    def _featurized_offsets(self, num_pots: int) -> dict:
        cached = self._offset_cache.get(num_pots)
        if cached is not None:
            return cached
        pots_end = _FEAT_BASE_BEFORE_POTS + _FEAT_POT_WIDTH * num_pots
        offsets = {
            "orientation": slice(0, 4),
            "held": slice(4, 8),
            "onion": slice(8, 10),
            "tomato": slice(10, 12),
            "dish": slice(12, 14),
            "soup": slice(14, 16),
            "serving": slice(18, 20),
            "empty_counter": slice(20, 22),
            "pot_starts": [_FEAT_BASE_BEFORE_POTS + _FEAT_POT_WIDTH * j for j in range(num_pots)],
            "walls": slice(pots_end, pots_end + _FEAT_WALLS_WIDTH),
            "own_len": pots_end + _FEAT_WALLS_WIDTH,
        }
        self._offset_cache[num_pots] = offsets
        return offsets

    # ------------------------------------------------------------------
    # Planner (shared by both views)
    # ------------------------------------------------------------------

    def _decide(self, view: WorldView) -> int:
        # Did our last movement attempt actually move us?
        if self._prev_action in (0, 1, 2, 3) and self._prev_pos == view.own_pos:
            self._blocked += 1
        else:
            self._blocked = 0

        return self._record(view, self._plan_action(view))

    def _record(self, view: WorldView, action: int) -> int:
        self._prev_pos = view.own_pos
        self._prev_action = action
        return action

    def _plan_action(self, view: WorldView) -> int:
        targets = self._choose_targets(view)
        if not targets:
            self._waited = 0
            return STAY

        # Bounced off the same obstacle several times in a row: whatever we
        # re-plan will be the same doomed move. Break out randomly.
        if self._blocked >= self.BLOCKED_LIMIT:
            self._waited = 0
            return self._random_legal_sidestep(view)

        plan = self._plan_towards(view, targets)

        if plan is None:
            # Unreachable even on an empty map -- split layouts put the
            # dispensers and the pots on opposite sides of a wall. If we are
            # carrying something useful, relay it onto a counter for the
            # teammate instead of stalling out the rest of the episode.
            if view.held is not None:
                counters = view.loc("empty_counter")
                if counters:
                    relay = self._plan_towards(view, counters)
                    if relay is not None:
                        return relay[0]
            return self._random_legal_sidestep(view)

        action, next_pos = plan

        if next_pos is not None and next_pos == view.other_pos:
            # The teammate is standing on the tile we want. Crucially we do
            # NOT re-route around them: re-planning around a *moving* obstacle
            # every tick makes the shortest route flip back and forth, and the
            # agent spends the episode undoing its own moves. Waiting a beat is
            # both stabler and usually right, since they are about to move on.
            if self._waited < self.WAIT_LIMIT:
                self._waited += 1
                return STAY
            self._waited = 0
            return self._random_legal_sidestep(view)

        self._waited = 0
        return action

    def _pot_goal(self, view: WorldView, pot: dict):
        """What this pot needs next: ("cook", None) or ("add", ingredient).

        The score is 10000 * soup_count, so the recipe's cash value is
        irrelevant -- what matters is finishing soups *often*. We therefore aim
        for the cheapest order that the pot's current contents can still reach
        (fewest ingredients, then shortest cook time), not the most valuable.
        """
        if pot["is_cooking"] or pot["is_ready"]:
            return None

        contents = pot["contents"]
        reachable = [o for o in view.orders if not (contents - o.contents)]

        if not reachable:
            # The pot can no longer become any order the layout pays for --
            # usually a partner dumped a third onion into what had to be a
            # mixed soup. It cannot be emptied except by cooking it, so cook
            # and clear it rather than leaving the pot dead all episode.
            return ("cook", None) if sum(contents.values()) else None

        best = min(reachable, key=lambda o: (len(o.ingredients), o.time))
        missing = best.contents - contents
        if not missing:
            return ("cook", None)

        # Prefer supplying the ingredient our partner probably will not: the
        # provided greedy baseline (and most simple agents) only ever carry
        # onions, so tomatoes are the ones that go missing.
        if "tomato" in missing:
            return ("add", "tomato")
        return ("add", next(iter(missing)))

    def _pots_wanting(self, view: WorldView, ingredient: str) -> list:
        return [
            p["pos"]
            for p in view.pots
            if self._pot_goal(view, p) == ("add", ingredient)
        ]

    def _pots_to_cook(self, view: WorldView) -> list:
        return [
            p["pos"]
            for p in view.pots
            if self._pot_goal(view, p) == ("cook", None)
        ]

    def _next_ingredient_needed(self, view: WorldView):
        """Which ingredient to go fetch, for whichever pot is closest to done."""
        best = None
        for pot in view.pots:
            goal = self._pot_goal(view, pot)
            if goal is None or goal[0] != "add":
                continue
            filled = sum(pot["contents"].values())
            if best is None or filled > best[0]:
                best = (filled, goal[1])
        return None if best is None else best[1]

    def _choose_targets(self, view: WorldView) -> list:
        held = view.held

        if held == "soup":
            return view.loc("serving")

        if held == "dish":
            ready = view.pots_where(is_ready=True)
            if ready:
                return ready
            # Nothing ready yet: wait next to a pot that soon will be.
            waiting = view.pots_where(is_cooking=True) or view.pots_where(is_full=True)
            if waiting:
                return waiting
            # No soup is coming at all -- typically the teammate served the one
            # we fetched this dish for. Holding a dish blocks us from carrying
            # ingredients, so we would otherwise stand still for the rest of
            # the episode. Put it down and get back to filling pots.
            if self._next_ingredient_needed(view) is not None:
                return view.loc("empty_counter")
            return []

        if held in _INGREDIENTS:
            wanting = self._pots_wanting(view, held)
            if wanting:
                return wanting
            # Nothing wants this ingredient -- adding it would ruin a recipe.
            # Park it on a counter instead.
            return view.loc("empty_counter")

        # --- empty-handed ---

        # A soup someone left on a counter is free score: grab and deliver it.
        counter_soup = view.loc("counter_soup")
        if counter_soup:
            return counter_soup

        if view.pots_where(is_ready=True):
            return view.loc("dish")

        # A pot never starts cooking by itself in this Overcooked-AI build
        # (verified: an empty-handed interact is required, regardless of
        # old_dynamics). Start it before fetching anything else, so it is not
        # sitting idle while we walk.
        to_cook = self._pots_to_cook(view)
        if to_cook:
            return to_cook

        needed = self._next_ingredient_needed(view)
        if needed is not None:
            source = view.loc(needed)
            if source:
                return source

        if view.pots_where(is_cooking=True):
            # Pre-position at the dish source so we can serve the instant the
            # soup is done -- this is what the score's timing terms reward.
            return view.loc("dish")

        return []

    # ------------------------------------------------------------------
    # Navigation
    # ------------------------------------------------------------------

    def _plan_towards(self, view: WorldView, targets: list):
        """-> (action, next_pos), where next_pos is None for turn/interact."""
        pos = view.own_pos

        adjacent = next((t for t in targets if self._is_adjacent(pos, t)), None)
        if adjacent is not None:
            desired = (adjacent[0] - pos[0], adjacent[1] - pos[1])
            if view.own_orientation == desired:
                return INTERACT, None
            return Direction.DIRECTION_TO_INDEX[desired], None  # turn to face it

        next_pos = self._bfs_next_step(view, targets)
        if next_pos is None or next_pos == pos:
            return None
        return Direction.DIRECTION_TO_INDEX[(next_pos[0] - pos[0], next_pos[1] - pos[1])], next_pos

    def _bfs_next_step(self, view: WorldView, targets: list):
        """Shortest step toward any target, over the *static* map only.

        The teammate is deliberately not an obstacle here (see _plan_action).
        """
        start = view.own_pos

        goals = set()
        for target in targets:
            for adj in self._adjacent_positions(target):
                if view.walkable(adj):
                    goals.add(adj)
        if not goals:
            return None
        if start in goals:
            return start

        # Route through confirmed-free tiles when that is possible. Planning
        # over the optimistic map (unknown tiles assumed walkable) makes the
        # agent commit to a shortcut, discover the wall, and turn back --
        # thrashing until the layout is mapped. Only fall back to optimism
        # when the known map genuinely cannot reach the goal, which is what
        # drives exploration in the first place.
        if self._known_free:
            confirmed = self._search(start, goals, lambda p: p in self._known_free)
            if confirmed is not None:
                return confirmed

        return self._search(start, goals, view.walkable)

    @staticmethod
    def _search(start, goals: set, walkable):
        queue = deque([start])
        came_from = {start: None}
        visited = 0
        while queue and visited < _BFS_MAX_VISITED:
            pos = queue.popleft()
            visited += 1
            if pos in goals:
                # Walk the chain back to the first step out of `start`.
                step = pos
                while came_from[step] is not None and came_from[step] != start:
                    step = came_from[step]
                return step
            for direction in Direction.ALL_DIRECTIONS:
                nxt = Action.move_in_direction(pos, direction)
                if nxt in came_from or not walkable(nxt):
                    continue
                came_from[nxt] = pos
                queue.append(nxt)
        return None

    def _random_legal_sidestep(self, view: WorldView) -> int:
        options = []
        for direction in Direction.ALL_DIRECTIONS:
            candidate = Action.move_in_direction(view.own_pos, direction)
            if view.walkable(candidate) and candidate != view.other_pos:
                options.append(Direction.DIRECTION_TO_INDEX[direction])
        if not options:
            return STAY
        return options[int(self._rng.integers(0, len(options)))]

    @staticmethod
    def _is_adjacent(a, b) -> bool:
        return abs(a[0] - b[0]) + abs(a[1] - b[1]) == 1

    @staticmethod
    def _adjacent_positions(pos) -> list:
        return [Action.move_in_direction(pos, d) for d in Direction.ALL_DIRECTIONS]


class StudentAgent(StudentAgentCore):
    """Public class name the runner loads (policy_loader.build_policy)."""

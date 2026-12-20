import time
import numpy as np
from env import TreasureHunt


class Agent:

    def __init__(self, layout_file, prob_file):
        
        env = TreasureHunt(layout_file, prob_file)

        self.N = env.N
        self.action_delta = env._action_delta
        self.num_actions = env.num_actions

        self.land = set(env.locations['land'])
        self.fort = env.locations['fort'][0]
        self.pirate_areas = env.pirate_areas
        self.pirate_prob = env.pirate_prob
        self.ship_prob = env.ship_prob[0]
        self.rewards = env.rewards
        self.df = env.df

        self.treasures = list(env.original_locations['treasure'])
        self.treasure_bit = {loc: b for b, loc in enumerate(self.treasures)}
        self.num_masks = 1 << len(self.treasures)

        # All non-land cells are valid ship positions.
        self.ship_cells = [(i, j) for i in range(self.N) for j in range(self.N)
                            if (i, j) not in self.land]
        self.ship_index = {c: k for k, c in enumerate(self.ship_cells)}

        self.p1_cells = self.pirate_areas[0]
        self.p1_index = {c: k for k, c in enumerate(self.p1_cells)}
        self.p2_cells = self.pirate_areas[1]
        self.p2_index = {c: k for k, c in enumerate(self.p2_cells)}

        n_ship, n_p1, n_p2 = len(self.ship_cells), len(self.p1_cells), len(self.p2_cells)
        self.num_states = n_ship * n_p1 * n_p2 * self.num_masks

        # ---- Value function / policy, indexed as [ship, p1, p2, mask] ----
        self.V = np.zeros((n_ship, n_p1, n_p2, self.num_masks))
        self.policy = np.zeros((n_ship, n_p1, n_p2, self.num_masks), dtype=int)

        # ---- Precomputed structures used every sweep of value iteration ----

        # Pirate transition kernels: T[i, j] = P(moves from cell i to cell j).
        self.T1 = self._build_pirate_kernel(self.p1_cells, self.p1_index, self.pirate_prob[0])
        self.T2 = self._build_pirate_kernel(self.p2_cells, self.p2_index, self.pirate_prob[1])

        # Ship transition branches: for each action and ship cell, the list of
        # (next_ship_idx, probability) outcomes induced by the wind.
        # ship_branches[a][s] -> list[(next_idx, prob)]
        self.ship_branches = [[self._ship_branch(s, a) for s in range(n_ship)]
                               for a in range(self.num_actions)]

        # Which ship cells are the fort / a (currently uncollected) treasure.
        self.is_fort = np.array([c == self.fort for c in self.ship_cells])
        self.treasure_bit_of_idx = [self.treasure_bit.get(c, None) for c in self.ship_cells]

        # terminal[s, i, j] = True if the ship at cell s is co-located with
        # either pirate (at p1_cells[i] / p2_cells[j]) or with the fort.
        match_p1 = np.zeros((n_ship, n_p1), dtype=bool)
        match_p2 = np.zeros((n_ship, n_p2), dtype=bool)
        for s, c in enumerate(self.ship_cells):
            if c in self.p1_index:
                match_p1[s, self.p1_index[c]] = True
            if c in self.p2_index:
                match_p2[s, self.p2_index[c]] = True
        self.match_p1 = match_p1
        self.match_p2 = match_p2
        self.terminal_sp = (match_p1[:, :, None] | match_p2[:, None, :]
                             | self.is_fort[:, None, None])

    def _build_pirate_kernel(self, cells, index, probs):
        """Build an (n x n) transition matrix for one pirate's own region."""
        n = len(cells)
        T = np.zeros((n, n))
        for i, cell in enumerate(cells):
            for a in range(4):
                p = probs[a]
                if p == 0:
                    continue
                di, dj = self.action_delta[a]
                nxt = (cell[0] + di, cell[1] + dj)
                if nxt not in index:
                    nxt = cell 
                T[i, index[nxt]] += p
        return T

    def _ship_branch(self, s, a):
        """List of (next_ship_idx, prob) outcomes when taking action a from
        ship cell index s, accounting for the wind and grid/land bounds."""
        cell = self.ship_cells[s]
        outcomes = {}
        ps = self.ship_prob
        for a_eff in range(4):
            prob = ps if a_eff == a else (1 - ps) / 3
            if prob == 0:
                continue
            di, dj = self.action_delta[a_eff]
            nxt = (cell[0] + di, cell[1] + dj)
            if not (0 <= nxt[0] < self.N and 0 <= nxt[1] < self.N) or nxt in self.land:
                nxt = cell
            nxt_idx = self.ship_index[nxt]
            outcomes[nxt_idx] = outcomes.get(nxt_idx, 0.0) + prob
        return list(outcomes.items())

    def _encode_state(self, ship_cell, p1_cell, p2_cell, mask):
        return (self.ship_index[ship_cell], self.p1_index[p1_cell],
                self.p2_index[p2_cell], mask)

    def _mask_of(self, treasure_locations):
        mask = 0
        for loc in treasure_locations:
            mask |= (1 << self.treasure_bit[loc])
        return mask

    def get_action(self, ship_location, pirate_locations, treasure_locations) -> int:
        m = self._mask_of(treasure_locations)
        s, i, j, m = self._encode_state(ship_location, pirate_locations[0],
                                         pirate_locations[1], m)
        return int(self.policy[s, i, j, m])

    def learn_policy(self, T):
        """Value iteration under a wall-clock time budget of T seconds."""
        Rs = self.rewards['step']
        Rt = self.rewards['treasure']
        Rf = self.rewards['fort']
        Rp = self.rewards['pirate']
        gamma = self.df

        n_ship = len(self.ship_cells)
        n_p1 = len(self.p1_cells)
        n_p2 = len(self.p2_cells)
        num_masks = self.num_masks

        start = time.time()
        buffer = max(2.0, 0.05 * T)
        deadline = start + T - buffer
        last_duration = 0.0
        theta = 1e-4

        while True:
            now = time.time()
            if now + last_duration * 1.2 >= deadline:
                break
            iter_start = now

            C = np.empty((n_ship, num_masks, n_p1, n_p2))
            for cell_idx in range(n_ship):
                for m in range(num_masks):
                    C[cell_idx, m] = self.T1 @ self.V[cell_idx, :, :, m] @ self.T2.T

            V_new = np.empty_like(self.V)
            policy_new = np.empty_like(self.policy)

            for s in range(n_ship):
                for m in range(num_masks):
                    best_val = None
                    best_act = None
                    for a in range(self.num_actions):
                        Q = np.zeros((n_p1, n_p2))
                        for s_next, p_ship in self.ship_branches[a][s]:
                            next_cell = self.ship_cells[s_next]
                            col1 = self.T1[:, self.p1_index[next_cell]] \
                                if next_cell in self.p1_index \
                                else np.zeros(n_p1)
                            col2 = self.T2[:, self.p2_index[next_cell]] \
                                if next_cell in self.p2_index \
                                else np.zeros(n_p2)
                            pcoll = col1[:, None] + col2[None, :]

                            if self.is_fort[s_next]:
                                reward_mat = Rs + pcoll * Rp + (1 - pcoll) * Rf
                                contribution = reward_mat
                            else:
                                bit = self.treasure_bit_of_idx[s_next]
                                if bit is not None and (m >> bit) & 1:
                                    bonus = Rt
                                    m_next = m & ~(1 << bit)
                                else:
                                    bonus = 0.0
                                    m_next = m
                                reward_mat = Rs + pcoll * Rp + (1 - pcoll) * bonus
                                contribution = reward_mat + gamma * C[s_next, m_next]

                            Q += p_ship * contribution

                        if best_val is None:
                            best_val = Q
                            best_act = np.zeros((n_p1, n_p2), dtype=int)
                        else:
                            take = Q > best_val
                            best_val = np.where(take, Q, best_val)
                            best_act = np.where(take, a, best_act)

                    V_new[s, :, :, m] = best_val
                    policy_new[s, :, :, m] = best_act

            for m in range(num_masks):
                V_new[:, :, :, m][self.terminal_sp] = 0.0

            diff = np.max(np.abs(V_new - self.V))
            self.V = V_new
            self.policy = policy_new
            last_duration = time.time() - iter_start

            if diff < theta:
                break
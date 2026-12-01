import numpy as np
from collections import defaultdict


class RLThresholdPolicy:
    """Learnable dispatch threshold tuned via tabular Q-learning."""

    def __init__(self, tau_choices=None, penalty=500.0,
                 lr=0.1, gamma=0.9, epsilon=0.1, seed=42):
        self.tau_choices = tau_choices or [0.05, 0.10, 0.15, 0.20,
                                           0.30, 0.40, 0.50]
        self.penalty = penalty
        self.lr = lr
        self.gamma = gamma
        self.epsilon = epsilon
        self.rng = np.random.default_rng(seed)
        self.Q = defaultdict(lambda: np.zeros(len(self.tau_choices)))
        self.n_actions = len(self.tau_choices)

    def _discretize(self, soh, cycle, recent_failures):
        soh_bin = max(0, min(int(soh * 10), 9))
        cycle_bin = max(0, min(int(cycle) // 50, 7))
        fail_bin = max(0, min(int(recent_failures), 3))
        return (soh_bin, cycle_bin, fail_bin)

    def choose_action(self, soh, cycle, recent_failures, eval_mode=False):
        state = self._discretize(soh, cycle, recent_failures)
        if not eval_mode and self.rng.random() < self.epsilon:
            return int(self.rng.integers(0, self.n_actions))
        return int(np.argmax(self.Q[state]))

    def update(self, soh, cycle, recent_failures, action,
               reward, next_soh, next_cycle, next_failures,
               done=False):
        state = self._discretize(soh, cycle, recent_failures)
        next_state = self._discretize(next_soh, next_cycle, next_failures)
        best_next = np.max(self.Q[next_state])
        td_target = reward + self.gamma * best_next * (1 - int(done))
        td_error = td_target - self.Q[state][action]
        self.Q[state][action] += self.lr * td_error

    def get_tau(self, soh, cycle, recent_failures):
        action = self.choose_action(soh, cycle, recent_failures, eval_mode=True)
        return self.tau_choices[action]

    def train(self, trajectories, n_episodes=100):
        """Train on pre-collected trajectories.

        Accepts either 5-tuples ((soh, cycle, failures), action, reward,
        (next_soh, next_cycle, next_failures), done) or flat 9-tuples
        (soh, cycle, failures, action, reward, next_soh, next_cycle,
        next_failures, done).
        """
        for _ in range(n_episodes):
            for traj in trajectories:
                if len(traj) == 5:
                    state, action, reward, next_state, done = traj
                    self.update(*state, action, reward, *next_state, done)
                else:
                    self.update(*traj)

    @property
    def name(self):
        return "RL-AdaptiveThreshold"

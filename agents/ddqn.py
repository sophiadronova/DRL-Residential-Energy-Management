import torch

from .dqn import DQNAgent


class DDQNAgent(DQNAgent):
    """Double Deep Q-Network agent."""

    def compute_td_targets(self, next_states, rewards, done):
        with torch.no_grad():
            # online network selects the next action.
            next_actions = self.q_network(next_states).argmax(dim=1, keepdim=True)

            # target network evaluates the selected action.
            next_q = self.target_network(next_states).gather(1, next_actions).squeeze(1)

            targets = (rewards + self.gamma * (1 - done.float()) * next_q)

        return targets
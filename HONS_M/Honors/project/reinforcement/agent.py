"""
Deep Q-Network (DQN) Agent for adaptive privacy control.
"""

import logging
import os
from collections import deque
from typing import Any, Dict, Optional, Tuple

import numpy as np

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    import torch.optim as optim
    PYTORCH_AVAILABLE = True
except ImportError:
    PYTORCH_AVAILABLE = False


logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


if PYTORCH_AVAILABLE:
    class QNetwork(nn.Module):
        def __init__(self, state_size: int = 5, action_size: int = 5):
            super().__init__()
            self.fc1 = nn.Linear(state_size, 64)
            self.fc2 = nn.Linear(64, 64)
            self.fc3 = nn.Linear(64, action_size)
            self._initialize_weights()

        def _initialize_weights(self) -> None:
            for layer in [self.fc1, self.fc2, self.fc3]:
                nn.init.xavier_uniform_(layer.weight)
                nn.init.constant_(layer.bias, 0.0)

        def forward(self, state: torch.Tensor) -> torch.Tensor:
            x = F.relu(self.fc1(state))
            x = F.relu(self.fc2(x))
            return self.fc3(x)


class DQNAgent:
    def __init__(
        self,
        state_size: int = 5,
        action_size: int = 5,
        learning_rate: float = 0.001,
        gamma: float = 0.95,
        epsilon_start: float = 1.0,
        epsilon_end: float = 0.05,
        epsilon_decay: float = 0.9995,
        buffer_size: int = 10000,
        batch_size: int = 64,
        use_pytorch: bool = True
    ):
        self.state_size = state_size
        self.action_size = action_size
        self.learning_rate = learning_rate
        self.gamma = gamma

        self.epsilon_start = float(epsilon_start)
        self.epsilon = float(epsilon_start)
        self.epsilon_end = min(max(float(epsilon_end), 0.01), 0.5)
        self.epsilon_decay = min(max(float(epsilon_decay), 0.90), 0.9999)

        self.batch_size = batch_size
        self.use_pytorch = use_pytorch and PYTORCH_AVAILABLE

        if self.use_pytorch:
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
            self.q_network = QNetwork(state_size, action_size).to(self.device)
            self.target_network = QNetwork(state_size, action_size).to(self.device)
            self.target_network.load_state_dict(self.q_network.state_dict())
            self.target_network.eval()

            self.optimizer = optim.Adam(self.q_network.parameters(), lr=self.learning_rate)
            self.loss_fn = nn.MSELoss()
            self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
                self.optimizer,
                mode='min',
                factor=0.8,
                patience=15,
                min_lr=1e-5
            )
        else:
            self.q_table = np.zeros((10, 10, 10, 10, 10, action_size), dtype=np.float32)

        self.replay_buffer = deque(maxlen=buffer_size)
        self.training_losses = []
        self.training_steps = 0

        logger.info(
            f"DQNAgent init | backend={'pytorch' if self.use_pytorch else 'numpy'} | "
            f"epsilon={self.epsilon_start}->{self.epsilon_end} decay={self.epsilon_decay}"
        )

    def _discretize_state(self, state: np.ndarray) -> Tuple[int, ...]:
        return tuple(int(min(9, max(0, s * 10))) for s in state)

    def select_action(self, state: np.ndarray, explore: bool = True) -> int:
        if explore and np.random.random() < self.epsilon:
            return int(np.random.randint(0, self.action_size))

        if self.use_pytorch:
            with torch.no_grad():
                state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
                q_values = self.q_network(state_tensor)
                return int(q_values.argmax().item())

        state_idx = self._discretize_state(state)
        return int(np.argmax(self.q_table[state_idx]))

    def store_transition(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        next_state: np.ndarray,
        done: bool
    ) -> None:
        self.replay_buffer.append((state, action, reward, next_state, done))

    def train(self) -> Optional[float]:
        if len(self.replay_buffer) < self.batch_size:
            return None

        indices = np.random.choice(len(self.replay_buffer), self.batch_size, replace=False)
        batch = [self.replay_buffer[idx] for idx in indices]

        states = np.array([item[0] for item in batch])
        actions = np.array([item[1] for item in batch])
        rewards = np.array([item[2] for item in batch], dtype=np.float32)
        next_states = np.array([item[3] for item in batch])
        dones = np.array([item[4] for item in batch], dtype=np.float32)

        if self.use_pytorch:
            states_tensor = torch.FloatTensor(states).to(self.device)
            actions_tensor = torch.LongTensor(actions).to(self.device)
            rewards_tensor = torch.FloatTensor(rewards).to(self.device)
            next_states_tensor = torch.FloatTensor(next_states).to(self.device)
            dones_tensor = torch.FloatTensor(dones).to(self.device)

            current_q_values = self.q_network(states_tensor).gather(1, actions_tensor.unsqueeze(1)).squeeze()
            with torch.no_grad():
                next_q_values = self.target_network(next_states_tensor).max(1)[0]
                target_q_values = rewards_tensor + (1 - dones_tensor) * self.gamma * next_q_values

            loss = self.loss_fn(current_q_values, target_q_values)
            self.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.q_network.parameters(), max_norm=1.0)
            self.optimizer.step()

            loss_value = float(loss.item())
        else:
            loss_accumulator = 0.0
            for state, action, reward, next_state, done in batch:
                state_idx = self._discretize_state(state)
                next_state_idx = self._discretize_state(next_state)
                target = reward if done else reward + self.gamma * np.max(self.q_table[next_state_idx])
                current_q = self.q_table[state_idx][action]
                self.q_table[state_idx][action] += self.learning_rate * (target - current_q)
                loss_accumulator += abs(target - current_q)

            loss_value = float(loss_accumulator / len(batch))

        self.training_losses.append(loss_value)
        self.training_steps += 1
        return loss_value

    def update_target_network(self) -> None:
        if self.use_pytorch:
            self.target_network.load_state_dict(self.q_network.state_dict())

    def decay_epsilon(self) -> None:
        self.epsilon = max(self.epsilon_end, self.epsilon * self.epsilon_decay)

    def save_model(self, path: str) -> None:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        if self.use_pytorch:
            checkpoint = {
                'q_network_state_dict': self.q_network.state_dict(),
                'target_network_state_dict': self.target_network.state_dict(),
                'optimizer_state_dict': self.optimizer.state_dict(),
                'epsilon': self.epsilon,
                'training_steps': self.training_steps,
                'training_losses': self.training_losses,
                'hyperparameters': {
                    'state_size': self.state_size,
                    'action_size': self.action_size,
                    'learning_rate': self.learning_rate,
                    'gamma': self.gamma,
                    'epsilon_start': self.epsilon_start,
                    'epsilon_end': self.epsilon_end,
                    'epsilon_decay': self.epsilon_decay,
                },
            }
            torch.save(checkpoint, path)
        else:
            checkpoint = {
                'q_table': self.q_table,
                'epsilon': self.epsilon,
                'training_steps': self.training_steps,
                'training_losses': self.training_losses,
                'hyperparameters': {
                    'state_size': self.state_size,
                    'action_size': self.action_size,
                    'learning_rate': self.learning_rate,
                    'gamma': self.gamma,
                    'epsilon_start': self.epsilon_start,
                    'epsilon_end': self.epsilon_end,
                    'epsilon_decay': self.epsilon_decay,
                },
            }
            np.save(path, checkpoint)

    def load_model(self, path: str) -> None:
        if self.use_pytorch:
            checkpoint = torch.load(path, map_location=self.device)
            self.q_network.load_state_dict(checkpoint['q_network_state_dict'])
            self.target_network.load_state_dict(checkpoint['target_network_state_dict'])
            self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            self.epsilon = float(checkpoint.get('epsilon', self.epsilon))
            self.training_steps = int(checkpoint.get('training_steps', 0))
            self.training_losses = list(checkpoint.get('training_losses', []))
        else:
            checkpoint = np.load(path, allow_pickle=True).item()
            self.q_table = checkpoint['q_table']
            self.epsilon = float(checkpoint.get('epsilon', self.epsilon))
            self.training_steps = int(checkpoint.get('training_steps', 0))
            self.training_losses = list(checkpoint.get('training_losses', []))

    def get_statistics(self) -> Dict[str, Any]:
        return {
            'backend': 'pytorch' if self.use_pytorch else 'numpy',
            'epsilon': float(self.epsilon),
            'epsilon_start': float(self.epsilon_start),
            'epsilon_end': float(self.epsilon_end),
            'epsilon_decay': float(self.epsilon_decay),
            'training_steps': int(self.training_steps),
            'buffer_size': int(len(self.replay_buffer)),
            'loss_count': int(len(self.training_losses)),
        }

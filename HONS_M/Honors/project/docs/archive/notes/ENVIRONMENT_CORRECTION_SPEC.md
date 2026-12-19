# Environment Correction Specification

## Problem Statement

The current `dpsgd_rl_env.py` does NOT match the paper's Section III-C specifications (Equations 3-5). This must be fixed before ANY new experiments (Phase 2-6) are run.

## Required Implementation: `dpsgd_rl_env_paper_compliant.py`

Create a new file that implements EXACTLY what the paper describes.

---

## State Space (Equation 3)

**Paper states**: `st = (acct, ρt, τt, κt, ϕt)`

```python
def _get_state(self):
    """
    Construct state vector matching paper Eq. 3
    
    Returns 5-dimensional state:
    - acc_t: model accuracy after round t [0,1]
    - ρ_t (rho): privacy budget remaining fraction [0,1]
    - τ_t (tau): threat severity (attack class ratio in current round data) [0,1]
    - κ_t (kappa): data heterogeneity (KL divergence across clients) [0,1]
    - ϕ_t (phi): round progress [0,1]
    """
    # Accuracy: from evaluation after round t
    acc_t = self.current_accuracy  # NOT macro_f1, actual accuracy metric
    
    # Privacy remaining
    rho_t = max(0.0, 1.0 - self.epsilon_total / self.max_budget)
    
    # Threat severity: REAL attack class ratio in round's training data
    tau_t = self._compute_threat_severity()
    
    # Heterogeneity: KL divergence of class distributions across clients
    kappa_t = self._compute_heterogeneity()
    
    # Progress
    phi_t = self.round / self.n_rounds
    
    return np.array([acc_t, rho_t, tau_t, kappa_t, phi_t], dtype=np.float32)
```

### Critical Implementation Notes

**τt (threat severity)**:
```python
def _compute_threat_severity(self):
    """
    Compute actual attack class ratio in current round's client data.
    NOT test-set performance, NOT lagged metric - actual training data composition.
    
    Returns fraction of samples in attack classes (1-4) vs Normal (0).
    """
    total_attack = 0
    total_samples = 0
    for X, y in self.client_splits:
        # Classes: 0=Normal, 1=DDoS, 2=MITM, 3=Malware, 4=Reconnaissance
        attack_mask = (y >= 1)
        total_attack += attack_mask.sum()
        total_samples += len(y)
    return total_attack / max(1, total_samples)
```

**κt (heterogeneity)**:
```python
def _compute_heterogeneity(self):
    """
    Compute data heterogeneity across clients using KL divergence.
    Measures how non-IID the data distribution is.
    
    Returns normalized KL divergence [0,1] where:
    - 0 = perfectly IID (all clients have same class distribution)
    - 1 = maximally heterogeneous
    """
    # Compute class distribution for each client
    client_distributions = []
    for X, y in self.client_splits:
        counts = np.bincount(y.astype(int), minlength=5)
        dist = counts / max(1, counts.sum())
        client_distributions.append(dist)
    
    # Global distribution
    all_y = np.concatenate([y for _, y in self.client_splits])
    global_counts = np.bincount(all_y.astype(int), minlength=5)
    global_dist = global_counts / max(1, global_counts.sum())
    
    # Average KL divergence from global distribution
    kl_divs = []
    for client_dist in client_distributions:
        # KL(client || global) with epsilon to avoid log(0)
        kl = np.sum(np.where(
            client_dist > 0,
            client_dist * np.log((client_dist + 1e-10) / (global_dist + 1e-10)),
            0
        ))
        kl_divs.append(kl)
    
    avg_kl = np.mean(kl_divs)
    
    # Normalize to [0,1] - theoretical max KL for 5 classes is log(5) ≈ 1.61
    normalized_kl = np.clip(avg_kl / 1.61, 0.0, 1.0)
    
    return float(normalized_kl)
```

---

## Action Space (Equation 4)

**Paper states**: `A = {0.1, 0.5, 1.0, 2.0, 5.0}`

```python
EPSILON_ACTIONS = [0.1, 0.5, 1.0, 2.0, 5.0]

self.action_space = spaces.Discrete(5)
```

**Current `dpsgd_rl_env.py` has**: `[0.5, 1.0, 2.0, 5.0, 10.0]` ❌

**Must fix**: Include 0.1 (most conservative), remove 10.0

---

## Reward Function (Equation 5)

**Paper states**:
```
Rt = 200·acct − 0.1·(εt/5) + 150·τt + 50·1[acct≥0.95] − 100·1[ρt<0.1]
```

```python
def _compute_reward(self, epsilon, acc_t, tau_t, rho_t):
    """
    Compute reward exactly matching paper Eq. 5
    
    Args:
        epsilon: epsilon value chosen this round
        acc_t: accuracy after this round
        tau_t: threat severity
        rho_t: privacy remaining fraction
    
    Returns reward value
    """
    # Term 1: Accuracy reward (200·acc)
    accuracy_reward = 200.0 * acc_t
    
    # Term 2: Privacy cost (−0.1·(ε/5))
    privacy_cost = 0.1 * (epsilon / 5.0)
    
    # Term 3: Threat bonus (150·τ)
    threat_bonus = 150.0 * tau_t
    
    # Term 4: High-accuracy bonus (50·1[acc≥0.95])
    high_acc_bonus = 50.0 if acc_t >= 0.95 else 0.0
    
    # Term 5: Budget-depletion penalty (−100·1[ρ<0.1])
    budget_penalty = 100.0 if rho_t < 0.1 else 0.0
    
    reward = accuracy_reward - privacy_cost + threat_bonus + high_acc_bonus - budget_penalty
    
    return reward
```

**Current `dpsgd_rl_env.py` has**: Completely different formula ❌

---

## Environment Parameters

**Paper specifies**:
- Max rounds per episode: `Tmax = 50`
- Privacy budget: Total epsilon budget (implied from results: ~10.0)

```python
def __init__(
    self,
    client_splits,
    X_test,
    y_test,
    n_rounds=50,  # NOT 15 - must be 50
    input_dim=42,
    max_epsilon_budget=50.0,
):
```

---

## Model Reset Per Episode

**Paper Algorithm 1 line 3**: "Reset FL environment; observe initial state s0"

This means **fresh model each episode**, not weight persistence.

```python
def reset(self, seed=None, options=None):
    super().reset(seed=seed)
    
    # ALWAYS create fresh model - no weight persistence across episodes
    init_model = IIoTClassifier(self.input_dim, 5)
    self.global_weights = init_model.state_dict()
    
    self.accountant = RenyiPrivacyAccountant(delta=1e-5)
    self.round = 0
    self.epsilon_total = 0.0
    self.current_accuracy = 0.0  # Will be measured after first round
    
    return self._get_state(), {}
```

**Current `dpsgd_rl_env.py` has**: `if not hasattr(self, 'global_weights') or ...` ❌
This only initializes once, then reuses weights forever.

---

## Complete File Template

```python
"""
Paper-compliant RL environment for DQN-controlled epsilon selection.
Implements exactly what Section III-C describes (Equations 3-5).
"""

import numpy as np
import gymnasium as gym
from gymnasium import spaces

from models.dpsgd_federated import (
    IIoTClassifier,
    evaluate_model,
    epsilon_to_sigma,
    run_one_federated_round,
)
from privacy.privacy_accountant import RenyiPrivacyAccountant

# Paper Eq. 4: Action space
EPSILON_ACTIONS = [0.1, 0.5, 1.0, 2.0, 5.0]


class DPSGDRLEnvPaperCompliant(gym.Env):
    """
    RL environment matching paper's Section III-C specifications exactly.
    
    State (Eq. 3): st = (acct, ρt, τt, κt, ϕt)
    Action (Eq. 4): A = {0.1, 0.5, 1.0, 2.0, 5.0}
    Reward (Eq. 5): Rt = 200·acc − 0.1·(ε/5) + 150·τ + 50·1[acc≥0.95] − 100·1[ρ<0.1]
    """

    def __init__(
        self,
        client_splits,
        X_test,
        y_test,
        n_rounds=50,  # Paper: Tmax = 50
        input_dim=42,
        max_epsilon_budget=50.0,
    ):
        super().__init__()
        self.client_splits = client_splits
        self.X_test = X_test
        self.y_test = y_test
        self.n_rounds = n_rounds
        self.input_dim = input_dim
        self.max_budget = max_epsilon_budget

        # State: [acc, rho, tau, kappa, phi] - 5D matching Eq. 3
        self.observation_space = spaces.Box(
            low=0.0, high=1.0, shape=(5,), dtype=np.float32
        )
        
        # Action: 5 epsilon values matching Eq. 4
        self.action_space = spaces.Discrete(len(EPSILON_ACTIONS))
        
        self.reset()

    def reset(self, seed=None, options=None):
        """Reset environment with FRESH model (not weight persistence)"""
        super().reset(seed=seed)
        
        # Always create fresh model (paper Algorithm 1 line 3)
        init_model = IIoTClassifier(self.input_dim, 5)
        self.global_weights = init_model.state_dict()
        
        self.accountant = RenyiPrivacyAccountant(delta=1e-5)
        self.round = 0
        self.epsilon_total = 0.0
        self.current_accuracy = 0.0
        
        return self._get_state(), {}

    def _compute_threat_severity(self):
        """τt: Attack class ratio in current round data (Eq. 3 component 3)"""
        total_attack = 0
        total_samples = 0
        for X, y in self.client_splits:
            attack_mask = (y >= 1)  # Classes 1-4 are attacks
            total_attack += attack_mask.sum()
            total_samples += len(y)
        return total_attack / max(1, total_samples)

    def _compute_heterogeneity(self):
        """κt: Data heterogeneity via KL divergence (Eq. 3 component 4)"""
        client_distributions = []
        for X, y in self.client_splits:
            counts = np.bincount(y.astype(int), minlength=5)
            dist = counts / max(1, counts.sum())
            client_distributions.append(dist)
        
        all_y = np.concatenate([y for _, y in self.client_splits])
        global_counts = np.bincount(all_y.astype(int), minlength=5)
        global_dist = global_counts / max(1, global_counts.sum())
        
        kl_divs = []
        for client_dist in client_distributions:
            kl = np.sum(np.where(
                client_dist > 0,
                client_dist * np.log((client_dist + 1e-10) / (global_dist + 1e-10)),
                0
            ))
            kl_divs.append(kl)
        
        avg_kl = np.mean(kl_divs)
        normalized_kl = np.clip(avg_kl / 1.61, 0.0, 1.0)  # Max KL for 5 classes
        return float(normalized_kl)

    def _get_state(self):
        """Construct state vector matching paper Eq. 3"""
        acc_t = self.current_accuracy  # Paper notation
        rho_t = max(0.0, 1.0 - self.epsilon_total / self.max_budget)
        tau_t = self._compute_threat_severity()
        kappa_t = self._compute_heterogeneity()
        phi_t = self.round / self.n_rounds
        
        return np.array([acc_t, rho_t, tau_t, kappa_t, phi_t], dtype=np.float32)

    def _compute_reward(self, epsilon, acc_t, tau_t, rho_t):
        """Compute reward exactly matching paper Eq. 5"""
        accuracy_reward = 200.0 * acc_t
        privacy_cost = 0.1 * (epsilon / 5.0)
        threat_bonus = 150.0 * tau_t
        high_acc_bonus = 50.0 if acc_t >= 0.95 else 0.0
        budget_penalty = 100.0 if rho_t < 0.1 else 0.0
        
        reward = accuracy_reward - privacy_cost + threat_bonus + high_acc_bonus - budget_penalty
        return reward

    def step(self, action):
        """Execute one FL round with chosen epsilon"""
        epsilon = EPSILON_ACTIONS[action]

        # Real DP-SGD federated training
        self.global_weights = run_one_federated_round(
            self.global_weights,
            self.client_splits,
            epsilon=epsilon,
            input_dim=self.input_dim,
            n_epochs=15,
            batch_size=256,
            round_seed=self.round * 1000,
        )

        # Update privacy accounting
        sigma = epsilon_to_sigma(epsilon)
        self.accountant.step(sigma)
        self.epsilon_total += epsilon
        self.round += 1

        # Evaluate model
        acc, macro_f1, weighted_f1, per_class = evaluate_model(
            self.global_weights,
            self.X_test,
            self.y_test,
            self.input_dim,
        )
        
        # Update current accuracy for state
        self.current_accuracy = acc  # Use accuracy, not F1

        # Get state components for reward computation
        state = self._get_state()
        acc_t, rho_t, tau_t, kappa_t, phi_t = state

        # Compute reward using paper Eq. 5
        reward = self._compute_reward(epsilon, acc_t, tau_t, rho_t)

        # Check termination
        done = self.round >= self.n_rounds or self.epsilon_total >= self.max_budget
        next_state = state if not done else np.zeros(5, dtype=np.float32)

        info = {
            'accuracy': acc,
            'macro_f1': macro_f1,
            'weighted_f1': weighted_f1,
            'per_class_f1': per_class,
            'epsilon_this_round': epsilon,
            'epsilon_total': self.epsilon_total,
            'rdp_epsilon': self.accountant.get_epsilon(),
            'threat_severity': tau_t,
            'heterogeneity': kappa_t,
        }
        
        return next_state, reward, done, False, info
```

---

## Verification Checklist

Before running any experiments, verify:

- [ ] Action space: `[0.1, 0.5, 1.0, 2.0, 5.0]`
- [ ] State: `[acc, rho, tau, kappa, phi]`
- [ ] τt computed from actual round data, not test performance
- [ ] κt computed via KL divergence
- [ ] Reward uses Eq. 5 with coefficients: `200, -0.1, 150, 50, -100`
- [ ] n_rounds default = 50
- [ ] Model resets every episode (no weight persistence)
- [ ] Uses real DP-SGD via `run_one_federated_round()`

---

## What to Do With This

1. **Implement this file exactly as specified**
2. **Test with 1 seed** - verify it runs without errors
3. **Compare 1-seed result** to old environment - expect differences
4. **Run 5-seed reproduction** of Table III with compliant environment
5. **Only after verification** proceed to Phase 2 non-stationary experiments

DO NOT use the old `dpsgd_rl_env.py` or build Phase 2 on top of it. The foundation must be correct first.

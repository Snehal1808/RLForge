import torch
import torch.nn.functional as F
from torch.distributions import Categorical
from networks.actor_critic import ActorCritic


class PPOAgent:
    def __init__(self, state_dim, action_dim, cfg, device):
        self.device = device
        self.cfg = cfg
        self.model = ActorCritic(
            state_dim, action_dim, cfg.get("hidden_dim", 128)
        ).to(device)
        self.optimizer = torch.optim.Adam(
            self.model.parameters(), lr=cfg["learning_rate"]
        )
        self.last_update_stats = {}

    @torch.no_grad()
    def act(self, state, deterministic=False, generator=None):
        """Select an action; an optional generator isolates evaluation RNG streams."""
        x = torch.as_tensor(
            state, dtype=torch.float32, device=self.device
        ).unsqueeze(0)
        logits, value = self.model(x)
        distribution = Categorical(logits=logits)
        if deterministic:
            action = logits.argmax(-1)
        elif generator is None:
            action = distribution.sample()
        else:
            probabilities = distribution.probs
            action = torch.multinomial(probabilities, 1, generator=generator).squeeze(-1)
        return (
            int(action.item()),
            float(distribution.log_prob(action).item()),
            float(value.item()),
        )

    @torch.no_grad()
    def value(self, state):
        x = torch.as_tensor(
            state, dtype=torch.float32, device=self.device
        ).unsqueeze(0)
        return float(self.model(x)[1].item())

    def update(self, data):
        advantages = data["advantages"]
        advantages = (advantages - advantages.mean()) / (
            advantages.std(unbiased=False) + 1e-8
        )
        sample_count = len(advantages)
        minibatch_size = min(self.cfg["minibatch_size"], sample_count)
        losses, policy_losses, value_losses, entropies = [], [], [], []
        approx_kls, clip_fractions = [], []
        target_kl = self.cfg.get("target_kl")
        early_stopped = False

        for _ in range(self.cfg["update_epochs"]):
            indices = torch.randperm(sample_count, device=self.device)
            for start in range(0, sample_count, minibatch_size):
                batch = indices[start:start + minibatch_size]
                logits, values = self.model(data["states"][batch])
                distribution = Categorical(logits=logits)
                new_log_probs = distribution.log_prob(data["actions"][batch])
                log_ratio = new_log_probs - data["old_log_probs"][batch]
                ratio = log_ratio.exp()

                unclipped = ratio * advantages[batch]
                clipped = torch.clamp(
                    ratio,
                    1 - self.cfg["clip_coef"],
                    1 + self.cfg["clip_coef"],
                ) * advantages[batch]
                policy_loss = -torch.minimum(unclipped, clipped).mean()
                # Huber loss is less sensitive to large early critic-target errors.
                value_loss = F.smooth_l1_loss(values, data["returns"][batch])
                entropy = distribution.entropy().mean()
                loss = (
                    policy_loss
                    + self.cfg["value_coef"] * value_loss
                    - self.cfg["entropy_coef"] * entropy
                )

                with torch.no_grad():
                    approx_kl = ((ratio - 1) - log_ratio).mean()
                    clip_fraction = (
                        (torch.abs(ratio - 1) > self.cfg["clip_coef"])
                        .float()
                        .mean()
                    )

                self.optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(),
                    self.cfg.get("gradient_clip", 0.5),
                )
                self.optimizer.step()

                losses.append(float(loss.item()))
                policy_losses.append(float(policy_loss.item()))
                value_losses.append(float(value_loss.item()))
                entropies.append(float(entropy.item()))
                approx_kls.append(float(approx_kl.item()))
                clip_fractions.append(float(clip_fraction.item()))

                if target_kl is not None and approx_kl.item() > target_kl:
                    early_stopped = True
                    break
            if early_stopped:
                break

        self.last_update_stats = {
            "policy_loss": sum(policy_losses) / max(1, len(policy_losses)),
            "value_loss": sum(value_losses) / max(1, len(value_losses)),
            "entropy": sum(entropies) / max(1, len(entropies)),
            "approx_kl": sum(approx_kls) / max(1, len(approx_kls)),
            "clip_fraction": sum(clip_fractions) / max(1, len(clip_fractions)),
            "early_stopped": float(early_stopped),
        }
        return sum(losses) / max(1, len(losses))

    def state_dict(self):
        return {
            "model": self.model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
        }

    def load_state_dict(self, data):
        self.model.load_state_dict(data["model"])
        self.optimizer.load_state_dict(data["optimizer"])

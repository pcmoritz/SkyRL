"""DPPO with Tmax's importance-ratio cap, as a recipe-local policy loss (``dppo_capped``).

SkyRL's ``dppo`` loss weights each kept token's gradient by the uncapped ratio ``r = pi / mu`` (current over
sampling probability). Tmax (hamishivi/tmax@2c7f55e0, ``open_instruct/grpo_utils.py``, ``--dppo_ratio_cap 10``) and
DPPO's reference implementation (sail-sg/Stable-RL, ``clip_ratio_c=10``) cap that weight at ``c``:
the gradient is ``-A * min(r, c) * mask * grad(log pi)``. DPPO's trust region bounds ``|pi - mu|``, not the
ratio, so a token the sampler gave 0.1% and the trainer now gives 5% stays inside a 0.1 total-variation region with
weight 50; the cap bounds it. Such tokens show up mostly with stale samples (fully-async training).

The loss keeps the ratio form of SkyRL's ``dppo`` (value ``-A * min(r, c) * mask``), so logged losses mean the same
with and without the cap. It does not support score centering (``trainer.algorithm.enable_score_centering``):
SkyRL's centering weight is defined for its built-in losses only.

It is registered under its own name rather than replacing ``dppo``: the registry sends Ray workers only names they
don't already have, so a replaced ``dppo`` would stay uncapped on the training workers. One consequence: SkyRL
skips the old-logprobs forward pass only for built-in losses it knows don't read them, so synchronous training
with ``dppo_capped`` runs that forward pass and the loss ignores its result (still correct, a bit slower).
"""

from typing import Callable, Optional, Tuple

import torch

from skyrl.backends.skyrl_train.utils.off_policy_correction_utils import (
    DPPOTrustRegion,
    DPPOType,
    apply_off_policy_correction,
    sampler_ratio,
)
from skyrl.backends.skyrl_train.utils.ppo_utils import PolicyLossRegistry, reduce_loss
from skyrl.backends.skyrl_train.utils.torch_utils import masked_mean
from skyrl.train.config import AlgorithmConfig

LOSS_NAME = "dppo_capped"


def make_dppo_capped_loss(ratio_cap: float) -> Callable:
    """SkyRL's ``dppo`` loss with each token's gradient weight capped at ``ratio_cap`` (> 0)."""
    if not ratio_cap > 0:
        raise ValueError(f"the DPPO ratio cap must be positive, got {ratio_cap}")

    def dppo_capped_policy_loss(
        log_probs: torch.Tensor,
        old_log_probs: torch.Tensor,
        advantages: torch.Tensor,
        config: AlgorithmConfig,
        loss_mask: Optional[torch.Tensor] = None,
        rollout_logprobs: Optional[torch.Tensor] = None,
        score_centering_term: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, dict[str, float]]:
        if score_centering_term is not None:
            raise ValueError(f"{LOSS_NAME} does not support score centering; use policy_loss_type=dppo for it")
        # As SkyRL's dppo: the rollout logprobs are the behavior policy for both the ratio and the mask.
        mu_log_probs = rollout_logprobs if rollout_logprobs is not None else old_log_probs
        ratio = sampler_ratio(log_probs - mu_log_probs, out_dtype=log_probs.dtype)

        trust_region = DPPOTrustRegion(
            DPPOType(config.dppo.dppo_type), delta_low=config.dppo.delta_low, delta_high=config.dppo.delta_high
        )
        with torch.no_grad():
            trainer_log_probs = log_probs.detach()
            keep_positive = trust_region.keep(trainer_log_probs, mu_log_probs, negative_advantage=False)
            keep_negative = trust_region.keep(trainer_log_probs, mu_log_probs, negative_advantage=True)
            keep = torch.where(advantages > 0, keep_positive, torch.where(advantages < 0, keep_negative, True))
            mask = keep.to(advantages.dtype)
            detached = ratio.detach()
            capped = detached > ratio_cap
            # min(r, c) / r: 1 below the cap, c / r above it. The ratio is exp of a clamped log-ratio, so it is > 0.
            cap_scale = detached.clamp(max=ratio_cap) / detached

        loss = -(ratio * cap_scale * advantages * mask)

        loss_metrics = {
            "clip_ratio": masked_mean((mask == 0).float(), loss_mask).mean().detach().item(),
            "dppo_ratio_capped_frac": masked_mean((capped & (mask > 0)).float(), loss_mask).mean().detach().item(),
        }
        loss, loss_mask, off_policy_metrics = apply_off_policy_correction(
            loss, old_log_probs, rollout_logprobs, loss_mask, config.off_policy_correction
        )
        loss_metrics.update(off_policy_metrics)
        return reduce_loss(loss, loss_mask), loss_metrics

    return dppo_capped_policy_loss


def register_dppo_capped(ratio_cap: float) -> None:
    """Register ``dppo_capped`` with the cap baked in. Call in the driver before Ray starts; SkyRL then syncs it
    to every worker."""
    PolicyLossRegistry.register(LOSS_NAME, make_dppo_capped_loss(ratio_cap))

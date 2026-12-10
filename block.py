from dataclasses import dataclass
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from layers import RMSNorm, CausalSelfAttention, SwiGLU
from branches import (
    Route,
    ProposalBranch,
    CriticBranch,
    CorrectorBranch,
    CommitController,
)


@dataclass
class VBCTDiagnostics:
    proposal: torch.Tensor
    critic_state: torch.Tensor
    correction: torch.Tensor
    route_logits: torch.Tensor
    route_probabilities: torch.Tensor
    proposal_correction_cosine: torch.Tensor
    gamma: torch.Tensor


def inverse_softplus(value):
    return math.log(math.expm1(value))


class TransformerBlock(nn.Module):
    """
    Standard pre-RMSNorm Transformer block.

    A = Attention(RMSNorm_A(H))
    U = H + A
    F = SwiGLU(RMSNorm_F(U))
    H_next = U + F
    """

    def __init__(self, config):
        super().__init__()

        self.attention_norm = RMSNorm(
            config.d_model,
            config.eps,
        )
        self.attention = CausalSelfAttention(config)

        self.ffn_norm = RMSNorm(
            config.d_model,
            config.eps,
        )
        self.ffn = SwiGLU(
            config.d_model,
            config.d_ff,
            config.d_model,
            config.dropout,
        )

    def forward(
        self,
        hidden_state,
        forced_route=None,
        return_diagnostics=False,
    ):
        del forced_route

        attention_update = self.attention(
            self.attention_norm(hidden_state)
        )

        temporary_state = (
            hidden_state + attention_update
        )

        ffn_update = self.ffn(
            self.ffn_norm(temporary_state)
        )

        output = temporary_state + ffn_update

        if return_diagnostics:
            return output, None

        return output


class VBCTBlock(nn.Module):
    """
    Full dense, soft-routing VBCT block.

    P = Proposal(H)
    C = Critic(H, P)
    G = Controller(H, P, C)
    R = Corrector(H, P, C)

    H_next
        = H + gamma * (G_A ⊙ P + G_C ⊙ R)

    The skip route contributes:
        G_S ⊙ 0 = 0
    """

    def __init__(self, config):
        super().__init__()

        self.eps = config.eps

        self.proposal = ProposalBranch(config)
        self.critic = CriticBranch(config)
        self.controller = CommitController(config)
        self.corrector = CorrectorBranch(config)

        # gamma = softplus(rho) > 0
        # Initialise gamma exactly to 1.
        self.rho = nn.Parameter(
            torch.tensor(
                inverse_softplus(1.0),
                dtype=torch.float32,
            )
        )

    @property
    def gamma(self):
        return F.softplus(self.rho)

    def set_temperature(self, temperature):
        self.controller.set_temperature(temperature)

    def _force_route(
        self,
        route_probabilities,
        forced_route,
    ):
        if forced_route is None:
            return route_probabilities

        route_names = {
            "accept": Route.ACCEPT,
            "correct": Route.CORRECT,
            "skip": Route.SKIP,
        }

        forced_route = forced_route.lower()

        if forced_route not in route_names:
            raise ValueError(
                "forced_route must be accept, correct, "
                "skip, or None."
            )

        forced = torch.zeros_like(
            route_probabilities
        )

        forced[
            ..., int(route_names[forced_route])
        ] = 1.0

        return forced

    def forward(
        self,
        hidden_state,
        forced_route=None,
        return_diagnostics=False,
    ):
        # 1. Standard attention-plus-FFN update becomes P.
        proposal = self.proposal(hidden_state)

        # 2. Critic examines H and P.
        critic_state = self.critic(
            hidden_state,
            proposal,
        )

        # 3. Controller produces accept/correct/skip.
        route_probabilities, route_logits = (
            self.controller(
                hidden_state,
                proposal,
                critic_state,
            )
        )

        route_probabilities = self._force_route(
            route_probabilities,
            forced_route,
        )

        # 4. Dense prototype computes R for every token.
        correction = self.corrector(
            hidden_state,
            proposal,
            critic_state,
        )

        accept_gate = route_probabilities[
            ..., Route.ACCEPT:Route.ACCEPT + 1
        ]
        correct_gate = route_probabilities[
            ..., Route.CORRECT:Route.CORRECT + 1
        ]

        # 5. Conditional residual commitment.
        selected_update = (
            accept_gate * proposal
            + correct_gate * correction
        )

        output = (
            hidden_state
            + self.gamma * selected_update
        )

        if not return_diagnostics:
            return output

        diagnostics = VBCTDiagnostics(
            proposal=proposal,
            critic_state=critic_state,
            correction=correction,
            route_logits=route_logits,
            route_probabilities=route_probabilities,
            proposal_correction_cosine=(
                F.cosine_similarity(
                    proposal,
                    correction,
                    dim=-1,
                    eps=self.eps,
                )
            ),
            gamma=self.gamma,
        )

        return output, diagnostics

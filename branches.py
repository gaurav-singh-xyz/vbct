from enum import IntEnum

import torch
import torch.nn as nn
import torch.nn.functional as F

from layers import (
    RMSNorm,
    CausalSelfAttention,
    SwiGLU,
)


class Route(IntEnum):
    ACCEPT = 0
    CORRECT = 1
    SKIP = 2


class ProposalBranch(nn.Module):
    """
    A = Attention(RMSNorm_A(H))
    U = H + A
    F = SwiGLU(RMSNorm_F(U))
    P = A + F

    P is the same update a standard Transformer would commit.
    VBCT treats it as an uncommitted proposal.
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
            d_in=config.d_model,
            d_hidden=config.d_ff,
            d_out=config.d_model,
            dropout=config.dropout,
        )

    def forward(
        self,
        hidden_state,
        return_details=False,
    ):
        attention_input = self.attention_norm(
            hidden_state
        )

        attention_update = self.attention(
            attention_input
        )

        # Temporary state used only to calculate the FFN part.
        temporary_state = (
            hidden_state + attention_update
        )

        ffn_update = self.ffn(
            self.ffn_norm(temporary_state)
        )

        proposal = attention_update + ffn_update

        if return_details:
            return proposal, {
                "attention_update": attention_update,
                "temporary_state": temporary_state,
                "ffn_update": ffn_update,
            }

        return proposal


class CriticBranch(nn.Module):
    """
    Z_C = [
        H_bar;
        P_bar;
        H_bar ⊙ P_bar;
        |H_bar - P_bar|
    ]

    C = W_C2 SiLU(W_C1 Z_C + b_C1) + b_C2
    """

    def __init__(self, config):
        super().__init__()

        self.state_norm = RMSNorm(
            config.d_model,
            config.eps,
        )
        self.proposal_norm = RMSNorm(
            config.d_model,
            config.eps,
        )

        self.input_projection = nn.Linear(
            4 * config.d_model,
            config.d_critic,
        )
        self.output_projection = nn.Linear(
            config.d_critic,
            config.d_model,
        )

    def forward(self, hidden_state, proposal):
        normalised_state = self.state_norm(
            hidden_state
        )
        normalised_proposal = self.proposal_norm(
            proposal
        )

        product = (
            normalised_state * normalised_proposal
        )

        absolute_difference = torch.abs(
            normalised_state - normalised_proposal
        )

        critic_features = torch.cat(
            [
                normalised_state,
                normalised_proposal,
                product,
                absolute_difference,
            ],
            dim=-1,
        )

        critic_hidden = F.silu(
            self.input_projection(critic_features)
        )

        return self.output_projection(
            critic_hidden
        )


class CorrectorBranch(nn.Module):
    """
    Z_R = [H_bar; P_bar; C_bar]

    R = SwiGLU(Z_R)
    """

    def __init__(self, config):
        super().__init__()

        self.state_norm = RMSNorm(
            config.d_model,
            config.eps,
        )
        self.proposal_norm = RMSNorm(
            config.d_model,
            config.eps,
        )
        self.critic_norm = RMSNorm(
            config.d_model,
            config.eps,
        )

        self.network = SwiGLU(
            d_in=3 * config.d_model,
            d_hidden=config.d_corrector,
            d_out=config.d_model,
            dropout=config.dropout,
        )

        # Start with a small correction branch.
        nn.init.normal_(
            self.network.output.weight,
            mean=0.0,
            std=0.01,
        )
        nn.init.zeros_(
            self.network.output.bias
        )

    def forward(
        self,
        hidden_state,
        proposal,
        critic_state,
    ):
        corrector_input = torch.cat(
            [
                self.state_norm(hidden_state),
                self.proposal_norm(proposal),
                self.critic_norm(critic_state),
            ],
            dim=-1,
        )

        return self.network(corrector_input)


class CommitController(nn.Module):
    """
    Z_G = [
        H_bar;
        P_bar;
        C_bar;
        RMS(P);
        cosine(H, P)
    ]

    Lambda = ControllerMLP(Z_G)

    [G_A, G_C, G_S]
        = softmax(Lambda / temperature)
    """

    def __init__(self, config):
        super().__init__()

        self.eps = config.eps
        self.temperature = float(
            config.routing_temperature
        )

        self.state_norm = RMSNorm(
            config.d_model,
            config.eps,
        )
        self.proposal_norm = RMSNorm(
            config.d_model,
            config.eps,
        )
        self.critic_norm = RMSNorm(
            config.d_model,
            config.eps,
        )

        self.hidden = nn.Linear(
            3 * config.d_model + 2,
            config.d_gate,
        )

        self.route_output = nn.Linear(
            config.d_gate,
            3,
        )

        priors = torch.tensor(
            [
                config.accept_prior,
                config.correct_prior,
                config.skip_prior,
            ],
            dtype=self.route_output.bias.dtype,
        )

        # Initially, input-dependent route weights are zero.
        nn.init.zeros_(self.route_output.weight)

        # Since:
        #
        # G = softmax(logits / temperature)
        #
        # choosing:
        #
        # logits = temperature * log(prior)
        #
        # gives G = prior exactly at initialisation.
        with torch.no_grad():
            initial_logits = (
                self.temperature
                * torch.log(priors)
            )
            self.route_output.bias.copy_(
                initial_logits
            )

    def set_temperature(self, temperature):
        if temperature <= 0:
            raise ValueError(
                "Routing temperature must be positive."
            )

        self.temperature = float(temperature)

    def forward(
        self,
        hidden_state,
        proposal,
        critic_state,
    ):
        proposal_magnitude = torch.sqrt(
            proposal.pow(2).mean(
                dim=-1,
                keepdim=True,
            )
            + self.eps
        )

        state_proposal_cosine = (
            F.cosine_similarity(
                hidden_state,
                proposal,
                dim=-1,
                eps=self.eps,
            ).unsqueeze(-1)
        )

        controller_input = torch.cat(
            [
                self.state_norm(hidden_state),
                self.proposal_norm(proposal),
                self.critic_norm(critic_state),
                proposal_magnitude,
                state_proposal_cosine,
            ],
            dim=-1,
        )

        controller_hidden = F.silu(
            self.hidden(controller_input)
        )

        route_logits = self.route_output(
            controller_hidden
        )

        route_probabilities = F.softmax(
            route_logits / self.temperature,
            dim=-1,
        )

        return route_probabilities, route_logits

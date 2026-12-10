import torch
import torch.nn as nn
import torch.nn.functional as F

from layers import RMSNorm
from block import TransformerBlock, VBCTBlock


class DecoderLanguageModel(nn.Module):
    """
    Shared decoder-only language model.

    X
      -> token embedding H^(0)
      -> L model blocks
      -> final RMSNorm
      -> vocabulary logits
    """

    def __init__(self, config):
        super().__init__()

        config.validate()
        self.config = config

        self.token_embedding = nn.Embedding(
            config.vocab_size,
            config.d_model,
        )

        self.embedding_dropout = nn.Dropout(
            config.dropout
        )

        block_class = {
            "baseline": TransformerBlock,
            "vbct": VBCTBlock,
        }[config.model_type]

        self.blocks = nn.ModuleList(
            [
                block_class(config)
                for _ in range(config.n_layers)
            ]
        )

        self.final_norm = RMSNorm(
            config.d_model,
            config.eps,
        )

        self.lm_head = nn.Linear(
            config.d_model,
            config.vocab_size,
            bias=False,
        )

        # Weight tying: W_vocab = E.
        self.lm_head.weight = (
            self.token_embedding.weight
        )

        self.apply(self._initialise_weights)

        # Reapply controller-specific initialisation because
        # self.apply() also visits its Linear layers.
        if config.model_type == "vbct":
            for block in self.blocks:
                controller = block.controller

                nn.init.zeros_(
                    controller.route_output.weight
                )

                priors = torch.tensor(
                    [
                        config.accept_prior,
                        config.correct_prior,
                        config.skip_prior,
                    ],
                    dtype=(
                        controller
                        .route_output
                        .bias
                        .dtype
                    ),
                )

                with torch.no_grad():
                    controller.route_output.bias.copy_(
                        config.routing_temperature
                        * torch.log(priors)
                    )

                # Restore the deliberately small corrector
                # output after generic initialisation.
                nn.init.normal_(
                    block.corrector
                    .network
                    .output
                    .weight,
                    mean=0.0,
                    std=0.01,
                )
                nn.init.zeros_(
                    block.corrector
                    .network
                    .output
                    .bias
                )

    def _initialise_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(
                module.weight,
                mean=0.0,
                std=0.02,
            )

            if module.bias is not None:
                nn.init.zeros_(module.bias)

        elif isinstance(module, nn.Embedding):
            nn.init.normal_(
                module.weight,
                mean=0.0,
                std=0.02,
            )

    def set_routing_temperature(self, temperature):
        if self.config.model_type != "vbct":
            return

        for block in self.blocks:
            block.set_temperature(temperature)

    def forward(
        self,
        token_ids,
        targets=None,
        forced_route=None,
        return_diagnostics=False,
    ):
        if token_ids.size(1) > self.config.context_length:
            raise ValueError(
                "Input exceeds configured context length."
            )

        # H^(0) = E[X]
        hidden_state = self.embedding_dropout(
            self.token_embedding(token_ids)
        )

        diagnostics = []

        for block in self.blocks:
            if return_diagnostics:
                hidden_state, block_diagnostics = block(
                    hidden_state,
                    forced_route=forced_route,
                    return_diagnostics=True,
                )
                diagnostics.append(block_diagnostics)
            else:
                hidden_state = block(
                    hidden_state,
                    forced_route=forced_route,
                )

        final_state = self.final_norm(hidden_state)

        # Z = H* W_vocab^T
        logits = self.lm_head(final_state)

        loss = None

        if targets is not None:
            loss = F.cross_entropy(
                logits.reshape(
                    -1,
                    self.config.vocab_size,
                ),
                targets.reshape(-1),
            )

        if return_diagnostics:
            return logits, loss, diagnostics

        return logits, loss


def build_model(config):
    """
    Create either a standard Transformer or VBCT by changing
    only config.model_type.
    """
    return DecoderLanguageModel(config)

from dataclasses import dataclass


@dataclass
class VBCTConfig:
    # Set after loading the dataset.
    vocab_size: int = 65

    # Data.
    batch_size: int = 16
    context_length: int = 128

    # Shared Transformer dimensions.
    d_model: int = 256
    n_heads: int = 4
    n_layers: int = 4
    d_ff: int = 768

    # VBCT branch bottlenecks.
    d_critic: int = 64
    d_corrector: int = 128
    d_gate: int = 64

    dropout: float = 0.1
    eps: float = 1e-6

    # Routing.
    routing_temperature: float = 1.5
    minimum_routing_temperature: float = 0.5

    accept_prior: float = 0.60
    correct_prior: float = 0.20
    skip_prior: float = 0.20

    # "vbct" or "baseline".
    model_type: str = "vbct"

    # Optimisation.
    learning_rate: float = 3e-4
    weight_decay: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.95
    gradient_clip: float = 1.0

    max_steps: int = 3000
    warmup_fraction: float = 0.03
    eval_interval: int = 250
    eval_batches: int = 30

    seed: int = 42

    def validate(self):
        if self.d_model % self.n_heads != 0:
            raise ValueError(
                "d_model must be divisible by n_heads."
            )

        if (self.d_model // self.n_heads) % 2 != 0:
            raise ValueError(
                "Attention head width must be even for RoPE."
            )

        route_sum = (
            self.accept_prior
            + self.correct_prior
            + self.skip_prior
        )

        if abs(route_sum - 1.0) > 1e-8:
            raise ValueError(
                "Route priors must sum to 1."
            )

        for name, value in {
            "accept_prior": self.accept_prior,
            "correct_prior": self.correct_prior,
            "skip_prior": self.skip_prior,
        }.items():
            if value <= 0:
                raise ValueError(f"{name} must be positive.")

        if self.routing_temperature <= 0:
            raise ValueError(
                "routing_temperature must be positive."
            )

        if self.minimum_routing_temperature <= 0:
            raise ValueError(
                "minimum_routing_temperature must be positive."
            )

        if self.model_type not in {"vbct", "baseline"}:
            raise ValueError(
                "model_type must be 'vbct' or 'baseline'."
            )

        return self

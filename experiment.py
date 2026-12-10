import math
import os
import random
import urllib.request

import torch
import torch.nn.functional as F


DATA_URL = (
    "https://raw.githubusercontent.com/karpathy/"
    "char-rnn/master/data/tinyshakespeare/input.txt"
)


def set_seed(seed):
    random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_tiny_shakespeare(
    path="tinyshakespeare.txt",
):
    if not os.path.exists(path):
        urllib.request.urlretrieve(
            DATA_URL,
            path,
        )

    with open(
        path,
        "r",
        encoding="utf-8",
    ) as file:
        text = file.read()

    characters = sorted(set(text))

    char_to_id = {
        character: index
        for index, character in enumerate(characters)
    }

    id_to_char = {
        index: character
        for index, character in enumerate(characters)
    }

    def encode(string):
        return [
            char_to_id[character]
            for character in string
        ]

    def decode(token_ids):
        return "".join(
            id_to_char[int(token_id)]
            for token_id in token_ids
        )

    data = torch.tensor(
        encode(text),
        dtype=torch.long,
    )

    split_index = int(0.9 * len(data))

    return {
        "text": text,
        "characters": characters,
        "vocab_size": len(characters),
        "encode": encode,
        "decode": decode,
        "train_data": data[:split_index],
        "validation_data": data[split_index:],
    }


def get_batch(
    source,
    batch_size,
    context_length,
    device,
):
    starts = torch.randint(
        low=0,
        high=len(source) - context_length - 1,
        size=(batch_size,),
    )

    inputs = torch.stack(
        [
            source[
                start:start + context_length
            ]
            for start in starts
        ]
    )

    targets = torch.stack(
        [
            source[
                start + 1:
                start + context_length + 1
            ]
            for start in starts
        ]
    )

    return (
        inputs.to(device),
        targets.to(device),
    )


def count_parameters(model):
    return sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )


def temperature_schedule(
    step,
    total_steps,
    start,
    minimum,
):
    progress = step / max(
        total_steps - 1,
        1,
    )

    return max(
        minimum,
        start
        * (minimum / start) ** progress,
    )


def learning_rate_schedule(
    step,
    total_steps,
    peak_learning_rate,
    warmup_fraction,
):
    warmup_steps = max(
        1,
        int(total_steps * warmup_fraction),
    )

    if step < warmup_steps:
        return (
            peak_learning_rate
            * (step + 1)
            / warmup_steps
        )

    decay_progress = (
        (step - warmup_steps)
        / max(total_steps - warmup_steps, 1)
    )

    cosine_multiplier = 0.5 * (
        1.0
        + math.cos(
            math.pi * decay_progress
        )
    )

    return peak_learning_rate * cosine_multiplier


@torch.no_grad()
def evaluate(
    model,
    dataset,
    config,
    device,
    batches=None,
):
    model.eval()

    if batches is None:
        batches = config.eval_batches

    results = {}

    for split_name, source in {
        "train": dataset["train_data"],
        "validation": dataset[
            "validation_data"
        ],
    }.items():
        losses = []
        route_batches = []
        cosine_batches = []

        for _ in range(batches):
            inputs, targets = get_batch(
                source,
                config.batch_size,
                config.context_length,
                device,
            )

            logits, loss, diagnostics = model(
                inputs,
                targets=targets,
                return_diagnostics=True,
            )

            del logits
            losses.append(loss.item())

            if config.model_type == "vbct":
                layer_routes = []
                layer_cosines = []

                for item in diagnostics:
                    layer_routes.append(
                        item.route_probabilities.mean(
                            dim=(0, 1)
                        ).cpu()
                    )

                    layer_cosines.append(
                        item
                        .proposal_correction_cosine
                        .mean()
                        .cpu()
                    )

                route_batches.append(
                    torch.stack(layer_routes)
                )
                cosine_batches.append(
                    torch.stack(layer_cosines)
                )

        split_result = {
            "loss": sum(losses) / len(losses)
        }

        if config.model_type == "vbct":
            split_result["routes"] = (
                torch.stack(route_batches).mean(0)
            )
            split_result["cosines"] = (
                torch.stack(cosine_batches).mean(0)
            )

        results[split_name] = split_result

    model.train()
    return results


def run_tests(
    model,
    dataset,
    config,
    device,
):
    print("Running implementation tests...")

    inputs, targets = get_batch(
        dataset["train_data"],
        batch_size=2,
        context_length=min(
            16,
            config.context_length,
        ),
        device=device,
    )

    model.eval()

    with torch.no_grad():
        logits, loss, diagnostics = model(
            inputs,
            targets=targets,
            return_diagnostics=True,
        )

    expected_shape = (
        inputs.size(0),
        inputs.size(1),
        config.vocab_size,
    )

    assert logits.shape == expected_shape
    assert torch.isfinite(logits).all()
    assert torch.isfinite(loss)

    # Full-model causal test.
    causal_inputs_a = inputs.clone()
    causal_inputs_b = inputs.clone()

    midpoint = inputs.size(1) // 2

    causal_inputs_b[:, midpoint:] = torch.randint(
        low=0,
        high=config.vocab_size,
        size=causal_inputs_b[:, midpoint:].shape,
        device=device,
    )

    with torch.no_grad():
        logits_a, _ = model(causal_inputs_a)
        logits_b, _ = model(causal_inputs_b)

    assert torch.allclose(
        logits_a[:, :midpoint],
        logits_b[:, :midpoint],
        atol=1e-5,
        rtol=1e-5,
    )

    if config.model_type == "vbct":
        for item in diagnostics:
            gates = item.route_probabilities

            assert torch.allclose(
                gates.sum(dim=-1),
                torch.ones_like(gates[..., 0]),
                atol=1e-6,
            )

            initial_mean = gates.mean(
                dim=(0, 1)
            )

            expected_prior = torch.tensor(
                [
                    config.accept_prior,
                    config.correct_prior,
                    config.skip_prior,
                ],
                device=device,
                dtype=initial_mean.dtype,
            )

            assert torch.allclose(
                initial_mean,
                expected_prior,
                atol=1e-6,
            )

        # Forced skip must preserve hidden states at every
        # VBCT block, though final logits still pass through
        # final normalisation and the output head.
        test_hidden = model.embedding_dropout(
            model.token_embedding(inputs)
        )

        first_block = model.blocks[0]

        with torch.no_grad():
            skipped = first_block(
                test_hidden,
                forced_route="skip",
            )

            accepted, accepted_info = first_block(
                test_hidden,
                forced_route="accept",
                return_diagnostics=True,
            )

            corrected, corrected_info = first_block(
                test_hidden,
                forced_route="correct",
                return_diagnostics=True,
            )

        assert torch.allclose(
            skipped,
            test_hidden,
            atol=1e-6,
        )

        assert torch.allclose(
            accepted,
            test_hidden
            + first_block.gamma
            * accepted_info.proposal,
            atol=1e-6,
        )

        assert torch.allclose(
            corrected,
            test_hidden
            + first_block.gamma
            * corrected_info.correction,
            atol=1e-6,
        )

    # Gradient test.
    model.train()
    model.zero_grad(set_to_none=True)

    _, training_loss = model(
        inputs,
        targets=targets,
    )

    training_loss.backward()

    missing_gradients = []
    nonfinite_gradients = []

    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue

        if parameter.grad is None:
            missing_gradients.append(name)
        elif not torch.isfinite(
            parameter.grad
        ).all():
            nonfinite_gradients.append(name)

    if missing_gradients:
        raise AssertionError(
            "Missing gradients: "
            + ", ".join(missing_gradients)
        )

    if nonfinite_gradients:
        raise AssertionError(
            "Non-finite gradients: "
            + ", ".join(nonfinite_gradients)
        )

    model.zero_grad(set_to_none=True)

    print("All tests passed.")


def train(
    model,
    dataset,
    config,
    device,
    checkpoint_path="best_model.pt",
):
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.learning_rate,
        betas=(
            config.beta1,
            config.beta2,
        ),
        weight_decay=config.weight_decay,
    )

    best_validation_loss = float("inf")
    history = []

    model.train()

    for step in range(config.max_steps + 1):
        if (
            step % config.eval_interval == 0
            or step == config.max_steps
        ):
            metrics = evaluate(
                model,
                dataset,
                config,
                device,
            )

            train_loss = metrics["train"]["loss"]
            validation_loss = metrics[
                "validation"
            ]["loss"]

            print(
                f"step={step:5d} "
                f"train={train_loss:.4f} "
                f"validation={validation_loss:.4f}"
            )

            if config.model_type == "vbct":
                routes = metrics[
                    "validation"
                ]["routes"]

                cosines = metrics[
                    "validation"
                ]["cosines"]

                for layer_index in range(
                    config.n_layers
                ):
                    accept, correct, skip = (
                        routes[layer_index].tolist()
                    )

                    collapsed = max(
                        accept,
                        correct,
                        skip,
                    ) > 0.95

                    print(
                        f"  layer={layer_index} "
                        f"A={accept:.3f} "
                        f"C={correct:.3f} "
                        f"S={skip:.3f} "
                        f"cos(P,R)="
                        f"{cosines[layer_index]:.3f} "
                        f"collapsed={collapsed}"
                    )

            history.append(
                {
                    "step": step,
                    "train_loss": train_loss,
                    "validation_loss":
                        validation_loss,
                }
            )

            if validation_loss < best_validation_loss:
                best_validation_loss = validation_loss

                torch.save(
                    {
                        "model_state_dict":
                            model.state_dict(),
                        "optimizer_state_dict":
                            optimizer.state_dict(),
                        "step": step,
                        "validation_loss":
                            validation_loss,
                    },
                    checkpoint_path,
                )

                print("  checkpoint saved")

        if step == config.max_steps:
            break

        if config.model_type == "vbct":
            route_temperature = (
                temperature_schedule(
                    step,
                    config.max_steps,
                    config.routing_temperature,
                    config
                    .minimum_routing_temperature,
                )
            )

            model.set_routing_temperature(
                route_temperature
            )

        current_learning_rate = (
            learning_rate_schedule(
                step,
                config.max_steps,
                config.learning_rate,
                config.warmup_fraction,
            )
        )

        for group in optimizer.param_groups:
            group["lr"] = current_learning_rate

        inputs, targets = get_batch(
            dataset["train_data"],
            config.batch_size,
            config.context_length,
            device,
        )

        optimizer.zero_grad(set_to_none=True)

        _, language_model_loss = model(
            inputs,
            targets=targets,
        )

        # Initial experiment:
        # L_total = L_LM
        language_model_loss.backward()

        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            config.gradient_clip,
        )

        optimizer.step()

    return history


@torch.no_grad()
def generate(
    model,
    prompt,
    encode,
    decode,
    config,
    device,
    max_new_tokens=300,
    sampling_temperature=0.8,
    top_k=20,
):
    model.eval()

    token_ids = torch.tensor(
        [encode(prompt)],
        dtype=torch.long,
        device=device,
    )

    for _ in range(max_new_tokens):
        context = token_ids[
            :, -config.context_length:
        ]

        logits, _ = model(context)

        next_logits = (
            logits[:, -1, :]
            / sampling_temperature
        )

        if top_k is not None:
            k = min(
                top_k,
                next_logits.size(-1),
            )

            values, _ = torch.topk(
                next_logits,
                k,
            )

            threshold = values[:, -1:]

            next_logits = next_logits.masked_fill(
                next_logits < threshold,
                float("-inf"),
            )

        probabilities = F.softmax(
            next_logits,
            dim=-1,
        )

        next_token = torch.multinomial(
            probabilities,
            num_samples=1,
        )

        token_ids = torch.cat(
            [token_ids, next_token],
            dim=1,
        )

    return decode(
        token_ids[0].cpu().tolist()
    )

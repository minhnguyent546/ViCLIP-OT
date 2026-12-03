#!/usr/bin/env python

import argparse
import copy
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as Fun

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import viclip_ot.losses as losses  # noqa: E402
from viclip_ot.opts import add_training_opts  # noqa: E402


def _assert_finite_nonzero(gradient: torch.Tensor | None, name: str) -> None:
    assert gradient is not None, f"Missing gradient for {name}."
    assert torch.isfinite(gradient).all(), f"Non-finite gradient for {name}."
    assert torch.count_nonzero(gradient) > 0, f"Zero gradient for {name}."


def _test_direct_graph_kl_formulas_and_gradients() -> None:
    for direction in ("student_to_graph", "graph_to_student"):
        for sim_matrix_temperature in (None, 0.05):
            torch.manual_seed(42)
            image_features = Fun.normalize(torch.randn(4, 5), dim=1).requires_grad_()
            text_features = Fun.normalize(torch.randn(4, 5), dim=1).requires_grad_()
            raw_logit_scale = torch.tensor(0.3, requires_grad=True)
            logit_scale = raw_logit_scale.exp()
            sim_matrix = torch.randn(4, 4)

            loss_dict = losses.DirectGraphKLLoss(
                direction=direction,
                sim_matrix_temperature=sim_matrix_temperature,
            )(
                image_features=image_features,
                text_features=text_features,
                logit_scale=logit_scale,
                sim_matrix=sim_matrix,
                reduction="mean",
                output_dict=True,
            )

            student_logits = logit_scale * (image_features @ text_features.T)
            graph_scale = (
                1.0 / sim_matrix_temperature
                if sim_matrix_temperature is not None
                else logit_scale.detach()
            )
            graph_logits = graph_scale * sim_matrix

            if direction == "student_to_graph":
                expected_i2t = (
                    0.5
                    * torch.distributions.kl_divergence(
                        torch.distributions.Categorical(logits=student_logits),
                        torch.distributions.Categorical(logits=graph_logits),
                    ).mean()
                )
                expected_t2i = (
                    0.5
                    * torch.distributions.kl_divergence(
                        torch.distributions.Categorical(logits=student_logits.T),
                        torch.distributions.Categorical(logits=graph_logits),
                    ).mean()
                )
            else:
                expected_i2t = (
                    0.5
                    * torch.distributions.kl_divergence(
                        torch.distributions.Categorical(logits=graph_logits),
                        torch.distributions.Categorical(logits=student_logits),
                    ).mean()
                )
                expected_t2i = (
                    0.5
                    * torch.distributions.kl_divergence(
                        torch.distributions.Categorical(logits=graph_logits),
                        torch.distributions.Categorical(logits=student_logits.T),
                    ).mean()
                )

            torch.testing.assert_close(loss_dict["loss_i2t"], expected_i2t)
            torch.testing.assert_close(loss_dict["loss_t2i"], expected_t2i)

            loss = loss_dict["loss_i2t"] + loss_dict["loss_t2i"]
            assert torch.isfinite(loss), f"Direct graph KL loss is not finite for {direction}."
            expected_logit_scale_grad = torch.autograd.grad(
                expected_i2t + expected_t2i,
                raw_logit_scale,
                retain_graph=True,
            )[0]
            loss.backward()
            _assert_finite_nonzero(image_features.grad, f"{direction} image features")
            _assert_finite_nonzero(text_features.grad, f"{direction} text features")
            _assert_finite_nonzero(raw_logit_scale.grad, f"{direction} logit scale")
            assert raw_logit_scale.grad is not None
            torch.testing.assert_close(
                raw_logit_scale.grad,
                expected_logit_scale_grad,
                msg=(
                    f"logit_scale gradient leaked into graph target for {direction} "
                    f"(sim_matrix_temperature={sim_matrix_temperature})."
                ),
            )


def _test_invalid_sim_matrix_temperature_raises() -> None:
    for invalid_temperature in (0.0, -0.05):
        try:
            losses.DirectGraphKLLoss(sim_matrix_temperature=invalid_temperature)
        except ValueError:
            pass
        else:
            raise AssertionError(
                f"Expected ValueError for sim_matrix_temperature={invalid_temperature}."
            )


def _test_extreme_logits_are_finite() -> None:
    image_features = torch.eye(3, requires_grad=True)
    text_features = torch.tensor(
        [[-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        requires_grad=True,
    )
    raw_logit_scale = torch.tensor(4.6051702, requires_grad=True)
    sim_matrix = torch.tensor([[1.0, 0.0, -1.0], [-1.0, 1.0, 0.0], [0.0, -1.0, 1.0]])

    for direction in ("student_to_graph", "graph_to_student"):
        loss = losses.DirectGraphKLLoss(direction=direction)(
            image_features=image_features,
            text_features=text_features,
            logit_scale=raw_logit_scale.exp(),
            sim_matrix=sim_matrix,
        )
        assert isinstance(loss, torch.Tensor)
        assert torch.isfinite(loss), f"Extreme-logit loss is not finite for {direction}."
        gradients = torch.autograd.grad(
            loss,
            (image_features, text_features, raw_logit_scale),
            retain_graph=True,
        )
        for gradient in gradients:
            assert torch.isfinite(gradient).all(), (
                f"Extreme-logit gradient is not finite for {direction}."
            )


def _test_direction_option() -> None:
    parser = argparse.ArgumentParser()
    add_training_opts(parser)

    default_args = parser.parse_args([])
    assert default_args.direct_graph_kl_loss_direction == "graph_to_student"

    student_to_graph_args = parser.parse_args(
        ["--direct_graph_kl_loss_direction", "student_to_graph"]
    )
    assert student_to_graph_args.direct_graph_kl_loss_direction == "student_to_graph"


def _test_losses_do_not_call_sinkhorn() -> None:
    def fail_sinkhorn(*args, **kwargs):
        raise AssertionError("Direct graph KL losses must not call Sinkhorn.")

    original_sinkhorn = losses.ot.sinkhorn
    original_sinkhorn_unbalanced = losses.ot.sinkhorn_unbalanced
    losses.ot.sinkhorn = fail_sinkhorn
    losses.ot.sinkhorn_unbalanced = fail_sinkhorn
    try:
        torch.manual_seed(7)
        image_features = Fun.normalize(torch.randn(4, 5), dim=1)
        text_features = Fun.normalize(torch.randn(4, 5), dim=1)
        logit_scale = torch.tensor(2.0)
        logit_bias = torch.tensor(-1.0)
        image_ids = torch.tensor([0, 0, 1, 1])
        sim_matrix = torch.randn(4, 4)

        for direction in ("student_to_graph", "graph_to_student"):
            criteria = (
                losses.DirectGraphKLLoss(direction=direction),
                losses.HybridClipDirectGraphKLLoss(direct_graph_kl_loss_direction=direction),
                losses.HybridSigLipDirectGraphKLLoss(direct_graph_kl_loss_direction=direction),
            )
            for criterion in criteria:
                loss = criterion(
                    image_features=image_features,
                    text_features=text_features,
                    logit_scale=logit_scale,
                    logit_bias=logit_bias,
                    image_ids=image_ids,
                    sim_matrix=sim_matrix,
                )
                assert isinstance(loss, torch.Tensor)
                assert torch.isfinite(loss), (
                    f"Non-finite {direction} loss from {type(criterion).__name__}."
                )
    finally:
        losses.ot.sinkhorn = original_sinkhorn
        losses.ot.sinkhorn_unbalanced = original_sinkhorn_unbalanced


class _TinyDualEncoder(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.image_encoder = nn.Linear(3, 4)
        self.text_encoder = nn.Linear(3, 4)
        self.logit_scale = nn.Parameter(torch.tensor(0.2))
        self.logit_bias = nn.Parameter(torch.tensor(-0.1))

    def forward(
        self,
        image_inputs: torch.Tensor,
        text_inputs: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        return {
            "image_features": Fun.normalize(self.image_encoder(image_inputs), dim=1),
            "text_features": Fun.normalize(self.text_encoder(text_inputs), dim=1),
            "logit_scale": self.logit_scale.exp(),
            "logit_bias": self.logit_bias,
        }


def _get_full_batch_gradients(
    model: _TinyDualEncoder,
    criterion: nn.Module,
    image_inputs: torch.Tensor,
    text_inputs: torch.Tensor,
    image_ids: torch.Tensor,
    sim_matrix: torch.Tensor,
) -> dict[str, torch.Tensor]:
    loss_dict = criterion(
        **model(image_inputs, text_inputs),
        image_ids=image_ids,
        sim_matrix=sim_matrix,
        reduction="sum",
        output_dict=True,
    )
    loss = sum(loss_dict.values()) / image_inputs.shape[0]
    assert isinstance(loss, torch.Tensor)
    loss.backward()
    return {
        name: parameter.grad.detach().clone()
        for name, parameter in model.named_parameters()
        if parameter.grad is not None
    }


def _get_grad_cache_gradients(
    model: _TinyDualEncoder,
    criterion: nn.Module,
    image_inputs: torch.Tensor,
    text_inputs: torch.Tensor,
    image_ids: torch.Tensor,
    sim_matrix: torch.Tensor,
) -> dict[str, torch.Tensor]:
    image_microbatches = image_inputs.chunk(2)
    text_microbatches = text_inputs.chunk(2)
    with torch.no_grad():
        cached_outputs = [
            model(image_microbatch, text_microbatch)
            for image_microbatch, text_microbatch in zip(
                image_microbatches,
                text_microbatches,
                strict=True,
            )
        ]

    image_features = (
        torch.cat([outputs["image_features"] for outputs in cached_outputs])
        .detach()
        .requires_grad_()
    )
    text_features = (
        torch.cat([outputs["text_features"] for outputs in cached_outputs])
        .detach()
        .requires_grad_()
    )
    loss_dict = criterion(
        image_features=image_features,
        text_features=text_features,
        logit_scale=model.logit_scale.exp(),
        logit_bias=model.logit_bias,
        image_ids=image_ids,
        sim_matrix=sim_matrix,
        reduction="sum",
        output_dict=True,
    )
    loss = sum(loss_dict.values()) / image_inputs.shape[0]
    assert isinstance(loss, torch.Tensor)
    loss.backward()
    assert image_features.grad is not None
    assert text_features.grad is not None

    for image_microbatch, text_microbatch, image_gradient, text_gradient in zip(
        image_microbatches,
        text_microbatches,
        image_features.grad.chunk(2),
        text_features.grad.chunk(2),
        strict=True,
    ):
        outputs = model(image_microbatch, text_microbatch)
        surrogate = torch.dot(
            outputs["image_features"].flatten(),
            image_gradient.flatten(),
        ) + torch.dot(
            outputs["text_features"].flatten(),
            text_gradient.flatten(),
        )
        surrogate.backward()

    return {
        name: parameter.grad.detach().clone()
        for name, parameter in model.named_parameters()
        if parameter.grad is not None
    }


def _test_grad_cache_matches_full_batch() -> None:
    torch.manual_seed(19)
    base_model = _TinyDualEncoder()
    image_inputs = torch.randn(4, 3)
    text_inputs = torch.randn(4, 3)
    image_ids = torch.tensor([0, 0, 1, 1])
    sim_matrix = torch.randn(4, 4)

    for direction in ("student_to_graph", "graph_to_student"):
        for sim_matrix_temperature in (None, 0.05):
            criteria = (
                losses.DirectGraphKLLoss(
                    direction=direction,
                    sim_matrix_temperature=sim_matrix_temperature,
                ),
                losses.HybridClipDirectGraphKLLoss(
                    direct_graph_kl_loss_direction=direction,
                    sim_matrix_temperature=sim_matrix_temperature,
                ),
                losses.HybridSigLipDirectGraphKLLoss(
                    direct_graph_kl_loss_direction=direction,
                    sim_matrix_temperature=sim_matrix_temperature,
                ),
            )
            for criterion in criteria:
                expected_gradients = _get_full_batch_gradients(
                    copy.deepcopy(base_model),
                    criterion,
                    image_inputs,
                    text_inputs,
                    image_ids,
                    sim_matrix,
                )
                actual_gradients = _get_grad_cache_gradients(
                    copy.deepcopy(base_model),
                    criterion,
                    image_inputs,
                    text_inputs,
                    image_ids,
                    sim_matrix,
                )
                assert actual_gradients.keys() == expected_gradients.keys()
                for name in expected_gradients:
                    _assert_finite_nonzero(actual_gradients[name], f"{direction} {name}")
                    torch.testing.assert_close(
                        actual_gradients[name],
                        expected_gradients[name],
                        rtol=1e-5,
                        atol=1e-6,
                        msg=(
                            f"GradCache mismatch for {direction} {type(criterion).__name__}.{name} "
                            f"(sim_matrix_temperature={sim_matrix_temperature})."
                        ),
                    )


def _test_smoothed_identity_prior() -> None:
    parser = argparse.ArgumentParser()
    add_training_opts(parser)
    parsed_args = parser.parse_args(
        ["--sim_combine_method", "smoothed_identity", "--smoothed_identity_diag_mass", "0.292"]
    )
    assert parsed_args.sim_combine_method == "smoothed_identity"
    assert parsed_args.smoothed_identity_diag_mass == 0.292

    temperature = 0.05
    diag_mass = 0.292
    for batch_size in (1, 8, 384, 512):
        sim_matrix = losses.build_smoothed_identity_sim_matrix(
            batch_size=batch_size,
            diag_mass=diag_mass,
            sim_matrix_temperature=temperature,
        )
        assert sim_matrix.shape == (batch_size, batch_size)
        probs = ((1.0 / temperature) * sim_matrix).softmax(dim=1)
        if batch_size == 1:
            torch.testing.assert_close(probs, torch.ones((1, 1)))
            continue

        expected_diag = torch.full((batch_size,), diag_mass)
        torch.testing.assert_close(probs.diagonal(), expected_diag, rtol=1e-5, atol=1e-6)
        off_diag_mask = ~torch.eye(batch_size, dtype=torch.bool)
        expected_off_diag = torch.full(
            (batch_size * (batch_size - 1),), (1.0 - diag_mass) / (batch_size - 1)
        )
        torch.testing.assert_close(probs[off_diag_mask], expected_off_diag, rtol=1e-5, atol=1e-6)

    torch.manual_seed(11)
    image_features = Fun.normalize(torch.randn(6, 5), dim=1).requires_grad_()
    text_features = Fun.normalize(torch.randn(6, 5), dim=1).requires_grad_()
    logit_scale = torch.tensor(20.0)
    logit_bias = torch.tensor(-5.0)
    sim_matrix = losses.build_smoothed_identity_sim_matrix(
        batch_size=6,
        diag_mass=diag_mass,
        sim_matrix_temperature=temperature,
    )
    for criterion in (
        losses.HybridSigLipDirectGraphKLLoss(
            direct_graph_kl_loss_direction="graph_to_student",
            sim_matrix_temperature=temperature,
        ),
        losses.HybridSigLipTPLoss(
            sinkhorn_solver="sinkhorn_unbalanced",
            sim_matrix_temperature=temperature,
        ),
    ):
        loss = criterion(
            image_features=image_features,
            text_features=text_features,
            logit_scale=logit_scale,
            logit_bias=logit_bias,
            sim_matrix=sim_matrix,
        )
        assert isinstance(loss, torch.Tensor)
        assert torch.isfinite(loss)


def main() -> None:
    _test_direct_graph_kl_formulas_and_gradients()
    _test_invalid_sim_matrix_temperature_raises()
    _test_smoothed_identity_prior()
    _test_extreme_logits_are_finite()
    _test_direction_option()
    _test_losses_do_not_call_sinkhorn()
    _test_grad_cache_matches_full_batch()
    print("Direct graph KL loss and GradCache smoke checks passed.")


if __name__ == "__main__":
    main()

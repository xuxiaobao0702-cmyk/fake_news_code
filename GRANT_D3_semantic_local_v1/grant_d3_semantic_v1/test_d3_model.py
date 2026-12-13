"""CPU invariants and true-D3 migration checks using random tiny Chinese-CLIP.
No network, pretrained checkpoint, or real-dataset accuracy test is involved.
Run: python -m unittest -v test_d3_model
"""
import copy
import io
import unittest
import warnings
from contextlib import redirect_stdout
from unittest.mock import patch

import torch
import torch.nn.functional as F

import d3_reference as reference
from local_evidence import LocalEvidenceHead, centered_mean, window_prior
from model import GRANTSemanticModel, ModelConfig, VARIANTS

torch.set_num_threads(1)

def assert_close(actual, expected, atol=1e-6, rtol=1e-5):
    torch.testing.assert_close(actual, expected, atol=atol, rtol=rtol)


def brute_window_mean(x, grid, window):
    """Independent clipped-index reference, including asymmetric borders."""
    height, width = grid
    radius = window // 2
    cells = []
    for row in range(height):
        for col in range(width):
            indices = [r * width + c
                       for r in range(max(0, row-radius), min(height, row+radius+1))
                       for c in range(max(0, col-radius), min(width, col+radius+1))]
            cells.append(x[:, indices].mean(dim=1))
    return torch.stack(cells, dim=1)


def local_fixture():
    torch.manual_seed(101)
    text = torch.randn(2, 5, 16)
    visual = torch.randn(2, 12, 16)
    q = torch.randn(2, 5, 12).softmax(-1)
    mask = torch.tensor([[1, 1, 1, 1, 0], [1, 1, 1, 0, 0]], dtype=torch.bool)
    head = LocalEvidenceHead(dim=16, hidden=8, out_dim=6,
                             dropout=0.0, match_tau=0.2).eval()
    return head, text, visual, q, mask


class WindowTests(unittest.TestCase):
    def test_window_one_is_exact_identity(self):
        x = torch.randn(2, 12, 7)
        self.assertIs(centered_mean(x, (3, 4), 1), x)
        q = torch.rand(2, 5, 12)
        q /= q.sum(-1, keepdim=True)
        assert_close(window_prior(q, (3, 4), 1), q)

    def test_window_three_matches_clipped_border_reference(self):
        x = torch.arange(2 * 12 * 3, dtype=torch.float64).reshape(2, 12, 3)
        actual = centered_mean(x, (3, 4), 3)
        assert_close(actual, brute_window_mean(x, (3, 4), 3), atol=0, rtol=0)
        assert_close(actual[:, 0], x[:, [0, 1, 4, 5]].mean(1), atol=0, rtol=0)

    def test_window_prior_preserves_batch_and_text_axes(self):
        q = torch.zeros(2, 3, 12, dtype=torch.float64)
        q[0, 0, 0], q[0, 1, 5], q[0, 2, 11] = 1, 1, 1
        q[1, 0, 3], q[1, 1, 6], q[1, 2, 8] = 1, 1, 1
        expected = torch.stack([
            torch.stack([brute_window_mean(q[b, n][None, :, None], (3, 4), 3)
                         .squeeze(0).squeeze(-1) for n in range(3)])
            for b in range(2)])
        expected /= expected.sum(-1, keepdim=True)
        actual = window_prior(q, (3, 4), 3)
        assert_close(actual, expected, atol=1e-12, rtol=1e-12)
        assert_close(actual.sum(-1), torch.ones(2, 3, dtype=torch.float64))
        self.assertFalse(torch.equal(actual[0, 0], actual[1, 0]))

    def test_invalid_grid_or_window_is_rejected(self):
        for grid, window in [((3, 3), 3), ((3, 4), 2), ((3, 4), 0)]:
            with self.subTest(grid=grid, window=window), self.assertRaises(ValueError):
                centered_mean(torch.randn(2, 12, 3), grid, window)


class LocalEvidenceTests(unittest.TestCase):
    def test_padding_values_and_appended_padding_do_not_change_output(self):
        head, text, visual, q, mask = local_fixture()
        baseline, diag = head(text, visual, q, mask, (3, 4), return_diagnostics=True)
        altered = text.clone()
        altered[~mask] = torch.randn_like(altered[~mask]) * 100
        longer_text = torch.cat([altered, torch.randn(2, 3, 16) * 100], 1)
        longer_mask = torch.cat([mask, torch.zeros(2, 3, dtype=torch.bool)], 1)
        longer_q = torch.cat([q, torch.rand(2, 3, 12)], 1)
        actual, longer_diag = head(longer_text, visual, longer_q, longer_mask,
                                   (3, 4), return_diagnostics=True)
        assert_close(actual, baseline)
        assert_close(longer_diag["attention"][:, :5], diag["attention"])
        self.assertTrue((longer_diag["attention"][~longer_mask] == 0).all())
        self.assertTrue((longer_diag["mil_weights"][~longer_mask] == 0).all())

    def test_local_batch_independence(self):
        head, text, visual, q, mask = local_fixture()
        batched, _ = head(text, visual, q, mask, (3, 4))
        singles = [head(text[i:i+1], visual[i:i+1], q[i:i+1], mask[i:i+1],
                        (3, 4))[0] for i in range(2)]
        assert_close(batched, torch.cat(singles))

    def test_no_ot_is_exact_content_soft_attention(self):
        head, text, visual, q, mask = local_fixture()
        actual, diag = head(text, visual, None, mask, (3, 4),
                            use_ot=False, return_diagnostics=True)
        t = head.project_norm(head.project(text))
        regions = brute_window_mean(visual, (3, 4), 3)
        v = head.project_norm(head.project(regions))
        scores = F.normalize(t, dim=-1) @ F.normalize(v, dim=-1).transpose(1, 2)
        expected = (scores / head.match_tau).softmax(-1) * mask[..., None]
        assert_close(diag["attention"], expected)
        assert_close(diag["window_prior"], torch.full_like(expected, 1/12))
        ignored_q, _ = head(text, visual, q * 100, mask, (3, 4), use_ot=False)
        assert_close(actual, ignored_q)

    def test_no_context_equals_a_window_one_head(self):
        head, text, visual, q, mask = local_fixture()
        one = copy.deepcopy(head)
        one.window_size = 1
        actual, diag = head(text, visual, q, mask, (3, 4), use_context=False,
                            return_diagnostics=True)
        expected, reference_diag = one(text, visual, q, mask, (3, 4),
                                       return_diagnostics=True)
        assert_close(actual, expected, atol=0, rtol=0)
        assert_close(diag["window_prior"], reference_diag["window_prior"], atol=0, rtol=0)
        self.assertEqual(diag["window_size"], 1)

    def test_mean_pool_uses_uniform_valid_token_weights(self):
        head, text, visual, q, mask = local_fixture()
        _, diag = head(text, visual, q, mask, (3, 4), use_mil=False,
                       return_diagnostics=True)
        assert_close(diag["mil_weights"], mask.float() / mask.sum(-1, keepdim=True))

    def test_no_compare_removes_only_the_explicit_interaction_channels(self):
        head, text, visual, q, mask = local_fixture()
        captured = []
        hook = head.inference[0].register_forward_pre_hook(
            lambda module, args: captured.append(args[0].detach()))
        try:
            head(text, visual, q, mask, (3, 4), use_compare=False)
        finally:
            hook.remove()
        hidden = head.project.out_features
        self.assertGreater(float(captured[0][..., :2*hidden].abs().sum()), 0)
        self.assertTrue((captured[0][..., 2*hidden:] == 0).all())

    def test_probabilities_normalize_only_on_valid_text(self):
        head, text, visual, q, mask = local_fixture()
        _, diag = head(text, visual, q, mask, (3, 4), return_diagnostics=True)
        assert_close(diag["attention"].sum(-1), mask.float())
        assert_close(diag["mil_weights"].sum(-1), torch.ones(2))
        assert_close(diag["window_prior"].sum(-1)[mask], torch.ones(mask.sum()))

    def test_local_loss_reaches_q_projection_and_mil(self):
        head, text, visual, q, mask = local_fixture()
        q.requires_grad_()
        out, _ = head(text, visual, q, mask, (3, 4))
        probe = torch.arange(out.numel(), dtype=out.dtype).reshape_as(out) / out.numel()
        (out * probe).sum().backward()
        for name, gradient in [("q", q.grad), ("project", head.project.weight.grad),
                               ("mil", head.mil_w.weight.grad)]:
            with self.subTest(parameter=name):
                self.assertIsNotNone(gradient)
                self.assertTrue(torch.isfinite(gradient).all())
                self.assertGreater(float(gradient.abs().sum()), 1e-10)

    def test_local_output_depends_on_visual_content(self):
        head, text, visual, q, mask = local_fixture()
        baseline, _ = head(text, visual, q, mask, (3, 4))
        changed, _ = head(text, visual + torch.randn_like(visual), q, mask, (3, 4))
        self.assertGreater(float((baseline-changed).abs().max()), 1e-4)


def tiny_clip():
    from transformers import (ChineseCLIPConfig, ChineseCLIPModel,
                              ChineseCLIPTextConfig, ChineseCLIPVisionConfig)
    torch.manual_seed(223)
    text = ChineseCLIPTextConfig(
        vocab_size=101, hidden_size=32, intermediate_size=64,
        num_hidden_layers=1, num_attention_heads=4, max_position_embeddings=32,
        hidden_dropout_prob=0.0, attention_probs_dropout_prob=0.0)
    vision = ChineseCLIPVisionConfig(
        hidden_size=32, intermediate_size=64, num_hidden_layers=1,
        num_attention_heads=4, image_size=32, patch_size=8, attention_dropout=0.0)
    return ChineseCLIPModel(ChineseCLIPConfig.from_text_vision_configs(
        text, vision, projection_dim=512))


def tiny_model(variant="main", checkpoint=True, epsilon=.1, legacy_padding=False):
    clip = tiny_clip()
    config = ModelConfig(variant=variant, lora_rank=2, local_dim=16, dropout=0.0,
                         ot_checkpoint=checkpoint, ot_reg=epsilon,
                         legacy_padding=legacy_padding)
    with redirect_stdout(io.StringIO()):
        return GRANTSemanticModel(config, clip=clip).eval()


def tiny_inputs():
    torch.manual_seed(227)
    text = {
        "input_ids": torch.tensor([[1, 5, 7, 9, 2, 0, 0],
                                   [1, 8, 4, 2, 0, 0, 0]]),
        "attention_mask": torch.tensor([[1, 1, 1, 1, 1, 0, 0],
                                        [1, 1, 1, 1, 0, 0, 0]]),
        "token_type_ids": torch.zeros(2, 7, dtype=torch.long)}
    return text, {"pixel_values": torch.randn(2, 3, 32, 32)}


def faithful_loss(output):
    labels = torch.tensor([0, 1], device=output["logits"].device)
    ce = F.cross_entropy(output["logits"], labels, label_smoothing=.1)
    logits_cl = output["global_text"] @ output["global_image"].t() / output["temperature"]
    cl = F.cross_entropy(logits_cl, torch.arange(labels.numel(), device=labels.device))
    return ce + .1 * cl


class D3MigrationTests(unittest.TestCase):
    def test_reference_weights_and_legacy_forward_are_preserved(self):
        original_clip = tiny_clip()
        with patch.object(reference.ChineseCLIPModel, "from_pretrained", return_value=original_clip), \
                redirect_stdout(io.StringIO()):
            original = reference.StableCLIPModel(fusion_mode="tot", lora_rank=2).eval()
        adapted = tiny_model(variant="d3_stats", legacy_padding=True)
        for name, tensor in original.state_dict().items():
            assert_close(adapted.state_dict()[name], tensor, atol=0, rtol=0)
        # Explicitly verify old checkpoints have no incompatible global keys.
        loaded = adapted.load_state_dict(original.state_dict(), strict=False)
        self.assertEqual(loaded.unexpected_keys, [])
        self.assertTrue(all(name.startswith("local_head.") for name in loaded.missing_keys))
        text, images = tiny_inputs()
        for epsilon in (.1, .002):
            with self.subTest(epsilon=epsilon):
                original.ot_reg = adapted.ot_reg = epsilon
                adapted.config.ot_reg = epsilon
                with torch.no_grad(), redirect_stdout(io.StringIO()):
                    expected = original(text, images)
                    actual = adapted(text, images)
                for position, key in enumerate(("logits", "global_text", "global_image", "local")):
                    assert_close(actual[key], expected[position], atol=2e-6, rtol=2e-5)

    def test_double_encoder_calls_are_retained(self):
        model = tiny_model()
        counts = {"text": 0, "vision": 0}
        def increment(name):
            def hook(module, args):
                counts[name] += 1
            return hook
        handles = [model.clip.text_model.register_forward_pre_hook(increment("text")),
                   model.clip.vision_model.register_forward_pre_hook(increment("vision"))]
        try:
            text, images = tiny_inputs()
            with torch.no_grad():
                model(text, images)
        finally:
            for handle in handles:
                handle.remove()
        self.assertEqual(counts, {"text": 2, "vision": 2})

    def test_all_eight_variants_initialization_switches_and_backward(self):
        text, images = tiny_inputs()
        shared_weights = None
        for variant in VARIANTS:
            with self.subTest(variant=variant):
                model = tiny_model(variant=variant)
                if shared_weights is None:
                    shared_weights = model.classifier[0].weight.detach().clone()
                else:
                    assert_close(model.classifier[0].weight, shared_weights, atol=0, rtol=0)
                result = model(text, images, return_diagnostics=True)
                self.assertEqual(result["logits"].shape, (2, 2))
                self.assertEqual(result["local"].shape, (2, 32))
                self.assertIs(result["temperature"], model.temperature)
                self.assertFalse(any(p.requires_grad for p in model.consistency.parameters()))
                faithful_loss(result).backward()
                self.assertIsNotNone(model.temperature.grad)
                self.assertGreater(float(model.temperature.grad.abs()), 1e-10)
                self.assertTrue(torch.isfinite(result["logits"]).all())
                self.assertTrue(torch.isfinite(result["local"]).all())
                diag = result["diagnostics"]
                if variant in ("no_ot", "plain_local", "no_local"):
                    self.assertNotIn("ot_iterations", diag)
                    self.assertFalse(any(p.requires_grad for p in model.ot_kernel.parameters()))
                else:
                    self.assertIn("ot_iterations", diag)
                    gradient = model.ot_kernel.landmarks.grad
                    self.assertIsNotNone(gradient)
                    self.assertTrue(torch.isfinite(gradient).all())
                    self.assertGreater(float(gradient.abs().sum()), 1e-12)
                if variant == "no_local":
                    self.assertTrue((result["local"] == 0).all())
                if variant in ("no_context", "plain_local"):
                    self.assertTrue(all(x["window_size"] == 1 for x in diag["local_samples"]))
                if variant in ("mean_pool", "plain_local"):
                    for item in diag["local_samples"]:
                        weights = item["mil_weights"]
                        assert_close(weights, torch.full_like(weights, 1/weights.size(1)))
                if variant == "no_ot":
                    for item in diag["local_samples"]:
                        assert_close(item["window_prior"],
                                     torch.full_like(item["window_prior"], 1/16))

    def test_main_gradients_at_both_original_and_sharp_ot_regularization(self):
        text, images = tiny_inputs()
        for epsilon in (.1, .002):
            with self.subTest(epsilon=epsilon):
                model = tiny_model(epsilon=epsilon)
                output = model(text, images, return_diagnostics=True)
                faithful_loss(output).backward()
                parameters = {
                    "landmarks": model.ot_kernel.landmarks,
                    "scale": model.ot_kernel.scale,
                    "local_project": model.local_head.project.weight,
                    "mil": model.local_head.mil_w.weight,
                    "temperature": model.temperature,
                    "text_lora": model.clip.text_model.encoder.layer[0].attention.self.query.lora.lora_b,
                    "vision_lora": model.clip.vision_model.encoder.layers[0].self_attn.q_proj.lora.lora_b}
                for name, parameter in parameters.items():
                    with self.subTest(parameter=name):
                        self.assertIsNotNone(parameter.grad)
                        self.assertTrue(torch.isfinite(parameter.grad).all())
                        self.assertGreater(float(parameter.grad.abs().sum()), 1e-12)

    def test_fixed_padding_mode_is_invariant_to_appended_masked_tokens(self):
        model = tiny_model(legacy_padding=False)
        text, images = tiny_inputs()
        longer = {}
        for name, value in text.items():
            extra = (torch.randint(3, 101, (2, 4)) if name == "input_ids"
                     else torch.zeros(2, 4, dtype=value.dtype))
            longer[name] = torch.cat([value, extra], dim=1)
        with torch.no_grad():
            expected, actual = model(text, images), model(longer, images)
        for key in ("logits", "global_text", "global_image", "local"):
            assert_close(actual[key], expected[key], atol=2e-5, rtol=2e-5)

    def test_eval_features_and_logits_are_batch_independent(self):
        model = tiny_model()
        text, images = tiny_inputs()
        with torch.no_grad():
            batch = model(text, images)
            singles = [model({k: v[i:i+1] for k, v in text.items()},
                             {k: v[i:i+1] for k, v in images.items()}) for i in range(2)]
        for key in ("logits", "global_text", "global_image", "local"):
            assert_close(torch.cat([item[key] for item in singles]), batch[key],
                         atol=2e-5, rtol=2e-5)

    def test_checkpoint_preserves_forward_and_all_parameter_gradients(self):
        model = tiny_model(checkpoint=False, epsilon=.002)
        checkpointed = copy.deepcopy(model)
        checkpointed.config.ot_checkpoint = True
        text, images = tiny_inputs()
        expected, actual = model(text, images), checkpointed(text, images)
        assert_close(actual["logits"], expected["logits"], atol=1e-7, rtol=1e-6)
        faithful_loss(expected).backward()
        faithful_loss(actual).backward()
        checked = 0
        for (name, parameter), (other_name, other) in zip(
                model.named_parameters(), checkpointed.named_parameters()):
            self.assertEqual(name, other_name)
            if parameter.grad is None:
                self.assertIsNone(other.grad, name)
            else:
                assert_close(other.grad, parameter.grad, atol=2e-6, rtol=2e-5)
                checked += 1
        self.assertGreater(checked, 20)

    def test_pot_nonconvergence_warns_and_keeps_the_requested_epsilon(self):
        model = tiny_model(epsilon=.002)
        model.config.ot_max_iter = 1
        model.config.ot_tol = 1e-12
        cost = torch.tensor([[0.0, 0.0], [0.0, 1.0]], requires_grad=True)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            plan, diag = model._transport(cost)
        self.assertEqual(model.ot_reg, .002)
        self.assertEqual(diag["ot_unconverged"], 1)
        self.assertTrue(any("did not meet" in str(item.message) for item in caught))
        self.assertTrue(torch.isfinite(plan).all())


if __name__ == "__main__":
    unittest.main(verbosity=2)


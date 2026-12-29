import unittest

import torch
from torch import nn

from extract_attention import decoder_attention
from models.sc_transformer import build_model
from train import build_parser, metrics


class TestSCTransformer(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(123)
        self.args = build_parser().parse_args(
            [
                "--random-backbone",
                "--device",
                "cpu",
                "--hidden-dim",
                "32",
                "--dim-feedforward",
                "64",
                "--nheads",
                "4",
                "--enc-layers",
                "1",
                "--dec-layers",
                "3",
                "--patch-size",
                "16",
                "--num-classes",
                "6",
            ]
        )
        self.model = build_model(self.args).eval()

    def test_shapes_and_weight_sharing(self):
        x = torch.randn(2, 512, 7, 7)
        spatial, channel = self.model.embed(x)
        self.assertEqual(spatial.shape, (2, 32, 49))
        self.assertEqual(channel.shape, (2, 32, 49))
        with torch.no_grad():
            expected = torch.cat(
                [
                    self.model.channel_embed(p).flatten(2)
                    for p in self.model.channel_proj(x).split(16, 1)
                ],
                2,
            )
        torch.testing.assert_close(channel, expected)
        calls = []
        h = self.model.transformer.encoder.register_forward_hook(
            lambda *a: calls.append(a[0])
        )
        prediction = self.model.forward_features(x)
        h.remove()
        self.assertEqual(len(calls), 2)
        self.assertIs(calls[0], calls[1])
        self.assertEqual(prediction.shape, (2, 6))

    def test_decoder_first_matches_archive_last_is_selectable(self):
        features = torch.randn(1, 512, 7, 7)
        with torch.no_grad():
            s, c = self.model.embed(features)
            mask = torch.zeros((1, 49), dtype=torch.bool)
            hs = self.model.transformer(
                s,
                c,
                self.model.position_embedding(s),
                self.model.position_embedding(c),
                mask,
                mask,
                self.model.query_embed.weight,
            )
            self.assertEqual(hs.shape, (3, 1, 1, 32))
            torch.testing.assert_close(
                self.model.forward_features(features), self.model.MLP(hs[0].mean(1))
            )
            self.model.decoder_output = "last"
            torch.testing.assert_close(
                self.model.forward_features(features), self.model.MLP(hs[-1].mean(1))
            )

    def test_backbone_is_frozen_and_backward(self):
        self.model.train()
        pred = self.model(torch.randn(2, 3, 224, 224))
        nn.CrossEntropyLoss()(pred, torch.tensor([0, 1])).backward()
        self.assertTrue(torch.isfinite(pred).all())
        self.assertIsNotNone(self.model.channel_embed.weight.grad)
        self.assertTrue(
            all(
                p.grad is None and not p.requires_grad
                for p in self.model.backbone.parameters()
            )
        )

    def test_attention_maps_normalization(self):
        logits, spatial, channel = decoder_attention(
            self.model, torch.randn(1, 3, 224, 224)
        )
        self.assertEqual(logits.shape, (1, 6))
        self.assertEqual(spatial.shape, (1, 49))
        self.assertEqual(channel.shape, (1, 49))
        torch.testing.assert_close(spatial.sum(1) + channel.sum(1), torch.ones(1))

    def test_ablation_modes(self):
        for mode in ("spatial", "channel"):
            self.args.embedding_mode = mode
            model = build_model(self.args).eval()
            logits, spatial, channel = decoder_attention(
                model, torch.randn(1, 3, 224, 224)
            )
            self.assertEqual(logits.shape, (1, 6))
            self.assertIsNone(channel if mode == "spatial" else spatial)
            weights = spatial if mode == "spatial" else channel
            torch.testing.assert_close(weights.sum(1), torch.ones(1))

    def test_topk(self):
        logits = torch.tensor(
            [[9.0, 8.0, 7.0, 6.0, 5.0, 4.0], [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]]
        )
        expected = torch.tensor([1.0, 2.0])
        torch.testing.assert_close(metrics(logits, torch.tensor([0, 4])), expected)


if __name__ == "__main__":
    unittest.main()

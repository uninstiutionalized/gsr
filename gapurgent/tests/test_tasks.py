"""Exercise the real supervision classes offline with random tiny parameters."""
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import nn
from transformers import Qwen2Config, Qwen2ForCausalLM

from models.auxiliary import PredictionHeads, XVectorTeacher
from models.auxiliary.tasks import SemanticSupervision
from train.train_dewavlm import Trainer


class TestTasks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        qwen = Qwen2ForCausalLM(Qwen2Config(
            vocab_size=37, hidden_size=16, intermediate_size=32, num_hidden_layers=2,
            num_attention_heads=2, num_key_value_heads=1, eos_token_id=36, bos_token_id=36))
        qwen.save_pretrained(cls.tmp.name, safe_serialization=True)
        cls.cfg = dict(weight=1., qwen_path=cls.tmp.name, encoder=dict(
            hidden_size=24, num_layers=2, ffn_hidden_size=48, num_heads=4))

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def setUp(self):
        torch.manual_seed(3)
        self.z = torch.randn(2, 6, 16, requires_grad=True)
        self.info = dict(asr_tokens=[[1, 3, 2], [-100, -100, -100]], asr_lengths=[3, 0],
                         er_tokens=[[0, 0], [3, 5]], er_lengths=[0, 2],
                         feature_lengths=[5, 4])
        self.model = SemanticSupervision(16, self.cfg)

    def test_shared_decoder(self):
        with patch.object(self.model.decoder.model, "forward",
                          wraps=self.model.decoder.model.forward) as call:
            result = self.model(self.z, self.info)
            self.assertEqual(call.call_count, 1)
        self.assertEqual(result["asr_count"], 1)
        self.assertEqual(result["er_count"], 1)
        torch.testing.assert_close(result["supervision"], (result["asr"] + result["er"]) / 2)
        result["supervision"].backward()
        for row, n in enumerate([5, 4]):
            self.assertGreater(self.z.grad[row, :n].norm(), 0)
            self.assertEqual(self.z.grad[row, n:].norm(), 0)
            self.assertGreater(self.model.task_embed.weight.grad[row].norm(), 0)
        self.assertGreater(self.model.decoder.model.layers[0].self_attn.v_proj.weight.grad.norm(), 0)
        self.assertGreater(self.model.encoder.layers[0].attn.v_proj.weight.grad.norm(), 0)

    def test_next_token_targets_and_eos(self):
        # Teacher forcing reference using Qwen's own shifted language-model loss.
        self.model.eval()
        z = self.z[:1]
        ids = torch.tensor([[2, 4]])
        actual = self.model(z, dict(asr_tokens=ids, asr_lengths=[2]))
        enc, _ = self.model.encoder(self.model.in_proj(z))
        prompt = torch.cat([self.model.to_lm(enc), self.model.task_embed.weight[None, :1]], 1)
        tokens = torch.tensor([[2, 4, 36]])
        inputs = torch.cat([prompt, self.model.decoder.get_input_embeddings()(tokens)], 1)
        labels = torch.cat([tokens.new_full((1, prompt.size(1)), -100), tokens], 1)
        expected = self.model.decoder(inputs_embeds=inputs, labels=labels).loss
        torch.testing.assert_close(actual["supervision"], expected)
        self.assertEqual(actual["er_count"], 0)

    def test_skip_and_reject_invalid(self):
        self.assertEqual(self.model(self.z, {})["supervision"], 0)
        for change in ({"emotion_id": [1, 2]}, {"feature_lengths": [7, 4]},
                       {"asr_tokens": [[36, 4, 1], [1, 2, 3]]}, {"asr_lengths": [-1, 0]}):
            with self.assertRaises(ValueError):
                self.model(self.z, {**self.info, **change})

    def test_trainer(self):
        class Teacher(nn.Module):
            weights = {"speaker": .1}
            dims = {"speaker": 192}

            def forward(self, clean):
                return torch.zeros_like(clean), {"speaker": torch.ones(len(clean), 192)}

        t = Trainer.__new__(Trainer)
        t.teacher = Teacher()
        t.heads = PredictionHeads(16, t.teacher, self.cfg)
        t.loss_func, t.gan, t.world_size = nn.MSELoss(), None, 1
        loss, terms = t._objective(self.z, self.z, info=self.info)
        torch.testing.assert_close(loss, terms["layer24"] + terms["supervision"] + .1 * terms["speaker"])
        loss.backward()
        self.assertGreater(t.heads.proj["speaker"][-1].weight.grad.norm(), 0.)
        clone = PredictionHeads(16, t.teacher, self.cfg)
        clone.load_state_dict(t.heads.state_dict(), strict=True)
        self.assertNotIn("layer23", terms)

    def test_xvector(self):
        # Only mock loading. Use the full ECAPA architecture on random inputs.
        with patch("torch.load", return_value={}), patch.object(nn.Module, "load_state_dict"):
            teacher = XVectorTeacher("unused")
        out = teacher(torch.randn(2, 16000))
        self.assertEqual(out.shape, (2, 192))
        self.assertFalse(out.requires_grad)
        self.assertTrue(torch.isfinite(out).all())
        self.assertFalse(any(p.requires_grad for p in teacher.parameters()))

    def test_generator_presets(self):
        from models.auxiliary.holitok import HoliTokWaveDecoder
        with torch.device("meta"):
            # No allocation for the large decoder in CPU tests.
            large = HoliTokWaveDecoder(1024, 1536)
            old = HoliTokWaveDecoder(1024, 512)
        self.assertEqual(large.channels, (1536, 768, 384, 192, 96, 48, 24))
        self.assertEqual(sum(p.numel() for p in large.parameters()), 127824120)
        self.assertEqual(sum(p.numel() for p in old.parameters()), 16311976)


if __name__ == "__main__":
    unittest.main()

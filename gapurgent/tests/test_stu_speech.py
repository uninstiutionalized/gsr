"""Small, download-free tests for optional downstream metrics."""
from pathlib import Path
from unittest import TestCase
from unittest.mock import Mock, patch

import torch

from stu_eval.speech import SpeechMetrics, summarize_speech


class TestSpeechMetrics(TestCase):
    def test_disabled(self):
        self.assertEqual(SpeechMetrics("cpu")(None, None, None, None, "id"), {})
        self.assertEqual(summarize_speech([{}, {}]), {})

    def test_speaker_fbank_and_reference_cache(self):
        speaker = Mock()
        speaker.return_value = torch.tensor([[1., 2.]])
        with patch("torch.jit.load") as load:
            load.return_value.eval.return_value = speaker
            metrics = SpeechMetrics("cpu", speaker=Path("model.ts"))
        x = torch.sin(.02 * torch.arange(16000))
        for clip in [x, x * .7]:
            row = metrics.score(clip, x, None, None, "clip")
            self.assertAlmostEqual(row["speaker_cosine"], 1, places=5)
        self.assertEqual(speaker.call_count, 3)
        feats = speaker.call_args.args[0]
        self.assertEqual(feats.shape, (1, 98, 80))
        self.assertLess(feats.mean(dim=1).abs().max().item(), 1e-5)

    def test_asr_languages(self):
        model = Mock()
        model.transcribe.side_effect = [
            {"text": "one TWO"}, {"text": "\u4f60 \u4eec"}, {"text": ""}]
        with patch("stu_eval.speech._asr", return_value=(model, str.lower)):
            scorer = SpeechMetrics("cpu", whisper=Path("model.pt"))
        x = torch.zeros(16000)
        self.assertEqual(scorer(x, x, "eng", None, "0"), {})
        self.assertEqual(scorer(x, x, "eng", "One two three", "1"),
                         {"wer_edits": 1, "wer_units": 3})
        self.assertEqual(scorer(x, x, "zho", "\u4f60\u597d", "2"),
                         {"cer_edits": 1, "cer_units": 2})
        self.assertEqual(scorer(x, x, "deu", "Hallo", "3"),
                         {"wer_edits": 1, "wer_units": 1})
        self.assertEqual([call.kwargs["language"] for call in model.transcribe.call_args_list],
                         ["en", "zh", "de"])
        self.assertFalse(model.transcribe.call_args.kwargs["fp16"])

    def test_corpus_rates(self):
        rows = [
            {"wer_edits": 2, "wer_units": 3, "speaker_cosine": .5},
            {"wer_edits": 1, "wer_units": 9},
            {"cer_edits": 2, "cer_units": 5, "speaker_cosine": .9},
        ]
        self.assertEqual(summarize_speech(rows),
                         {"wer_pct": 25., "cer_pct": 40., "speaker_cosine": .7})

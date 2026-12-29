"""Optional downstream speech metrics for 16 kHz audio and URGENT transcripts."""
from pathlib import Path
from statistics import fmean

import torch
import torch.nn.functional as F


LANGUAGES = {"eng": "en", "deu": "de", "fra": "fr", "spa": "es", "zho": "zh"}


def _asr(path, device):
    import whisper
    from whisper.normalizers import BasicTextNormalizer

    if not Path(path).is_file():
        raise FileNotFoundError(path)
    return whisper.load_model(str(path), device=device).eval(), BasicTextNormalizer()


def _error_counts(text, hypothesis, language, normalize):
    import editdistance

    chinese = language == "zh"
    metric = "cer" if chinese else "wer"

    def units(s):
        words = normalize(s).split()
        return list("".join(words)) if chinese else words

    ref = units(text)
    if not ref:
        return {}
    return {f"{metric}_edits": editdistance.eval(ref, units(hypothesis)),
            f"{metric}_units": len(ref)}


class SpeechMetrics:
    """Load local scorers once. A UID must always refer to the same clean clip."""

    def __init__(self, device, speaker=None, whisper=None):
        self.device = torch.device(device)
        self.speaker = self.asr = None
        self.refs = {}
        if speaker is not None:
            self.speaker = torch.jit.load(str(speaker), map_location=self.device).eval()
        if whisper is not None:
            self.asr, self.normalize = _asr(whisper, self.device)

    def _speaker_vector(self, wave):
        from torchaudio.compliance.kaldi import fbank

        # WeSpeaker ResNet34 uses PCM-scale, utterance-mean-centered log fbanks.
        x = fbank(wave[None] * 32768, num_mel_bins=80, sample_frequency=16000,
                  frame_length=25, frame_shift=10, window_type="hamming", dither=0.)
        x = x - x.mean(dim=0)
        return self.speaker(x[None].to(self.device)).float().cpu()

    @torch.inference_mode()
    def score(self, audio, reference, language, text, uid):
        result = {}
        if self.speaker is not None and reference is not None:
            if uid not in self.refs:
                self.refs[uid] = self._speaker_vector(reference)
            embedding = self._speaker_vector(audio)
            cosine = F.cosine_similarity(embedding, self.refs[uid], dim=-1)
            if not torch.isfinite(cosine).all():
                raise ValueError(f"{uid}: invalid speaker embedding")
            result["speaker_cosine"] = cosine.item()
        if self.asr is not None and text and language:
            code = LANGUAGES.get(language, language)
            hyp = self.asr.transcribe(
                audio.detach().float().cpu().numpy(), language=code, task="transcribe",
                temperature=0.0, condition_on_previous_text=False, fp16=self.device.type == "cuda",
            )["text"]
            result.update(_error_counts(text, hyp, code, self.normalize))
        return result

    __call__ = score


def summarize_speech(rows):
    """Mean per-utterance speaker cosine and corpus-level error percentages."""
    summary = {}
    similarities = [r["speaker_cosine"] for r in rows if "speaker_cosine" in r]
    if similarities:
        summary["speaker_cosine"] = fmean(similarities)
    for metric in ("wer", "cer"):
        count = sum(r.get(f"{metric}_units", 0) for r in rows)
        if count:
            edits = sum(r.get(f"{metric}_edits", 0) for r in rows)
            summary[f"{metric}_pct"] = 100 * edits / count
    return summary

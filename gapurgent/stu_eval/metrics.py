"""Paired, utterance-level downstream scores and corpus-level error rates."""
from statistics import fmean

import numpy as np

from probes.pairs import log_mel
from .speech import SpeechMetrics, summarize_speech


class DNSMOS:
    """Non-personalized P.835 calibration from Microsoft DNS-Challenge/DNSMOS."""
    def __init__(self, model):
        import onnxruntime as ort
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = opts.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(model), sess_options=opts, providers=["CPUExecutionProvider"])

    def score(self, audio):
        wave = audio.numpy()
        size = 144160  # 9.01 s
        while len(wave) < size:
            wave = np.tile(wave, 2)
        # Match dnsmos_local.py's one-second hop count and per-window calibration.
        hops = int(len(wave) // 16000 - 9.01) + 1
        values = []
        for start in range(0, hops * 16000, 16000):
            frame = wave[None, start:start + size]
            raw = self.session.run(None, {"input_1": frame})[0][0]
            curves = ((-.08397278, 1.22083953, .00524390),
                      (-.13166888, 1.60915514, -.39604546),
                      (-.06766283, 1.11546468, .04602535))
            values.append([float(np.polyval(c, v)) for c, v in zip(curves, raw, strict=True)])
        return dict(zip(("dnsmos_sig", "dnsmos_bak", "dnsmos_ovrl"),
                        np.mean(values, axis=0).tolist(), strict=True))


class Scorer:
    def __init__(self, device, dnsmos=None, speaker=None, whisper=None):
        self.dns = DNSMOS(dnsmos) if dnsmos else None
        self.speech = SpeechMetrics(device, speaker, whisper)

    def score(self, audio, clean, language, text, uid):
        values = {"mel_mae": (log_mel(audio) - log_mel(clean)).abs().mean().item()}
        if self.dns:
            values.update(self.dns.score(audio))
        values.update(self.speech.score(audio, clean, language, text, uid))
        return values


def summarize(rows):
    metrics = summarize_speech(rows)
    for name in ("mel_mae", "dnsmos_sig", "dnsmos_bak", "dnsmos_ovrl"):
        if name in rows[0]:
            metrics[name] = fmean(r[name] for r in rows)
    return metrics


def compare(arms):
    """Keep every system on the identical ordered population, even for word counts."""
    baseline = arms["baseline"]
    if not baseline:
        raise ValueError("No test utterances")

    def pairing(rows):
        return [(r["uid"], r["seed"], r["language"], r["input_sha256"], r["reference_sha256"],
                 r.get("wer_units"), r.get("cer_units"))
                for r in rows]
    target = pairing(baseline)
    if any(pairing(rows) != target for rows in arms.values()):
        raise ValueError("Mismatched test examples, seeds or transcripts")
    scores = {name: summarize(rows) for name, rows in arms.items()}
    base = scores["baseline"]
    delta = {name: {k: values[k] - val for k, val in base.items()}
             for name, values in scores.items() if name != "baseline"}
    return dict(count=len(baseline), scores=scores, delta_vs_baseline=delta)


def markdown(report, smoke):
    lines = ["# StuPASE 固定后端对照", ""]
    if smoke:
        lines += ["短测仅检查运行流程，不能据此评价模型优劣。", ""]
    baseline = report["baseline_name"].replace("|", r"\|")
    lines += [f"基线编码器为 {baseline}。括号内为相对同次运行基线的差值。↑ 越大越好，↓ 越小越好。"
              "WER 和 CER 差值单位为百分点。", ""]
    labels = {"wer_pct": "WER ↓ (%)", "cer_pct": "CER ↓ (%)", "speaker_cosine": "WeSpeaker ↑",
              "dnsmos_sig": "SIG ↑", "dnsmos_bak": "BAK ↑", "dnsmos_ovrl": "OVRL ↑",
              "mel_mae": "Mel MAE ↓"}
    for title, table in [("全部", report), *report["by_language"].items()]:
        metrics = [key for key in labels if key in table["scores"]["baseline"]]
        lines += [f"## {title} · {table['count']} 条", "",
                  "| 系统 | " + " | ".join(labels[k] for k in metrics) + " |",
                  "|---|" + "---:|" * len(metrics)]
        for name, values in table["scores"].items():
            delta = table["delta_vs_baseline"].get(name)
            cells = [f"{values[k]:.3f}" + (f" ({delta[k]:+.3f})" if delta else "") for k in metrics]
            lines.append(f"| {name} | " + " | ".join(cells) + " |")
        lines.append("")
    return "\n".join(lines)

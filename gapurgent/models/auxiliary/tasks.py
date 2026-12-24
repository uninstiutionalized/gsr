"""HoliTok-style training supervision: shared encoder + task-conditioned Qwen."""
import math
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence


def _ids(value, device):
    x = torch.as_tensor(value, device=device)
    if x.is_floating_point() or x.dtype == torch.bool:
        raise ValueError("Expected integer token ids or lengths")
    return x.long()


def frame_lengths(z, info):
    if "feature_lengths" not in info:
        return z.new_full((len(z),), z.size(1), dtype=torch.long)
    n = _ids(info["feature_lengths"], z.device)
    if n.shape != (len(z),) or ((n < 1) | (n > z.size(1))).any():
        raise ValueError("feature_lengths must give a valid frame count per sample")
    return n


class SemanticSupervision(nn.Module):
    """The same LM predicts ASR transcripts and emotion names as text."""
    tasks = ("asr", "er")

    def __init__(self, dim, config):
        super().__init__()
        from holitok.runtime import SuperviseEncoder
        from transformers import Qwen2ForCausalLM

        self.weight = float(config["weight"])
        if not math.isfinite(self.weight) or self.weight <= 0:
            raise ValueError("Invalid supervision weight")
        path = Path(config["qwen_path"])
        if not (path / "model.safetensors").is_file():
            raise FileNotFoundError(f"Missing local Qwen2.5-0.5B model.safetensors at {path}")
        self.decoder = Qwen2ForCausalLM.from_pretrained(
            str(path), local_files_only=True, use_safetensors=True)
        self.decoder.config.use_cache = False
        self.decoder.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False})
        self.eos = self.decoder.config.eos_token_id
        if not isinstance(self.eos, int):
            raise ValueError("Expected a single Qwen EOS token")
        width = self.decoder.config.hidden_size
        enc = dict(config["encoder"])
        self.in_proj = nn.Linear(dim, enc["hidden_size"])
        self.encoder = SuperviseEncoder(dict(enc, type="transformer", causal=True,
                                             learn_speaker_emb=False))
        self.to_lm = nn.Linear(enc["hidden_size"], width)
        self.task_embed = nn.Embedding(len(self.tasks), width)
        nn.init.normal_(self.task_embed.weight, std=0.02)

    def _targets(self, z, info):
        rows = []
        if "emotion_id" in info:
            raise ValueError("ER uses Qwen text tokens er_tokens and er_lengths")
        for task_id, task in enumerate(self.tasks):
            key, size_key = f"{task}_tokens", f"{task}_lengths"
            if key not in info and size_key not in info:
                continue
            if key not in info or size_key not in info:
                raise ValueError(f"Supply both {key} and {size_key}")
            tokens, lengths = _ids(info[key], z.device), _ids(info[size_key], z.device)
            if tokens.ndim != 2 or tokens.size(0) != len(z) or lengths.shape != (len(z),):
                raise ValueError(f"Expected {key} [B,U] and {size_key} [B]")
            for idx, size in enumerate(lengths.tolist()):
                if not 0 <= size <= tokens.size(1):
                    raise ValueError(f"Invalid {size_key}")
                if size:
                    ids = tokens[idx, :size]
                    if ((ids < 0) | (ids >= self.decoder.config.vocab_size) | (ids == self.eos)).any():
                        raise ValueError(f"Invalid {key}: use text token ids without EOS")
                    rows.append((idx, task_id, ids))
        return rows

    def forward(self, z, info):
        rows = self._targets(z, info)
        out = {k: z.new_zeros(()) for name in self.tasks for k in (name, name + "_count")}
        if not rows:
            return dict(out, supervision=z.new_zeros(()))

        # Encode each annotated segment once, even when both tasks are present.
        indices = sorted({i for i, _, _ in rows})
        positions = {i: j for j, i in enumerate(indices)}
        lengths = frame_lengths(z, info)[indices]
        encoded, _ = self.encoder(self.in_proj(z[indices]), x_lens=lengths)
        audio = self.to_lm(encoded)
        sizes = lengths.tolist()
        inputs, labels, owners = [], [], []
        for idx, task, ids in rows:
            pos = positions[idx]
            prefix = audio[pos, :sizes[pos]]
            tag = self.task_embed.weight[task:task+1]
            text = self.decoder.get_input_embeddings()(ids)
            # The task embedding predicts the first token. The last text token
            # predicts EOS. Audio, padding and task labels are never targets.
            inputs.append(torch.cat([prefix, tag, text]))
            labels.append(torch.cat([ids.new_full((len(prefix),), -100), ids, ids.new_tensor([self.eos])]))
            owners.append(task)
        x = pad_sequence(inputs, batch_first=True)
        targets = pad_sequence(labels, batch_first=True, padding_value=-100)
        sizes = targets.new_tensor([len(row) for row in inputs])
        mask = torch.arange(x.size(1), device=x.device)[None] < sizes[:, None]
        hidden = self.decoder.model(inputs_embeds=x, attention_mask=mask, use_cache=False).last_hidden_state
        valid = targets != -100
        # Project only supervised positions into the large Qwen vocabulary.
        logits = self.decoder.lm_head(hidden[valid])
        ce = F.cross_entropy(logits.float(), targets[valid], reduction="none")
        sample_ids = valid.nonzero(as_tuple=True)[0]
        sums = ce.new_zeros(len(rows)).scatter_add(0, sample_ids, ce)
        per_example = sums / valid.sum(1)
        for task_id, task in enumerate(self.tasks):
            group = [j for j, owner in enumerate(owners) if owner == task_id]
            if group:
                out[task] = per_example[group].detach().mean()
                out[task + "_count"] = ce.new_tensor(len(group))
        return dict(out, supervision=per_example.mean())

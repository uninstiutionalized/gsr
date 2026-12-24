"""Create a private two-update training configuration for a GPU smoke test."""
import sys
from pathlib import Path
import yaml

source, destination = map(Path, sys.argv[1:])
cfg = yaml.safe_load(source.read_text())
cfg['runner'].update(total_steps=2, gradient_accumulate_steps=1,
                     save_step=2, log_step=1, eval_step=1000)
expert = cfg['downstream_expert']
data = expert.get('corpus', expert.get('datarc'))
data['num_workers'] = 0
if 'batch_size' in data:
    data['batch_size'] = 2
else:
    data['train_batch_size'] = 2

if source.stem.startswith('asv'):
    root = Path(data['file_path'])
    subset = destination.parent / 'vox'
    (subset/'dev/wav').mkdir(parents=True)
    (subset/'test').symlink_to(root/'test', target_is_directory=True)
    for speaker in sorted((root/'dev/wav').glob('id*'))[:8]:
        for wav in sorted(speaker.glob('*/*.wav'))[:6]:
            link = subset/'dev/wav'/wav.relative_to(root/'dev/wav')
            link.parent.mkdir(parents=True, exist_ok=True)
            link.symlink_to(wav)
    data['file_path'] = str(subset)
destination.write_text(yaml.safe_dump(cfg, sort_keys=False))

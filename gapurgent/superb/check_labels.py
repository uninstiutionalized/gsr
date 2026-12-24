from pathlib import Path
import json
import soundfile as sf
from collections import Counter
root=Path('/hpc_stor03/sjtu_home/yiwei.guo/datasets')
ds=Path(__file__).resolve().parents[2]/'reference/s3prl/s3prl/downstream'
for folder in sorted((ds/'emotion/meta_data').glob('Session*')):
    tr,te=[json.loads((folder/(s+'_meta_data.json')).read_text())['meta_data'] for s in ('train','test')]
    assert not {r['path'] for r in tr}&{r['path'] for r in te}
    assert all(r['path'].startswith(folder.name+'/') for r in te)
    files=[root/'IEMOCAP_full_release'/r['path'] for r in te]
    assert all(f.is_file() for f in files)
    print(folder.name,len(tr),len(te),Counter(r['label'] for r in te),sf.info(files[0]).samplerate)
words=set()
for filename in (ds/'ctc/lexicon').glob('*g2p.txt'):
    words.update(l.split()[0] for l in filename.read_text().splitlines() if l.strip())
for split in ['train-clean-100','dev-clean','test-clean']:
    d=root/'LibriSpeech'/split
    wav={p.stem:p for p in d.glob('*/*/*.flac')}
    trans=[l.split() for f in d.glob('*/*/*.trans.txt') for l in f.read_text().splitlines() if l.strip()]
    missing={w for r in trans for w in r[1:]}-words
    print(split,len(wav),len(trans),'unmatched',len(wav.keys()^{r[0] for r in trans}),'OOV',len(missing),sorted(missing)[:4],sf.info(next(iter(wav.values()))).samplerate)
    assert not missing and wav.keys()=={r[0] for r in trans}

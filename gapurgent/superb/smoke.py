"""Read real S3PRL samples, no optimization or uploads."""
import json, pickle, yaml, torch, torchaudio
from pathlib import Path
from s3prl.downstream.sv_voxceleb1.dataset import SpeakerVerifi_test
from s3prl.downstream.voxceleb1 import dataset as sid
from s3prl.downstream.emotion.dataset import IEMOCAPDataset
from s3prl.downstream.ctc.corpus.libriphone import LibriPhoneDataset
from s3prl.downstream.ctc.text import load_text_encoder

def cfg(name):
    return yaml.safe_load(Path(__file__).with_name(name+'.yaml').read_text())['downstream_expert']

for task in ('asv','asv_cleaned'):
    d=cfg(task)['datarc']
    ds=SpeakerVerifi_test(d['vad_config'],Path(d['file_path'])/'test/wav',d['test_meta_data'])
    print(task,len(ds.pair_table),ds[0][0].shape)
for i in range(1,6):
    d=cfg(f'er{i}')['datarc']
    ds=IEMOCAPDataset(d['root'],Path(d['meta_data'])/f'Session{i}/test_meta_data.json',False)
    print('er',i,len(ds),ds[0][0].shape)
d=cfg('sid')['datarc']
root=Path(d['file_path'])
index={r.split()[0]:str(root/k/'wav'/r.split()[0]) for k in ('dev','test') for r in (root.parent/k/'wav.scp').read_text().splitlines()}
rows=[r.split() for r in Path(d['meta_data']).read_text().splitlines()]
for i,mode in enumerate(('train','dev','test'),1):
    paths=[index[rel] for key,rel in rows if int(key)==i]
    cache=Path(sid.CACHE_PATH)/(mode+'.pkl')
    cache.parent.mkdir(exist_ok=True)
    if not cache.exists():
        cache.with_suffix('.tmp').write_bytes(pickle.dumps(paths))
        cache.with_suffix('.tmp').replace(cache)
    ds=sid.SpeakerClassifiDataset(mode,root,d['meta_data'])
    assert ds.dataset==paths
    print('sid',mode,len(ds),ds[0][0].shape)
d=cfg('pr')
tok=load_text_encoder(**d['text'])
c=d['corpus']
ds=LibriPhoneDataset(c['test'],tok,1,c['path'],c['lexicon'])
p,labels=ds[0]
print('pr',len(ds),torchaudio.load(p)[0].shape,len(labels))

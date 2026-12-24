"""Check the shared d14 data against the installed S3PRL split files."""
from pathlib import Path
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
import soundfile as sf

root=Path('/hpc_stor03/sjtu_home/yiwei.guo/datasets')
ds=Path(__file__).resolve().parents[2]/'reference/s3prl/s3prl/downstream'
vox=root/'VoxCeleb1'
def rows(path):
    return [x.split() for x in path.read_text().splitlines() if x.strip()]

def audit(paths):
    with ThreadPoolExecutor(8) as pool:
        missing=[p for batch in pool.map(check,[paths[i:i+500] for i in range(0,len(paths),500)]) for p in batch]
    print('files',len(paths),'missing',len(missing),missing[:2])
    assert not missing

def check(paths):
    return [p for p in paths if not p.is_file()]

by_id={r[0]:vox/'dev_test_split'/split/'wav'/r[0] for split in ['dev','test'] for r in rows(vox/split/'wav.scp')}
sid=rows(ds/'voxceleb1/veri_test_class.txt')
print('SID',Counter(r[0] for r in sid),len({r[1].split('/')[0] for r in sid}),len(set(r[1] for r in sid)-by_id.keys()))
for f in [ds/'sv_voxceleb1/voxceleb1_test_v2.txt',vox/'vox1-O(cleaned).txt',ds/'sv_voxceleb1/dev_meta_data/dev_meta_data.txt']:
    trials=rows(f)
    names={x for r in trials for x in r[1:]}
    print(f.name,len(trials),len(names),len(names-by_id.keys()))
    assert names<=by_id.keys()
print('SID samples', [sf.info(by_id[next(n for k,n in sid if k==i)]).samplerate for i in '123'])
audit(list(by_id.values()))

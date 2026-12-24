from pathlib import Path
import yaml
out=Path(__file__).resolve().parent
ds=out.parents[1]/'reference/s3prl/s3prl/downstream'
root=Path('/hpc_stor03/sjtu_home/yiwei.guo/datasets')
vox=root/'VoxCeleb1'
for task,sub in [('pr','ctc/libriphone'),('sid','voxceleb1/config'),('asv','sv_voxceleb1/config'),('asv_cleaned','sv_voxceleb1/config')]+[(f'er{i}','emotion/config') for i in range(1,6)]:
    cfg=yaml.safe_load((ds/(sub+'.yaml')).read_text())
    expert=cfg['downstream_expert']
    if task=='pr':
        d=expert['corpus']
        d['path']=str(root/'LibriSpeech')
        d['lexicon']=[str(ds.parent/p) for p in d['lexicon']]
        expert['text']['vocab_file']=str(ds.parent/expert['text']['vocab_file'])
    else:
        d=expert['datarc']
        for k in d:
            if k.endswith('meta_data'):
                d[k]=str(ds.parent/d[k])
        if task.startswith('er'):
            d.update(root=str(root/'IEMOCAP_full_release'),test_fold='fold'+task[-1],pre_load=False)
        else:
            d['file_path']=str(vox/'dev_test_split')
            if task=='asv_cleaned':
                d['test_meta_data']=str(vox/'vox1-O(cleaned).txt')
    d['num_workers']=4
    (out/(task+'.yaml')).write_text(yaml.safe_dump(cfg,sort_keys=False))

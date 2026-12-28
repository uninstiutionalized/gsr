# D14 SUPERB

Run from gapurgent. Audio stays under /hpc_stor03/sjtu_home/yiwei.guo/datasets.
The scripts use ../gap-env, ../reference/s3prl and local WavLM checkpoints.

    bash superb/run.sh check
    bash superb/run.sh pr 0
    bash superb/run.sh sid 0
    bash superb/run.sh asv 0
    bash superb/run.sh asv_cleaned 0
    bash superb/run.sh er1 0

Only check is a read test. Other commands train frozen-upstream probes and
write to ../runs/superb. Argument 2 selects the GPU. Argument 3 can be a
local exported WavLM checkpoint, default ../weights/gap/DeWavLM-Omni.pt.
Use ../weights/WavLM-Large.pt for the baseline. No added noise.

PR derives phoneme sequences from LibriSpeech transcripts with S3PRL G2P lexicons.
SID uses veri_test_class.txt (1 train, 2 dev, 3 test). The SID path cache
is generated from the relative IDs in wav.scp, ignoring obsolete absolute paths.
ASV defaults to S3PRL voxceleb1_test_v2.txt (37720 trials). Report the cleaned
37611 trial protocol separately. First ASV training builds a VAD length cache.
ER uses S3PRL four-class metadata with one held-out session per fold.
The GSR probes use Session 1 only for testing. See [the probe workflow](../probes/README.md).

configure.py regenerates YAML. check.py verifies Vox paths and trial membership.
check_labels.py verifies transcript coverage, lexicon coverage and ER folds.
See ../logs/superb_{check,labels,vox}.log from gapurgent.

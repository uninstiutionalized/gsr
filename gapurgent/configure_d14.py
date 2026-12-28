from pathlib import Path
import yaml

for stage in ("dewavlm", "predictor", "postnet"):
    cfg = yaml.safe_load(Path(f"configs/cfg_train_{stage}.yaml").read_text())
    if stage=="dewavlm":
        for key in ("teacher_config","student_config"):
            cfg[key]["wavlm_ckpt_path"] = "../weights/WavLM-Large.pt"
        cfg["vocoder_config"] = None
    if stage=="postnet":
        cfg["encoder_config"]["wavlm_ckpt_path"] = "../weights/gap/DeWavLM-Omni.pt"
        for k,name in zip(("adapter","decoder","predictor"),("Adapter","Vocoder","Predictor")):
            cfg[k+"_config"] = dict(model_ckpt=f"../weights/gap/{name}.pt")
    fs = cfg["samplerate"]
    policy = "configs/v2_stage1_balanced" + ("_16k" if fs==16000 else "") + ".yaml"
    for smoke in (False, True):
        tag = stage + ("_smoke" if smoke else "")
        for mode in ("train","validation"):
            ds = dict(pipeline="dream", mode=mode, default_fs=fs,
                      policy=policy, manifest=f"../data/{mode}.tsv",
                      wav_len=1 if smoke else 4,
                      num_per_epoch=(2 if mode=="train" else 1) if smoke else (40000 if mode=="train" else 1000))
            if smoke and mode == "train":
                ds["sources"] = ["ears","libritts","dns_read_speech"]
            cfg[mode+"_dataset"] = ds
            batch = 20 if stage == "dewavlm" and mode == "train" and not smoke else 1
            cfg[mode+"_dataloader"] = dict(batch_size=batch,num_workers=0 if smoke else 4,
                                          pin_memory=True,drop_last=True)
        cfg["trainer"].update(resume=False,exp_path="../runs/"+tag)
        if smoke:
            cfg["trainer"]["epochs"] = 1
            cfg["trainer"].pop("global_batch_size", None)
        elif stage == "dewavlm":
            cfg["trainer"]["global_batch_size"] = 80
        Path(f"configs/d14_{tag}.yaml").write_text(yaml.safe_dump(cfg,sort_keys=False))
        if not smoke:
            import copy
            native = copy.deepcopy(cfg)
            for split in ("train", "validation"):
                native[split+"_dataset"]["pipeline"] = "urgent"
                del native[split+"_dataset"]["policy"]
            native["trainer"]["exp_path"] += "_urgent"
            Path(f"configs/d14_{stage}_full_urgent.yaml").write_text(yaml.safe_dump(native,sort_keys=False))

One YAML per run, named `<experiment>_<teacher>_<student>_<variant>.yaml` (for example `E2_kd_bert-base_minilm-l6.yaml`).
Required keys: experiment, models, data, seed, training, pruning, eval, hardware_tag. Configs are written before the run and never edited afterwards; a change means a new file.

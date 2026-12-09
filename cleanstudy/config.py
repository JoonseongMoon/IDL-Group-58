"""Run presets. "protocol" is the candidate tuning budget in doc 16 section 14 (A7), used for the runtime
benchmark and the confirmatory run. "dev_fast" is the development pool configuration for the midterm. It keeps
the protocol's settings grid and stopping rule but uses one seed and three control repetitions, and adds the
exploratory W2a arm. "smoke" is a tiny configuration for checking the code. Neither dev_fast nor smoke is
confirmatory."""
import copy
import json

CLASSES = ["cooler", "no change", "warmer"]
FIVE = ["ta", "rh", "vel", "clo", "met"]
EXPECTED_SHA256 = {
    "db_measurements_v2.1.0.csv.gz": "9722be588ec3e779de21679513711e2d980138359a1b44bb9775e9499bc68380",
    "db_metadata.csv": "af6770a2b469f079cd172bd6632d1ae726a3a663515126816ff6d2d8f51bfc10",
}
REPO_COMMIT = "c527d6115ebadb4725a4e1406b2439a7a1ffd214"
EXPECTED_PRIMARY = {"rows": 83747, "sources": 45, "F": 16, "P": 16, "S": 13}

PROTOCOL = {
    "seed": 20261018,
    "inner_folds_run": 5,              # 5, or 3 if the runtime gate requires it (folds 1 to 3)
    "inner_group_scheme": "v2",        # F, P, S x cooling label (doc 16 A10). v1 reproduces the 18 October smoke run
    "course_rules": ["R0", "R6", "R5", "N2"],
    "retention_only_rules": ["R1", "R2", "R3", "R4", "R7", "N2s"],
    "main_seeds": 3,
    "control_reps": 10,                # 5 on rung 2 of the A8 ladder (doc 16 A10)
    "lgbm_controls": True,             # False on rungs 3 and 4
    "mlp_arms": ["A0", "RULES", "C1", "C2", "B1", "B2", "B1t", "B2t", "W1", "W2", "MT"],
    "tabular_models": ["prior", "logreg", "lgbm"],
    "tabular_arms": ["A0", "RULES", "C1", "C2", "B1", "B2"],
    "mlp": {
        "lr": [1e-3, 3e-3], "weight_decay": [1e-4, 1e-2], "dropout": [0.1, 0.3],
        "hidden": [128, 64], "batch_size": 512, "max_epochs": 200, "patience": 15,
        "gce_q": 0.7, "aux_lambda": 0.5,
        "meta_lr": 1e-3, "meta_hidden": 100, "virtual_lr": 0.1, "meta_batch_size": 512, "meta_weight_decay": 1e-4,
        "attn_dim": 32, "attn_heads": 2,       # W2a, exploratory (doc 16 A11)
        "min_delta": 1e-6,
    },
    "lgbm": {"num_leaves": [15, 63], "min_data_in_leaf": [20, 200], "learning_rate": 0.05,
             "max_rounds": 2000, "early_stopping": 100},
    "logreg": {"C": [0.01, 0.1, 1.0, 10.0], "max_iter": 2000},
    "max_models_per_batch": 512,
    "max_attn_models_per_batch": 40,       # W2a holds a batch by batch attention matrix per model
    "cpu_workers": 4,
    "device": "auto",
    "tf32": False,
    "open_outer": False,
}

DEV_FAST = copy.deepcopy(PROTOCOL)
DEV_FAST.update({
    "main_seeds": 1, "control_reps": 3,
    "mlp_arms": ["A0", "RULES", "C1", "C2", "B1", "B2", "B1t", "B2t", "W1", "W2", "W2a", "MT"],
})

SMOKE = copy.deepcopy(PROTOCOL)
SMOKE.update({
    "main_seeds": 1, "control_reps": 2,
    "mlp_arms": ["A0", "RULES", "C1", "C2", "B1", "B2", "B1t", "B2t", "W1", "W2", "W2a", "W2f", "MT"],
})
SMOKE["mlp"].update({"lr": [3e-3], "weight_decay": [1e-4], "dropout": [0.1, 0.3],
                     "max_epochs": 6, "patience": 3, "batch_size": 1024})
SMOKE["lgbm"].update({"num_leaves": [15], "min_data_in_leaf": [200], "max_rounds": 150, "early_stopping": 20})
SMOKE["logreg"].update({"C": [0.1, 1.0]})
SMOKE["cpu_workers"] = 2

# The final report describes the protocol grid and both feature-based weighting arms.
FINAL_RECONSTRUCTION = copy.deepcopy(PROTOCOL)
FINAL_RECONSTRUCTION["mlp_arms"].extend(["W2f", "W2a"])

PRESETS = {"protocol": PROTOCOL, "dev_fast": DEV_FAST, "smoke": SMOKE,
           "final_reconstruction": FINAL_RECONSTRUCTION}


def get_config(preset="protocol", overrides=None):
    cfg = copy.deepcopy(PRESETS[preset])
    for k, v in (overrides or {}).items():
        if isinstance(v, dict) and isinstance(cfg.get(k), dict):
            cfg[k].update(v)
        else:
            cfg[k] = v
    return cfg


def mlp_settings(cfg):
    """The fixed MLP grid, in a stable order. Setting index s is used in every log."""
    m = cfg["mlp"]
    out = []
    for lr in m["lr"]:
        for wd in m["weight_decay"]:
            for dr in m["dropout"]:
                out.append({"lr": lr, "weight_decay": wd, "dropout": dr})
    return out


def lgbm_settings(cfg):
    g = cfg["lgbm"]
    return [{"num_leaves": nl, "min_data_in_leaf": md} for nl in g["num_leaves"] for md in g["min_data_in_leaf"]]


def dumps(cfg):
    return json.dumps(cfg, indent=2, sort_keys=True)

from copy import deepcopy
import json
from pathlib import Path
import os


def role_configurations(config, output, private_parameters=None):
    public = deepcopy(config)
    regularizer = public["parameters"].pop("reg_lambda", None)
    gamma = public["parameters"].pop("gamma", 0.0)
    if private_parameters is not None:
        private = json.loads(Path(private_parameters).read_text())
        regularizer = private["reg_lambda"]
        gamma = private.get("gamma", 0.0)
    if regularizer is None:
        raise ValueError(
            "Provide active-only --xgb-private-parameters; lambda is absent from the public experiment"
        )
    settings = public["xgb_mpc"]
    settings.setdefault("selection_mode", "split_score")
    if settings["selection_mode"] == "split_score":
        settings.setdefault("real_fraction_bits", 16)
        settings.setdefault("real_mask_bits", 48)
        settings.setdefault("score_tolerance", 0.01)
    settings["selection_backend"] = "mpyc_3party_" + settings["selection_mode"]
    settings.setdefault(
        "secure_selection_addresses",
        [
            [public["active_address"][0], public["active_address"][1] + 60],
            [settings["server1_address"][0], settings["server1_address"][1] + 60],
            [settings["server2_address"][0], settings["server2_address"][1] + 60],
        ],
    )
    output = Path(output)
    private_dir = output / "private"
    private_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    os.chmod(private_dir, 0o700)
    public_file = output / "public_config.json"
    private_file = private_dir / "active_parameters.json"
    public_file.write_text(json.dumps(public, indent=2))
    fd = os.open(private_file, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as handle:
        json.dump(dict(reg_lambda=regularizer, gamma=gamma), handle, indent=2)
    os.chmod(private_file, 0o600)
    return public_file, private_file

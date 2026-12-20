from pathlib import Path
import json
import os
import math


class Config:
    def __init__(
        self,
        experiment,
        output,
        party_id=None,
        partition=None,
        model=None,
        private_parameters=None,
    ):
        self.experiment = Path(experiment).resolve()
        self.manifest = json.loads(self.experiment.read_text())
        self.parameters = self.manifest["parameters"]
        self.output = Path(output).resolve()
        self.output.mkdir(parents=True, exist_ok=True)
        self.partition = Path(partition).resolve() if partition else None
        self.party_id = party_id
        self.active_id = self.manifest["active"]
        self.parties = self.manifest["parties"]
        self.passive_ids = [i for i in range(self.parties) if i != self.active_id]
        self.key_owner_id = self.passive_ids[0]
        self.active_host, self.port_active = self.manifest["active_address"]
        settings = self.manifest["xgb_mpc"]
        self.selection_mode = settings.get("selection_mode", "split_score")
        if self.selection_mode not in {"field_mpc", "split_score"}:
            raise ValueError("Unknown XGB_MPC selection_mode")
        self.approximate = self.selection_mode == "split_score"
        packing = os.getenv("XGB_MPC_CIPHERTEXT_PACKING", settings.get("ciphertext_packing", "packed" if self.approximate else "none"))
        if packing not in ("packed", "none"):
            raise ValueError("Unknown ciphertext_packing mode")
        self.ciphertext_packing = packing == "packed" and self.approximate
        self.real_fraction_bits = int(settings.get("real_fraction_bits", 16))
        self.real_mask_bits = int(settings.get("real_mask_bits", 48))
        self.score_tolerance = float(settings.get("score_tolerance", 0.01))
        if not math.isfinite(self.score_tolerance) or self.score_tolerance < 1e-6:
            raise ValueError("score_tolerance must be finite and >= 1e-6")
        self.server1_host, self.port_server1 = settings["server1_address"]
        self.server2_host, self.port_server2 = settings["server2_address"]
        for role in ["active", "server1", "server2"]:
            setattr(
                self,
                f"{role}_host",
                os.getenv(
                    f"XGB_MPC_{role.upper()}_HOST", getattr(self, f"{role}_host")
                ),
            )
        self.crypto_backend = os.getenv("XGB_MPC_CRYPTO_BACKEND", settings["backend"])
        self.ckks_parameters = {
            key: settings[key]
            for key in ["poly_modulus_degree", "coeff_mod_bit_sizes", "global_scale"]
        }
        self.packing_slots = self.ckks_parameters["poly_modulus_degree"] // 2
        self.tree_num = self.parameters["trees"]

        self.tree_depth = self.parameters["depth"] + 1
        self.bucket_num = self.parameters["bins"]
        if self.bucket_num < 2:
            raise ValueError("At least two buckets are required")

        self.candidate_bins = self.bucket_num - int(self.approximate)
        self.learning_rate = self.parameters["learning_rate"]
        if "reg_lambda" in self.parameters or "gamma" in self.parameters:
            raise ValueError(
                "Use the launcher: regularization must not be in role-public configuration"
            )
        self.lambda_value = self.gamma = None
        if private_parameters is not None:
            private = json.loads(Path(private_parameters).read_text())
            self.lambda_value = float(private["reg_lambda"])
            self.gamma = float(private.get("gamma", 0.0))
            if (
                not math.isfinite(self.lambda_value)
                or not math.isfinite(self.gamma)
                or not 2**-32 <= self.lambda_value <= 2**32
                or not 0 <= self.gamma <= 2**32
            ):
                raise ValueError(
                    "Private lambda/gamma exceed supported secure fixed-point bounds"
                )
            if self.approximate and self.lambda_value < 1e-3:
                raise ValueError("Approximate scoring currently requires lambda >= 1e-3")
        self.selection_addresses = settings["secure_selection_addresses"]
        self.loss_type = "CrossEntropy"
        self.base_margin = 0.0
        self.model_file = self.output / "model.pkl"
        self.load_model = Path(model).resolve() if model else None
        self.train_rows = self.manifest["train_rows"]
        if self.train_rows > 2**20:
            raise ValueError(
                "Secure selection currently supports at most 2^20 training rows"
            )
        self.test_rows = self.manifest["test_rows"]
        if self.parameters["min_leaf"] != 1:
            raise ValueError("XGB_MPC currently requires min_leaf=1")

    @staticmethod
    def passive_identity(party_id):
        return f"owner_{party_id}"

    def crypto_params(self):
        return self.ckks_parameters

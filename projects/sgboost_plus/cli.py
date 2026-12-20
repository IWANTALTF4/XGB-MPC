import argparse
import json
from pathlib import Path

from .runtime.data import guard_partition
from .active import run_active
from .cloud import run_cloud
from .passive import run_passive


def run_role(fixed_role: str | None = None) -> None:

    parser = argparse.ArgumentParser(description="SGBoost+ independent TCP participant")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--party", type=int)
    parser.add_argument("--partition", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    if fixed_role is None:
        parser.add_argument(
            "--role", choices=["active", "owner", "cloud"], required=True
        )
    args = parser.parse_args()
    role = fixed_role or args.role
    config = json.loads(args.config.read_text())
    args.output.mkdir(parents=True, exist_ok=True)
    if role != "cloud" and args.partition is None:
        parser.error("Data participants require their own --partition")
    if role == "owner" and args.party is None:
        parser.error("Passive participants require their --party index")
    guard_partition(args.partition, labels=role == "active")
    handlers = {"active": run_active, "owner": run_passive, "cloud": run_cloud}
    handlers[role](args, config)


if __name__ == '__main__':
    try:
        run_role()
    except TimeoutError as error:
        print(f'TimeoutError: {error}', flush=True)
        raise SystemExit(124) from error

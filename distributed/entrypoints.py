from pathlib import Path
import subprocess
import sys


def launch_algorithm(algorithm: str) -> None:

    project_root = Path(__file__).resolve().parents[1]
    command = [
        sys.executable,
        str(project_root / "run_experiments.py"),
        *sys.argv[1:],
        "--algorithm",
        algorithm,
    ]
    subprocess.run(command, cwd=project_root, check=True)

import argparse
import subprocess
from pathlib import Path

PINS = {
    "muon": ("KellerJordan/Muon", "f98f1cacc0263b04290753e32be8d498c1efc806"),
    "normuon": ("zichongli5/NorMuon", "c6989a8354730695d9f5a9faa6c55eeb24865209"),
    "adamuon": ("Chongjie-Si/AdaMuon", "9c1ba5be86ebd7dd7464a0bc43b28daccf40279e"),
    "namo": ("minxin-zhg/namo", "344d11f983f851893c3af3a8588fce6ba24dd80b"),
    "muon2": ("alvin-zyl/Muon2", "2d1c2d67be00c755bde7fda62c019f224864af90"),
}


def git(directory, *args, capture=False):
    result = subprocess.run(["git", "-C", str(directory), *args], check=True, text=True, capture_output=capture)
    return result.stdout.strip() if capture else None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--directory", type=Path, default=Path(__file__).resolve().parent.parent / ".source-check")
    args = parser.parse_args()
    for slug, (name, commit) in PINS.items():
        directory = args.directory / slug
        if (directory / ".git").exists():
            if git(directory, "rev-parse", "HEAD", capture=True) != commit:
                raise ValueError(f"Unexpected reference version: {directory}")
            continue
        directory.mkdir(parents=True, exist_ok=True)
        git(directory, "init")
        git(directory, "fetch", "--depth=1", f"https://github.com/{name}.git", commit)
        git(directory, "checkout", "--detach", "FETCH_HEAD")


if __name__ == "__main__":
    main()

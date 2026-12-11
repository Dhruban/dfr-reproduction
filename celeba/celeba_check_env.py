"""Check the Python environment against the versions this project ran with, without changing anything.

    python celeba_check_env.py          # run with the environment's python

Exit status: 0 = everything matches; 1 = a required package is missing, or torch / torchvision /
scikit-learn differ from the pins (they set the numerics of training and DFR); 2 = only other packages
differ (a warning: results should not change). Used by celeba_setup_env.sh and celeba_preflight.py.
"""
import sys
from importlib import metadata

HARD = {"torch": "2.14.0+cu126", "torchvision": "0.29.0+cu126", "scikit-learn": "1.7.2"}
SOFT = {"numpy": "2.2.6", "pandas": "2.3.3", "pillow": "12.3.0", "tensorboard": "2.21.0", "tqdm": "4.70.1",
        "scipy": "1.15.3"}
PIP_SPECS = [f"{k}=={v}" for k, v in {**HARD, **SOFT}.items()]


def main():
    status = 0
    for pins, hard in ((HARD, True), (SOFT, False)):
        for pkg, want in pins.items():
            try:
                have = metadata.version(pkg)
            except metadata.PackageNotFoundError:
                print(f"MISSING  {pkg} (want {want})")
                status = 1
                continue
            if have == want:
                print(f"ok       {pkg} {have}")
            else:
                print(f"{'DIFFERS' if hard else 'differs'}  {pkg} {have} (want {want})")
                if hard:
                    status = 1
                elif status == 0:
                    status = 2
    print(f"python {sys.version.split()[0]} at {sys.executable}")
    sys.exit(status)


if __name__ == "__main__":
    main()

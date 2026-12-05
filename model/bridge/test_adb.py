"""Minimal USB/ADB connection check for live Clash Royale bridge."""

import subprocess


def check_adb() -> None:
    res = subprocess.run(["adb", "devices"], capture_output=True, text=True, check=False)
    print(res.stdout.strip())


if __name__ == "__main__":
    check_adb()

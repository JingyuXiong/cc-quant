#!/usr/bin/env python3
"""
Qlib A股数据下载脚本
Usage: .venv-quant/bin/python scripts/quant/download_data.py
"""
import subprocess
import sys
import os
from pathlib import Path


def download_qlib_data():
    """Download Qlib pre-built A-share data."""
    qlib_dir = Path.home() / ".qlib" / "qlib_data" / "cn_data"
    qlib_dir.mkdir(parents=True, exist_ok=True)

    # Check if data already exists
    if (qlib_dir / "calendars").exists() and (qlib_dir / "instruments").exists():
        print(f"Qlib data already exists at {qlib_dir}")
        print("To re-download, delete the directory first.")
        return True

    print("Downloading Qlib A-share data...")
    print("This may take 5-10 minutes depending on network speed.")
    print()

    # Method 1: Try Qlib built-in data fetcher
    try:
        print("[Method 1] Using Qlib built-in data fetcher...")
        result = subprocess.run(
            [sys.executable, "-m", "qlib.cli.data", "qlib_data",
             "--target_dir", str(qlib_dir), "--region", "cn"],
            capture_output=True, text=True, timeout=600
        )
        if result.returncode == 0:
            print("Qlib data downloaded successfully!")
            return True
        print(f"  Method 1 failed: {result.stderr[:200]}")
    except Exception as e:
        print(f"  Method 1 failed: {e}")

    # Method 2: Download community pre-built binary
    try:
        print("[Method 2] Downloading community pre-built data...")
        import urllib.request
        url = "https://github.com/chenditc/investment_data/releases/latest/download/qlib_bin.tar.gz"
        tar_path = qlib_dir.parent / "qlib_bin.tar.gz"

        print(f"  Downloading from {url}...")
        urllib.request.urlretrieve(url, str(tar_path))

        print("  Extracting...")
        subprocess.run(["tar", "-zxf", str(tar_path), "-C", str(qlib_dir.parent)], check=True)
        tar_path.unlink()  # Clean up tar file

        print("Qlib data downloaded successfully!")
        return True
    except Exception as e:
        print(f"  Method 2 failed: {e}")

    print()
    print("WARNING: Automatic download failed.")
    print("Please download manually:")
    print("  1. Visit: https://github.com/chenditc/investment_data/releases")
    print("  2. Download qlib_bin.tar.gz")
    print(f"  3. Extract to: {qlib_dir}")
    return False


def verify_data():
    """Verify Qlib data is usable."""
    try:
        import qlib
        from qlib.constant import REG_CN
        qlib_dir = str(Path.home() / ".qlib" / "qlib_data" / "cn_data")
        qlib.init(provider_uri=qlib_dir, region=REG_CN)

        from qlib.data import D
        # Try to get some data
        instruments = D.instruments("all")
        calendar = D.calendar()
        print(f"Qlib data verified: {len(calendar)} trading days, instruments available")
        return True
    except Exception as e:
        print(f"Qlib data verification failed: {e}")
        return False


if __name__ == "__main__":
    print("=== Qlib Data Download ===")
    success = download_qlib_data()
    if success:
        print()
        print("=== Verifying data ===")
        verify_data()
    sys.exit(0 if success else 1)

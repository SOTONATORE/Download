"""Тесты пост-проверки скорости диска в Generate/worker/setup.sh."""

import os
import re


def _parse_dd_mbps(txt: str) -> float:
    m = re.search(r"([\d.]+)\s*(GB|MB|kB|B)/s", txt)
    if not m:
        return 0.0
    val, unit = float(m.group(1)), m.group(2)
    mult = {"GB": 1000.0, "MB": 1.0, "kB": 0.001, "B": 1e-6}[unit]
    return round(val * mult, 1)


def _passes_threshold(write_mbps: float, read_mbps: float, min_w: float = 400.0, min_r: float = 1000.0) -> bool:
    return write_mbps >= min_w and read_mbps >= min_r


def test_parse_dd_mbps_units():
    assert _parse_dd_mbps("268435456 bytes (268 MB, 256 MiB) copied, 0.5 s, 536 MB/s") == 536.0
    assert _parse_dd_mbps("268435456 bytes (268 MB, 256 MiB) copied, 0.2 s, 1.3 GB/s") == 1300.0
    assert _parse_dd_mbps("268435456 bytes copied, 10 s, 500 kB/s") == 0.5
    assert _parse_dd_mbps("invalid output") == 0.0


def test_disk_speed_thresholds():
    assert _passes_threshold(400.0, 1000.0) is True
    assert _passes_threshold(464.5, 2927.9) is True
    assert _passes_threshold(399.9, 1500.0) is False
    assert _passes_threshold(500.0, 999.9) is False
    assert _passes_threshold(136.0, 136.0) is False


def test_setup_sh_has_disk_speed_check():
    setup_path = os.path.join(os.path.dirname(__file__), "..", "worker", "setup.sh")
    with open(setup_path, encoding="utf-8") as f:
        text = f.read()
    assert "check_disk_speed()" in text
    assert 'MIN_DISK_WRITE_MBPS="${MIN_DISK_WRITE_MBPS:-400}"' in text
    assert 'MIN_DISK_READ_MBPS="${MIN_DISK_READ_MBPS:-1000}"' in text
    assert "oflag=direct" in text
    assert "iflag=direct" in text
    assert 'rm -f "${bench_file}"' in text
    assert 'printf \'%s\\n\' "disk_speed_low" > "${WORKER_FAIL_FILE}"' in text

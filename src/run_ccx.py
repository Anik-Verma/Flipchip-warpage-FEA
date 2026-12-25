"""CalculiX solver runner and .frd / .dat output parsers."""

from __future__ import annotations

import os
import re
import subprocess
import time
from pathlib import Path

import numpy as np

_FLOAT_RE = re.compile(r"[+-]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?")


def get_ccx_path() -> Path:
    """Return the CalculiX executable path from the CCX_PATH environment variable."""
    raw = os.environ.get("CCX_PATH")
    if not raw:
        raise RuntimeError(
            "Environment variable CCX_PATH is not set. "
            "Set CCX_PATH to the path of ccx_dynamic.exe."
        )
    path = Path(raw)
    if not path.is_file():
        raise FileNotFoundError(f"CCX_PATH does not point to an existing file: {path}")
    return path


def run_ccx(
    inp_path: Path,
    omp_num_threads: int = 4,
    require_frd: bool = True,
    require_dat: bool = False,
) -> float:
    """Run CalculiX on inp_path and return wall-clock solve time in seconds.

    Fails loudly if CalculiX exits non-zero, logs `*ERROR`, or fails to
    produce required non-empty output files.
    """
    ccx = get_ccx_path()
    inp_path = Path(inp_path).resolve()
    if not inp_path.is_file():
        raise FileNotFoundError(f"Input file not found: {inp_path}")

    workdir = inp_path.parent
    stem = inp_path.stem

    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = str(omp_num_threads)

    # Remove stale outputs so missing results cannot be masked by old runs.
    for ext in (".frd", ".dat", ".sta", ".cvg"):
        stale = workdir / f"{stem}{ext}"
        if stale.exists():
            stale.unlink()

    t0 = time.perf_counter()
    proc = subprocess.run(
        [str(ccx), stem],
        cwd=str(workdir),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    elapsed = time.perf_counter() - t0

    combined = (proc.stdout or "") + "\n" + (proc.stderr or "")
    # Save solver log for debugging (ignored by Git via *.rout or work/ dir)
    (workdir / f"{stem}.rout").write_text(combined, encoding="utf-8", errors="replace")

    if "*ERROR" in combined.upper():
        tail = "\n".join(combined.splitlines()[-40:])
        raise RuntimeError(f"CalculiX reported *ERROR for {stem}:\n{tail}")

    if proc.returncode != 0:
        tail = "\n".join(combined.splitlines()[-40:])
        raise RuntimeError(
            f"CalculiX exited with code {proc.returncode} for {stem}:\n{tail}"
        )

    sta_path = workdir / f"{stem}.sta"
    if sta_path.is_file():
        sta_text = sta_path.read_text(encoding="utf-8", errors="replace")
        if "*ERROR" in sta_text.upper():
            raise RuntimeError(f"CalculiX .sta file reported *ERROR for {stem}:\n{sta_text}")

    frd_path = workdir / f"{stem}.frd"
    dat_path = workdir / f"{stem}.dat"

    if dat_path.is_file():
        dat_text = dat_path.read_text(encoding="utf-8", errors="replace")
        if "*ERROR" in dat_text.upper():
            raise RuntimeError(f"CalculiX .dat file reported *ERROR for {stem}")

    if require_frd and (not frd_path.is_file() or frd_path.stat().st_size == 0):
        raise RuntimeError(f"CalculiX did not produce a non-empty .frd file: {frd_path}")
    if require_dat and (not dat_path.is_file() or dat_path.stat().st_size == 0):
        raise RuntimeError(f"CalculiX did not produce a non-empty .dat file: {dat_path}")

    return elapsed


def parse_frd_displacements(frd_path: Path) -> dict[int, np.ndarray]:
    """Parse nodal displacements (ux, uy, uz) from the last DISP block in a .frd file."""
    frd_path = Path(frd_path)
    last_disp: dict[int, np.ndarray] | None = None
    in_disp = False
    current: dict[int, np.ndarray] = {}

    with frd_path.open("r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if line.startswith(" -4  DISP"):
                in_disp = True
                current = {}
                continue
            if in_disp:
                if line.startswith(" -3"):
                    last_disp = current
                    in_disp = False
                    continue
                if line.startswith(" -1"):
                    # Fixed-width FRD record: ' -1' + 10-char node id + 3x 12-char floats
                    nid = int(line[3:13])
                    ux = float(line[13:25])
                    uy = float(line[25:37])
                    uz = float(line[37:49])
                    current[nid] = np.array([ux, uy, uz], dtype=np.float64)

    if last_disp is None or not last_disp:
        raise RuntimeError(f"No DISP block found in .frd file: {frd_path}")
    return last_disp


def _parse_el_header_components(raw_group: str) -> list[str]:
    """Parse component names from a CalculiX `(elem, integ.pnt., ...)` header."""
    tokens = [tok.strip().lower() for tok in raw_group.split(",") if tok.strip()]
    # Strip the leading index columns ('elem', 'integ.pnt.' or similar)
    if len(tokens) >= 2 and tokens[0].startswith("elem") and "pnt" in tokens[1]:
        return tokens[2:]
    return tokens


def parse_dat_stresses(
    dat_path: Path,
) -> tuple[list[str], dict[tuple[int, int], np.ndarray]]:
    """Parse integration-point stresses from the last `stresses (...)` block in a .dat file.

    Component order is read directly from the .dat header line rather than assumed.
    Returns (component_names, {(elem_id, int_pt): np.ndarray}).
    """
    dat_path = Path(dat_path)
    last_header: list[str] | None = None
    last_data: dict[tuple[int, int], np.ndarray] | None = None

    header_re = re.compile(r"^\s*stresses\s*\(([^)]+)\)\s+for\s+set\b", re.IGNORECASE)

    with dat_path.open("r", encoding="utf-8", errors="replace") as fh:
        in_block = False
        cur_header: list[str] = []
        cur_data: dict[tuple[int, int], np.ndarray] = {}
        for line in fh:
            m = header_re.match(line)
            if m:
                if in_block and cur_data:
                    last_header = cur_header
                    last_data = cur_data
                in_block = True
                cur_header = _parse_el_header_components(m.group(1))
                cur_data = {}
                continue

            if not in_block:
                continue

            stripped = line.strip()
            if not stripped:
                continue

            parts = stripped.split()
            # Data rows start with two integers: element_id, integration_point
            if len(parts) >= 2 + len(cur_header):
                try:
                    eid = int(parts[0])
                    ipt = int(parts[1])
                    vals = [float(p) for p in parts[2 : 2 + len(cur_header)]]
                except ValueError:
                    if cur_data:
                        last_header = cur_header
                        last_data = cur_data
                        in_block = False
                    continue
                cur_data[(eid, ipt)] = np.array(vals, dtype=np.float64)
            elif cur_data:
                last_header = cur_header
                last_data = cur_data
                in_block = False

        if in_block and cur_data:
            last_header = cur_header
            last_data = cur_data

    if last_header is None or not last_data:
        raise RuntimeError(f"No stress output block found in .dat file: {dat_path}")
    return last_header, last_data


def parse_dat_displacements(dat_path: Path) -> dict[int, np.ndarray]:
    """Parse nodal displacements from the last `displacements (...)` block in a .dat file."""
    dat_path = Path(dat_path)
    header_re = re.compile(r"^\s*displacements\s*\(([^)]+)\)\s+for\s+set\b", re.IGNORECASE)
    last_data: dict[int, np.ndarray] | None = None

    with dat_path.open("r", encoding="utf-8", errors="replace") as fh:
        in_block = False
        cur_data: dict[int, np.ndarray] = {}
        for line in fh:
            if header_re.match(line):
                if in_block and cur_data:
                    last_data = cur_data
                in_block = True
                cur_data = {}
                continue
            if not in_block:
                continue
            stripped = line.strip()
            if not stripped:
                continue
            parts = stripped.split()
            if len(parts) >= 4:
                try:
                    nid = int(parts[0])
                    vals = [float(p) for p in parts[1:4]]
                except ValueError:
                    if cur_data:
                        last_data = cur_data
                        in_block = False
                    continue
                cur_data[nid] = np.array(vals, dtype=np.float64)
            elif cur_data:
                last_data = cur_data
                in_block = False

        if in_block and cur_data:
            last_data = cur_data

    if last_data is None or not last_data:
        raise RuntimeError(f"No displacement block found in .dat file: {dat_path}")
    return last_data


def parse_dat_strains(
    dat_path: Path,
) -> tuple[list[str], dict[tuple[int, int], np.ndarray]]:
    """Parse integration-point strains from the last `strains (...)` block in a .dat file."""
    dat_path = Path(dat_path)
    header_re = re.compile(r"^\s*strains\s*\(([^)]+)\)\s+for\s+set\b", re.IGNORECASE)
    last_header: list[str] | None = None
    last_data: dict[tuple[int, int], np.ndarray] | None = None

    with dat_path.open("r", encoding="utf-8", errors="replace") as fh:
        in_block = False
        cur_header: list[str] = []
        cur_data: dict[tuple[int, int], np.ndarray] = {}
        for line in fh:
            m = header_re.match(line)
            if m:
                if in_block and cur_data:
                    last_header = cur_header
                    last_data = cur_data
                in_block = True
                cur_header = _parse_el_header_components(m.group(1))
                cur_data = {}
                continue
            if not in_block:
                continue
            stripped = line.strip()
            if not stripped:
                continue
            parts = stripped.split()
            if len(parts) >= 2 + len(cur_header):
                try:
                    eid = int(parts[0])
                    ipt = int(parts[1])
                    vals = [float(p) for p in parts[2 : 2 + len(cur_header)]]
                except ValueError:
                    if cur_data:
                        last_header = cur_header
                        last_data = cur_data
                        in_block = False
                    continue
                cur_data[(eid, ipt)] = np.array(vals, dtype=np.float64)
            elif cur_data:
                last_header = cur_header
                last_data = cur_data
                in_block = False

        if in_block and cur_data:
            last_header = cur_header
            last_data = cur_data

    if last_header is None or not last_data:
        raise RuntimeError(f"No strain output block found in .dat file: {dat_path}")
    return last_header, last_data

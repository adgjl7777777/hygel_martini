import subprocess
import os
from .timeseries import read_xvg

def run_gmx(cmd, input_text=None, cwd=None):
    """
    Run a GROMACS command and return stdout.
    """
    # Order of preference for gmx binary:
    # 1. Environment variable GMX_BIN
    # 2. gmx_mpi in PATH (shutil.which)
    # 3. gmx in PATH (shutil.which)
    import shutil
    gmx_exe = os.environ.get("GMX_BIN")
    if not gmx_exe:
        gmx_exe = shutil.which("gmx_mpi") or shutil.which("gmx")
    if not gmx_exe:
        raise RuntimeError(
            "GROMACS 실행 파일을 찾을 수 없습니다. "
            "GMX_BIN 환경 변수를 설정하거나 gmx/gmx_mpi를 PATH에 추가하세요."
        )
    
    cmd = list(cmd)  # caller의 list를 변경하지 않도록 복사
    if cmd[0] in ["gmx", "gmx_mpi"]:
        cmd[0] = gmx_exe
    elif cmd[0] != gmx_exe:
        cmd.insert(0, gmx_exe)

    try:
        proc = subprocess.run(cmd, text=True, capture_output=True, input=input_text, cwd=cwd)
    except FileNotFoundError:
        raise RuntimeError(f"GROMACS executable not found: {gmx_exe}. Please set GMX_BIN.")

    if proc.returncode != 0:
        raise RuntimeError(f"GROMACS command failed: {' '.join(cmd)}\nSTDOUT: {proc.stdout}\nSTDERR: {proc.stderr}")
    return proc.stdout

def parse_xvg(xvg_file):
    """Parse a GROMACS time-series XVG into a dictionary of named columns."""
    legends, data = read_xvg(xvg_file)
    result = {"time": data[:, 0]}
    for i in range(data.shape[1] - 1):
        label = legends[i] if i < len(legends) and legends[i] else f"col{i+1}"
        result[label] = data[:, i + 1]
    return result

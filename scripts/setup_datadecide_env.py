"""Create OLMo's environment, reusing the calling environment's PyTorch wheel."""

from pathlib import Path
import site
import subprocess
import sys
import venv

ROOT = Path(__file__).resolve().parents[1]
env = ROOT / ".venv-datadecide"
venv.EnvBuilder(with_pip=True).create(env)
python = env / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
paths = subprocess.check_output(
    [str(python), "-c", "import site;print(site.getsitepackages()[0])"], text=True
).strip()
Path(paths, "project_torch_runtime.pth").write_text(
    "\n".join(site.getsitepackages()) + "\n"
)
subprocess.check_call(
    [
        str(python),
        "-m",
        "pip",
        "install",
        "-r",
        str(ROOT / "experiments/datadecide/requirements.txt"),
    ]
)
print("OLMo environment ready:", python)

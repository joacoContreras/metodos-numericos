"""Genera una carpeta ejecutable y autocontenida para el sistema operativo actual."""

from __future__ import annotations

import argparse
import importlib.util
import os
import platform
import subprocess
import sys
import tempfile
import venv
from pathlib import Path


ROOT = Path(__file__).resolve().parent
LAUNCHER = ROOT / "portable_launcher.py"
REQUISITOS = ROOT / "requirements-portable.txt"


def validar_entorno() -> str:
    if sys.version_info[:2] != (3, 12):
        raise RuntimeError("Use Python 3.12 de 64 bits para generar el paquete.")
    if sys.platform == "win32":
        sistema = "Windows"
    elif sys.platform == "linux":
        sistema = "Ubuntu"
    else:
        raise RuntimeError("El generador admite Windows y Linux.")
    if platform.machine().lower() not in {"amd64", "x86_64"}:
        raise RuntimeError("El generador requiere un sistema de 64 bits x86.")
    if sistema == "Ubuntu" and importlib.util.find_spec("tkinter") is None:
        raise RuntimeError(
            "Instale tkinter en el equipo de preparación (Ubuntu: paquete python3.12-tk)."
        )
    if not LAUNCHER.is_file() or not REQUISITOS.is_file():
        raise FileNotFoundError("Falta portable_launcher.py o requirements-portable.txt.")
    return sistema


def construir(destino: Path) -> None:
    sistema = validar_entorno()
    destino = destino.resolve()
    fuentes = sorted(
        archivo for archivo in ROOT.glob("*.py")
        if archivo.name not in {LAUNCHER.name, Path(__file__).name}
    )
    if not fuentes:
        raise RuntimeError("No se encontraron programas Python para empaquetar.")

    with tempfile.TemporaryDirectory(prefix="metodos-numericos-build-") as temporal:
        temporal_path = Path(temporal)
        entorno = temporal_path / "venv"
        (temporal_path / "spec").mkdir()
        venv.EnvBuilder(with_pip=True).create(entorno)
        ejecutable = entorno / ("Scripts/python.exe" if os.name == "nt" else "bin/python")

        subprocess.run(
            [str(ejecutable), "-m", "pip", "install", "--disable-pip-version-check",
             "-r", str(REQUISITOS)],
            check=True,
        )

        comando = [
            str(ejecutable), "-m", "PyInstaller",
            "--noconfirm", "--clean", "--onedir", "--console",
            "--name", "MetodosNumericos",
            "--distpath", str(destino),
            "--workpath", str(temporal_path / "work"),
            "--specpath", str(temporal_path / "spec"),
            "--collect-all", "numpy",
            "--collect-all", "matplotlib",
            "--collect-all", "sympy",
            "--hidden-import", "tkinter",
            "--hidden-import", "matplotlib.backends.backend_tkagg",
        ]
        for archivo in fuentes:
            comando.extend(["--add-data", f"{archivo}{os.pathsep}codigos"])
        comando.append(str(LAUNCHER))
        subprocess.run(comando, check=True, cwd=ROOT)

    print(f"\nPaquete {sistema} generado en: {destino / 'MetodosNumericos'}")
    print("Copie esa carpeta completa al pendrive.")


def main() -> int:
    sistema = validar_entorno()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "dist-portable" / sistema,
        help="carpeta donde se generará MetodosNumericos",
    )
    argumentos = parser.parse_args()
    construir(argumentos.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

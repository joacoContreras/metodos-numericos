"""Lanzador de los programas del proyecto, también compatible con PyInstaller."""

from __future__ import annotations

import argparse
import runpy
import sys
from pathlib import Path


MODULOS_COMPARTIDOS = {"diferenciacion_comun.py", "edo_comun.py",
                      "integracion_comun.py", "localizacion_raices_comun.py",
                      "numericos_comun.py", "build_portable.py"}


def directorio_codigos() -> Path:
    if getattr(sys, "frozen", False):
        return Path(sys._MEIPASS) / "codigos"
    return Path(__file__).resolve().parent


def listar_codigos(directorio: Path) -> list[Path]:
    return sorted(
        (archivo for archivo in directorio.glob("*.py")
         if archivo.name != Path(__file__).name
         and archivo.name not in MODULOS_COMPARTIDOS),
        key=lambda archivo: archivo.name.casefold(),
    )


def ejecutar_codigo(archivo: Path) -> None:
    sys.path.insert(0, str(archivo.parent))
    argumentos_originales = sys.argv
    sys.argv = [str(archivo)]
    try:
        runpy.run_path(str(archivo), run_name="__main__")
    finally:
        sys.argv = argumentos_originales
        sys.path.remove(str(archivo.parent))


def main() -> int:
    parser = argparse.ArgumentParser(description="Programas de métodos numéricos")
    parser.add_argument("codigo", nargs="?", help="nombre del archivo .py que desea ejecutar")
    parser.add_argument("--list", action="store_true", help="mostrar los programas disponibles")
    argumentos = parser.parse_args()

    directorio = directorio_codigos()
    codigos = listar_codigos(directorio)
    if argumentos.list:
        for archivo in codigos:
            print(archivo.name)
        return 0

    if argumentos.codigo:
        elegido = next((archivo for archivo in codigos
                        if archivo.name.casefold() == argumentos.codigo.casefold()), None)
        if elegido is None:
            parser.error(f"programa no disponible: {argumentos.codigo}")
        ejecutar_codigo(elegido)
        return 0

    while True:
        print("\n=== Métodos numéricos ===")
        for indice, archivo in enumerate(codigos, start=1):
            print(f"{indice:2}. {archivo.stem.replace('-', ' ').replace('_', ' ').capitalize()}")
        print(" 0. Salir")
        seleccion = input("Seleccione un programa: ").strip()
        if seleccion == "0":
            return 0
        if not seleccion.isdecimal() or not 1 <= int(seleccion) <= len(codigos):
            print("Opción inválida.")
            continue
        ejecutar_codigo(codigos[int(seleccion) - 1])
        input("\nPresione Enter para volver al menú...")


if __name__ == "__main__":
    raise SystemExit(main())

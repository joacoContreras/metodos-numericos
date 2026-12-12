from __future__ import annotations

import subprocess
import sys
import unittest
from pathlib import Path


RAIZ = Path(__file__).resolve().parents[1]


class LanzadorPortableTests(unittest.TestCase):
    def test_lista_programas_sin_modulos_compartidos(self):
        proceso = subprocess.run(
            [sys.executable, str(RAIZ / "portable_launcher.py"), "--list"],
            text=True,
            capture_output=True,
            check=True,
            cwd=RAIZ,
        )
        codigos = proceso.stdout.splitlines()
        self.assertIn("integracion-trapecio.py", codigos)
        self.assertIn("rk4-diciembre-2025.py", codigos)
        self.assertNotIn("numericos_comun.py", codigos)
        self.assertNotIn("build_portable.py", codigos)
        self.assertNotIn("portable_launcher.py", codigos)


if __name__ == "__main__":
    unittest.main()

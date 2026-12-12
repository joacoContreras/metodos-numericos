# Versión portable sin internet

El proyecto usa solo la biblioteca estándar de Python en la mayoría de los
programas. Los gráficos y algunos métodos requieren NumPy, Matplotlib y SymPy.
El generador incluye Python y esas librerías en una aplicación con menú, de modo
que no hace falta instalar Python ni paquetes en el equipo donde se ejecuta.

## Instalar Python 3.12 en el equipo de preparación

Esto se hace en la computadora con internet donde se va a generar el paquete;
la PC sin internet que ejecutará el pendrive no necesita Python instalado.

- **Windows 10 de 64 bits:** descargue el instalador de 64 bits desde la
  [página oficial de Python 3.12.10](https://www.python.org/downloads/release/python-31210/).
  Es la última versión 3.12 para la que Python publica un instalador de Windows.
  Ejecute el instalador y marque **Add python.exe to PATH**. Compruebe en una
  terminal nueva con `py -3.12 --version`.
- **Ubuntu 24.04:** abra una terminal y ejecute
  `sudo apt update` y luego
  `sudo apt install python3.12 python3.12-venv python3.12-tk`.
  Compruebe con `python3.12 --version`.

En Ubuntu, compruebe su versión con `lsb_release -rs`: las instrucciones de
instalación dependen de la versión y los comandos de Ubuntu 24.04 no aplican a
todas las versiones. No cambie ni reemplace el Python del sistema.

## Preparar el pendrive

El paquete debe generarse por separado para cada sistema operativo en una
computadora con internet. Hace falta Python 3.12 de 64 bits:

- **Windows 10 de 64 bits:** abra una terminal en la carpeta del proyecto y
  ejecute `py -3.12 build_portable.py`.
- **Ubuntu de 64 bits:** abra una terminal en la carpeta del proyecto y ejecute
  `python3.12 build_portable.py`.

Durante la preparación se descargan las dependencias de
`requirements-portable.txt`. Al terminar, copie la carpeta completa
`dist-portable/Windows/MetodosNumericos` o
`dist-portable/Ubuntu/MetodosNumericos` al pendrive. No copie solo el ejecutable.
En Ubuntu, el equipo de preparación también necesita el paquete `python3.12-tk`
para incluir el soporte de ventanas de Matplotlib.

El paquete de Windows debe generarse en Windows. El paquete de Ubuntu debe
generarse en Linux; para que funcione en el equipo de destino, conviene compilarlo
en la misma versión de Ubuntu o en una versión anterior compatible. No se puede
generar un ejecutable de Windows desde Ubuntu ni viceversa.

## Ejecutar desde el pendrive

- **Windows:** abra `MetodosNumericos.exe`.
- **Ubuntu:** desde la terminal, entre a la carpeta `MetodosNumericos` del
  pendrive y ejecute `./MetodosNumericos`.

El menú permite elegir cualquiera de los programas Python del proyecto. También
se puede ejecutar uno directamente desde una terminal, por ejemplo:
`./MetodosNumericos integracion-trapecio.py` (en Windows, use
`MetodosNumericos.exe integracion-trapecio.py`). Los gráficos o archivos
generados se guardan en la carpeta de trabajo desde la que se inició el programa.

El paquete de Linux necesita las bibliotecas del sistema que proporciona Ubuntu
para abrir ventanas gráficas (X11/Tk). El generador recopila los componentes de
Python, NumPy, Matplotlib y SymPy, pero no sustituye las bibliotecas base del
sistema operativo.

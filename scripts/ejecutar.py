"""Lanza los experimentos de la rejilla (carpeta experimentos_rejilla/).

Cada archivo experimentos_rejilla/expXX_*.py define una lista de experimentos
(EXPERIMENTOS) o uno solo (EXPERIMENTO). El formato de cada experimento está
explicado en src/evaluacion.py.

Uso:
    uv run python scripts/ejecutar.py exp50                       # todos los de exp50_*.py
    uv run python scripts/ejecutar.py exp50 exp60                 # varios archivos
    uv run python scripts/ejecutar.py exp50 --filtro P2           # solo los que tengan "P2" en el nombre
    uv run python scripts/ejecutar.py todos                       # todos los archivos
    uv run python scripts/ejecutar.py exp50 --sin-figuras         # más rápido
    uv run python scripts/ejecutar.py exp50 --conjunto ajuste     # validación cruzada en las 80 de ajuste
    uv run python scripts/ejecutar.py exp50 --conjunto validacion # medir en las 20 de validación
    uv run python scripts/ejecutar.py --listar                    # ver qué experimentos hay
"""

import argparse
import importlib.util
import sys
import time
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
# para poder importar src/ al lanzar el script desde la raíz
sys.path.insert(0, str(RAIZ))

from src import evaluacion  # noqa: E402

DIR_EXPERIMENTOS = RAIZ / "experimentos_rejilla"


def cargar_archivo(ruta):
    """Importa un archivo de experimentos y devuelve sus configuraciones.

    Parámetros:
        ruta (Path): archivo expXX_*.py.

    Devuelve:
        list: experimentos definidos en el archivo.
    """
    # se importa el archivo a partir de su ruta, porque la carpeta no es un paquete
    spec = importlib.util.spec_from_file_location(ruta.stem, ruta)
    modulo = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(modulo)
    if hasattr(modulo, "EXPERIMENTOS"):
        return list(modulo.EXPERIMENTOS)
    if hasattr(modulo, "EXPERIMENTO"):
        return [modulo.EXPERIMENTO]
    raise ValueError(f"{ruta.name} no define EXPERIMENTOS ni EXPERIMENTO")


def buscar(prefijos):
    """Busca los archivos de experimentos que empiezan por los prefijos dados.

    Parámetros:
        prefijos (list): por ejemplo ["exp50", "exp51"], o ["todos"].

    Devuelve:
        list: rutas de los archivos encontrados, sin repetir.
    """
    archivos = sorted(p for p in DIR_EXPERIMENTOS.glob("exp*.py"))
    if "todos" in prefijos:
        return archivos
    elegidos = []
    for prefijo in prefijos:
        # exp5 no debe coger exp50, por eso se exige el guion bajo detrás
        coincidencias = [p for p in archivos if p.stem == prefijo or p.stem.startswith(prefijo + "_")]
        if not coincidencias:
            raise FileNotFoundError(f"no hay ningún experimentos_rejilla/{prefijo}_*.py")
        elegidos.extend(c for c in coincidencias if c not in elegidos)
    return elegidos


def main():
    """Lee los argumentos, comprueba los experimentos y los ejecuta uno a uno."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("experimentos", nargs="*", help="prefijos como exp01, o 'todos'")
    parser.add_argument("--filtro", default=None, help="ejecutar solo los experimentos cuyo nombre contenga este texto")
    parser.add_argument("--conjunto", default="test", choices=["test", "train","ajuste", "validacion"],
                        help="ajuste = validación cruzada en las 80 de ajuste (4 folds); "
                             "validacion = las 20 reservadas; train = las 100 (5 folds); test = moodle")
    parser.add_argument("--sin-figuras", action="store_true", help="no guardar una figura por imagen")
    parser.add_argument("--listar", action="store_true", help="mostrar los experimentos definidos y salir")
    args = parser.parse_args()

    archivos = buscar(args.experimentos or ["todos"]) if (args.listar or args.experimentos) else []
    if not archivos:
        parser.print_help()
        return

    configs = []
    for ruta in archivos:
        configs.extend(cargar_archivo(ruta))
    if args.filtro:
        configs = [c for c in configs if args.filtro in c["nombre"]]

    # dos experimentos con el mismo nombre se pisarían la carpeta de resultados
    nombres = [c["nombre"] for c in configs]
    repetidos = sorted({n for n in nombres if nombres.count(n) > 1})
    if repetidos:
        raise ValueError(f"nombres de experimento repetidos: {repetidos}")
    # se comprueban todos antes de empezar, para no fallar a mitad
    for config in configs:
        evaluacion.validar(config)

    if args.listar:
        for config in configs:
            print(config["nombre"])
        return
    if not configs:
        print("Ningún experimento coincide con el filtro.")
        return

    inicio = time.perf_counter()
    for config in configs:
        evaluacion.ejecutar(config, conjunto=args.conjunto, guardar_figuras=not args.sin_figuras)
    print(f"\n{len(configs)} experimento(s) en {time.perf_counter() - inicio:.0f} s. "
          "Tabla comparativa: uv run python scripts/resumen.py")


if __name__ == "__main__":
    main()

"""Busca hiperparámetros con Optuna y evalúa la mejor configuración.

Protocolo: Optuna busca con las 80 imágenes de ajuste (4 folds), la mejor se mide
una vez en las 20 de validación al guardar y, al final, también una sola vez, en test.

Cada archivo busquedas_optuna/busXX_*.py define la función espacio(trial).

Uso:
    uv run python scripts/optimizar.py --listar                 # búsquedas que hay
    uv run python scripts/optimizar.py bus50 --pruebas 150      # buscar
    uv run python scripts/optimizar.py bus50 --pruebas 50       # reanudar con 50 pruebas más
    uv run python scripts/optimizar.py bus50 --nuevo            # borrar el estudio y empezar de cero
    uv run python scripts/optimizar.py bus50 --solo-guardar     # rehacer csv y figuras sin buscar
    uv run python scripts/optimizar.py bus50 --evaluar-test     # la mejor -> test (solo al final)

Los puntos de partida (opcionales) son combinaciones conocidas que Optuna prueba
primero. Pueden ser un diccionario con los parámetros o el nombre de otra búsqueda,
y en ese caso se coge su mejor combinación de busquedas_optuna/mejores/.

Salidas:
    resultados/optuna/estudios.db               todas las búsquedas (para poder reanudar)
    resultados/optuna/<busqueda>/pruebas.csv    una fila por prueba
    resultados/optuna/<busqueda>/*.png          historia, parámetros e importancia
    busquedas_optuna/mejores/<busqueda>.json    la mejor configuración con dice_cv y dice_val (va a git)
    resultados/<busqueda>_mejor__validacion/    evaluación en validación
    resultados/<busqueda>_mejor/                evaluación en test
"""

import argparse
import importlib.util
import sys
import time
import warnings
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
# para poder importar src/ al lanzar el script desde la raíz
sys.path.insert(0, str(RAIZ))

import optuna  # noqa: E402

from src import evaluacion, optimizacion  # noqa: E402

DIR_BUSQUEDAS = RAIZ / "busquedas_optuna"


def buscar_archivo(prefijo):
    """Busca el archivo de la búsqueda que empieza por el prefijo dado.

    Parámetros:
        prefijo (str): por ejemplo "bus50".

    Devuelve:
        Path: ruta del archivo busXX_*.py.

    Errores:
        FileNotFoundError: si no hay ninguna búsqueda o hay más de una con ese prefijo.
    """
    archivos = sorted(DIR_BUSQUEDAS.glob("bus*.py"))
    coincidencias = [p for p in archivos if p.stem == prefijo or p.stem.startswith(prefijo + "_")]
    if len(coincidencias) != 1:
        opciones = ", ".join(p.stem for p in archivos) or "ninguna"
        raise FileNotFoundError(f"'{prefijo}' debe coincidir con una sola búsqueda. Hay: {opciones}")
    return coincidencias[0]


def cargar_busqueda(ruta):
    """Importa el archivo de una búsqueda.

    Parámetros:
        ruta (Path): archivo busXX_*.py.

    Devuelve:
        module: el archivo importado, con su función espacio y sus puntos de partida si los tiene.
    """
    spec = importlib.util.spec_from_file_location(ruta.stem, ruta)
    modulo = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(modulo)
    if not hasattr(modulo, "espacio"):
        raise ValueError(f"{ruta.name} no define la función espacio(trial)")
    return modulo


def preparar_puntos(modulo):
    """Prepara los puntos de partida y comprueba que encajan en el espacio de búsqueda.

    Cada punto puede ser un diccionario de parámetros o el nombre de otra búsqueda
    (se lee su mejor configuración). Si un punto no encaja, se avisa y se salta.

    Parámetros:
        modulo (module): archivo de la búsqueda ya importado.

    Devuelve:
        list: parejas (origen del punto, parámetros) que sí encajan.
    """
    puntos = []
    for punto in getattr(modulo, "PUNTOS_DE_PARTIDA", []):
        if isinstance(punto, str):
            origen = f"mejor de {punto}"
            try:
                salida, _ = optimizacion.cargar_mejor(punto)
            except FileNotFoundError:
                print(f"  aviso: no existe busquedas_optuna/mejores/{punto}.json; se omite ese punto de partida")
                continue
            parametros = salida["parametros"]
        else:
            origen = "escrito a mano"
            parametros = punto
        # se prueba el punto con un FixedTrial, que falla si algún valor no está en el espacio
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("error")  # así un valor fuera de rango también da error
                modulo.espacio(optuna.trial.FixedTrial(parametros))
        except Exception as error:  # noqa: BLE001
            print(f"  aviso: el punto de partida ({origen}) no encaja en esta búsqueda: {error}. Se omite.")
            continue
        puntos.append((origen, parametros))
    return puntos


def main():
    """Lee los argumentos y busca, guarda o evalúa en test según lo que se pida."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("busqueda", nargs="?", help="prefijo como bus50")
    parser.add_argument("--pruebas", type=int, default=100, help="número de pruebas NUEVAS (por defecto 100)")
    parser.add_argument("--semilla", type=int, default=0)
    parser.add_argument("--sin-poda", action="store_true", help="evaluar todas las pruebas enteras")
    parser.add_argument("--nuevo", action="store_true", help="borrar el estudio guardado y empezar de cero")
    parser.add_argument("--solo-guardar", action="store_true", help="no buscar; rehacer CSV, JSON y figuras")
    parser.add_argument("--evaluar-test", action="store_true", help="evaluar la mejor configuración sobre test")
    parser.add_argument("--listar", action="store_true")
    args = parser.parse_args()

    if args.listar:
        for ruta in sorted(DIR_BUSQUEDAS.glob("bus*.py")):
            print(ruta.stem)
        return
    if not args.busqueda:
        parser.print_help()
        return

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    ruta = buscar_archivo(args.busqueda)
    nombre = ruta.stem

    # evaluación final en test, con la mejor configuración guardada
    if args.evaluar_test:
        salida, config = optimizacion.cargar_mejor(nombre)
        config["nombre"] = f"{nombre}_mejor"
        if salida.get("protocolo") != evaluacion.PROTOCOLO:
            raise RuntimeError(f"busquedas_optuna/mejores/{nombre}.json es de un protocolo anterior. "
                               f"Repite la búsqueda con: uv run python scripts/optimizar.py {nombre} --nuevo")
        config["descripcion"] = (f"Mejor configuración de Optuna ({salida['pruebas_completas']} pruebas, "
                                 f"Dice ajuste {salida['dice_cv']:.3f}, validación {salida['dice_val']:.3f})")
        evaluacion.ejecutar(config, conjunto="test", guardar_figuras=True)
        print(f"\nTabla: uv run python scripts/resumen.py --filtro {nombre}")
        return

    estudio = optimizacion.crear_estudio(nombre, semilla=args.semilla, podar=not args.sin_poda, nuevo=args.nuevo)

    if not args.solo_guardar:
        modulo = cargar_busqueda(ruta)
        espacio = modulo.espacio
        previas = len(estudio.trials)
        # los puntos de partida solo se meten al crear el estudio, para no repetirlos al reanudar
        if previas == 0 and getattr(modulo, "PUNTOS_DE_PARTIDA", []):
            puntos = preparar_puntos(modulo)
            for origen, parametros in puntos:
                estudio.enqueue_trial(parametros, skip_if_exists=True)
                print(f"  punto de partida ({origen}): {parametros}")
            print(f"{len(puntos)} punto(s) de partida en cola: se prueban primero\n")
        datos_mem = optimizacion.DatosEnMemoria()
        print(f"Búsqueda {nombre}: {previas} pruebas previas, {args.pruebas} nuevas "
              f"(validación cruzada sobre las imágenes de ajuste; ni la validación ni el test se usan)\n")

        def informar(estudio, prueba):
            """Muestra por pantalla el resultado de cada prueba al terminar."""
            if prueba.state == optuna.trial.TrialState.PRUNED:
                hechos = max(prueba.intermediate_values)
                estado = f"podada tras {hechos} fold{'s' if hechos > 1 else ''}"
            else:
                estado = f"Dice {prueba.value:.3f} ±{prueba.user_attrs.get('std_dice_folds', 0):.3f}"
            try:
                mejor = f"{estudio.best_value:.3f}"
            except ValueError:
                mejor = "-"
            print(f"  prueba {prueba.number:4d}  {estado:18s}  mejor {mejor}  {prueba.params}", flush=True)

        inicio = time.perf_counter()
        estudio.optimize(optimizacion.objetivo(espacio, datos_mem), n_trials=args.pruebas,
                         callbacks=[informar], gc_after_trial=False)
        print(f"\n{args.pruebas} pruebas en {time.perf_counter() - inicio:.0f} s")

    salida = optimizacion.guardar_resultados(estudio)
    m = salida["metricas_cv"]
    print(f"\nMejor prueba: {salida['mejor_prueba']}  Dice ajuste (media de los folds) {salida['dice_cv']:.3f} "
          f"± {m['std_dice_folds']:.3f} entre folds")
    print(f"  Dice validación (20 imágenes no vistas por Optuna): {salida['dice_val']:.3f}")
    print(f"  Dice por fold: {', '.join(f'{d:.3f}' for d in salida['dice_por_fold'])}")
    print(f"  IoU {m['media_iou']:.3f}  precisión {m['media_precision']:.3f}  recall {m['media_recall']:.3f}")
    print(f"  preprocesado:  {salida['config']['preprocesado']}")
    print(f"  modelo:        {salida['config']['modelo']}")
    print(f"  postprocesado: {salida['config']['postprocesado']}")
    print(f"\n{salida['pruebas_completas']} completas, {salida['pruebas_podadas']} podadas.")
    print(f"Figuras y CSV en resultados/optuna/{nombre}/ ; configuración en busquedas_optuna/mejores/{nombre}.json")
    print(f"Cuando no vayas a cambiar nada más: uv run python scripts/optimizar.py {nombre} --evaluar-test")


if __name__ == "__main__":
    main()

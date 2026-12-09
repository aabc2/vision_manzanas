"""Junta los resultados de los experimentos en una tabla y saca gráficas para compararlos.

Uso:
    uv run python scripts/resumen.py                  # todos los experimentos
    uv run python scripts/resumen.py --filtro exp01   # solo los que contengan "exp01"
    uv run python scripts/resumen.py --orden iou      # ordenar por otra métrica
    uv run python scripts/resumen.py --conjunto ajuste       # resultados en las 80 de ajuste
    uv run python scripts/resumen.py --conjunto validacion   # resultados en las 20 de validación
    uv run python scripts/resumen.py --busquedas      # tabla final: Dice en ajuste, validación y test
    uv run python scripts/resumen.py --antiguos       # mostrar también los de protocolos antiguos

Genera resultados/resumen.csv y resultados/figuras_memoria/comparativa_<métrica>.png.
Las métricas son la media por imagen ± desviación. En train y ajuste se añade la
desviación del Dice entre folds.

Con --busquedas se genera resultados/tabla_busquedas.csv, con una fila por búsqueda.
Por defecto solo salen los resultados del protocolo actual.
"""

import argparse
import csv
import json
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
# para poder importar src/ al lanzar el script desde la raíz
sys.path.insert(0, str(RAIZ))

from src import evaluacion, optimizacion, visualizacion  # noqa: E402

# métricas que salen en la tabla
METRICAS = ("dice", "iou", "precision", "recall", "exactitud", "especificidad")


def tabla_busquedas(filtro=None):
    """Crea la tabla final con el Dice de cada búsqueda en ajuste, validación y test.

    Lee los json de busquedas_optuna/mejores/ y, si existe, el resultado de test
    de cada búsqueda. La guarda en resultados/tabla_busquedas.csv y la muestra
    por pantalla, ordenada por el Dice de validación.

    Parámetros:
        filtro (str o None): si se indica, solo las búsquedas que contengan ese texto.
    """
    filas = []
    for ruta in sorted(optimizacion.DIR_MEJORES.glob("*.json")):
        with open(ruta, encoding="utf-8") as f:
            mejor = json.load(f)
        nombre = mejor["busqueda"]
        if filtro and filtro not in nombre:
            continue
        # las búsquedas de otro protocolo no son comparables y no salen
        if mejor.get("protocolo") != evaluacion.PROTOCOLO:
            print(f"  (se omite {nombre}: es de un protocolo anterior; repite la búsqueda con --nuevo)")
            continue
        # el test solo existe si se ha lanzado --evaluar-test
        test = None
        ruta_test = evaluacion.DIR_RESULTADOS / f"{nombre}_mejor" / "resumen.json"
        if ruta_test.exists():
            with open(ruta_test, encoding="utf-8") as f:
                resumen_test = json.load(f)
            if resumen_test.get("protocolo") == evaluacion.PROTOCOLO:
                test = resumen_test["resumen"]
        filas.append({
            "busqueda": nombre,
            "modelo": mejor["config"]["modelo"][0],
            "dice_ajuste": mejor["dice_cv"],
            "std_folds_ajuste": mejor["metricas_cv"]["std_dice_folds"],
            "dice_validacion": mejor["dice_val"],
            "dice_test": test["media_dice"] if test else None,
            "iou_test": test["media_iou"] if test else None,
            "precision_test": test["media_precision"] if test else None,
            "recall_test": test["media_recall"] if test else None,
        })
    if not filas:
        print("No hay búsquedas del protocolo actual. Lanza antes: uv run python scripts/optimizar.py <busqueda>")
        return
    filas.sort(key=lambda f: f["dice_validacion"], reverse=True)

    ruta_csv = evaluacion.DIR_RESULTADOS / "tabla_busquedas.csv"
    with open(ruta_csv, "w", newline="", encoding="utf-8") as f:
        escritor = csv.DictWriter(f, fieldnames=list(filas[0]))
        escritor.writeheader()
        for fila in filas:
            escritor.writerow({k: (f"{v:.4f}" if isinstance(v, float) else v) for k, v in fila.items()})

    def numero(v):
        """Da formato a un número, o pone un guion si no hay valor."""
        return f"{v:.3f}" if v is not None else "  -  "

    ancho = max(len(f["busqueda"]) for f in filas)
    print(f"\n{'búsqueda':<{ancho}}  {'ajuste (80)':>15}  {'validación (20)':>15}  {'test':>6}")
    for f in filas:
        print(f"{f['busqueda']:<{ancho}}  {numero(f['dice_ajuste'])} ±{f['std_folds_ajuste']:.3f}  "
              f"{numero(f['dice_validacion']):>15}  {numero(f['dice_test']):>6}")
    print(f"\nDice medio por imagen. Ordenado por validación. Tabla en {ruta_csv.relative_to(RAIZ)}")
    if any(f["dice_test"] is None for f in filas):
        print("(- = aún sin evaluar en test: uv run python scripts/optimizar.py <busqueda> --evaluar-test)")


def main():
    """Lee los argumentos y saca la tabla de experimentos o la de búsquedas."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--filtro", default=None, help="solo experimentos cuyo nombre contenga este texto")
    parser.add_argument("--orden", default="dice", choices=METRICAS, help="métrica para ordenar (por defecto dice)")
    parser.add_argument("--conjunto", default="test", choices=["test", "validacion", "ajuste", "train"],
                        help="solo resultados de este conjunto (por defecto test)")
    parser.add_argument("--antiguos", action="store_true",
                        help="incluir resultados de protocolos anteriores")
    parser.add_argument("--busquedas", action="store_true",
                        help="tabla final de las búsquedas de Optuna: Dice en ajuste, validación y test")
    args = parser.parse_args()

    if args.busquedas:
        tabla_busquedas(args.filtro)
        return

    # solo los resultados del conjunto pedido y, si no se usa --antiguos, del protocolo actual
    todos = [r for r in evaluacion.cargar_resumenes() if r["conjunto"] == args.conjunto]
    resumenes = [r for r in todos if args.antiguos or r.get("protocolo") == evaluacion.PROTOCOLO]
    ocultos = len(todos) - len(resumenes)
    if args.filtro:
        resumenes = [r for r in resumenes if args.filtro in r["nombre"]]
    if not resumenes:
        print("No hay resultados. Ejecuta antes algún experimento con scripts/ejecutar.py")
        if ocultos:
            print(f"({ocultos} resultado(s) de protocolos anteriores ocultos; usa --antiguos para verlos)")
        return
    # la columna de folds solo sale si todos los resultados la tienen
    con_folds = all("std_dice_folds" in r["resumen"] for r in resumenes)
    resumenes.sort(key=lambda r: r["resumen"][f"media_{args.orden}"], reverse=True)

    # tabla csv
    ruta_csv = evaluacion.DIR_RESULTADOS / ("resumen.csv" if not args.filtro else f"resumen_{args.filtro}.csv")
    with open(ruta_csv, "w", newline="", encoding="utf-8") as f:
        escritor = csv.writer(f)
        cabecera = ["experimento", "modelo", "preprocesado", "postprocesado", "escala", "n_imagenes"]
        for m in METRICAS:
            cabecera += [f"{m}_media", f"{m}_std"]
        extra = ["dice_std_entre_folds", "dice_por_fold"] if con_folds else []
        escritor.writerow(cabecera + ["tiempo_s_imagen"] + extra)
        for r in resumenes:
            s = r["resumen"]
            fila = [r["nombre"], r["modelo"], r["preprocesado"], r["postprocesado"], r["escala"], s["n_imagenes"]]
            for m in METRICAS:
                fila += [f"{s[f'media_{m}']:.4f}", f"{s[f'std_{m}']:.4f}"]
            fila.append(f"{s['tiempo_medio_s']:.3f}")
            if con_folds:
                fila += [f"{s['std_dice_folds']:.4f}", " ".join(f"{d:.4f}" for d in s["dice_por_fold"])]
            escritor.writerow(fila)

    # tabla por pantalla
    ancho = max(len(r["nombre"]) for r in resumenes)
    columna_folds = f"  {'folds':>6}" if con_folds else ""
    print(f"\n{'experimento':<{ancho}}  {'dice':>13}{columna_folds}  {'iou':>13}  {'precisión':>9}  "
          f"{'recall':>7}  {'s/img':>6}")
    for r in resumenes:
        s = r["resumen"]
        folds = f"  ±{s['std_dice_folds']:.3f}" if con_folds else ""
        print(f"{r['nombre']:<{ancho}}  {s['media_dice']:.3f} ± {s['std_dice']:.3f}{folds}  "
              f"{s['media_iou']:.3f} ± {s['std_iou']:.3f}  {s['media_precision']:>9.3f}  "
              f"{s['media_recall']:>7.3f}  {s['tiempo_medio_s']:>6.2f}")

    # figuras
    sufijo = f"_{args.filtro}" if args.filtro else ""
    etiquetas = [r["nombre"] for r in resumenes]
    for m in ("dice", "iou"):
        fig = visualizacion.figura_barras(
            etiquetas,
            [r["resumen"][f"media_{m}"] for r in resumenes],
            [r["resumen"][f"std_{m}"] for r in resumenes],
            metrica=m,
        )
        visualizacion.guardar(fig, evaluacion.DIR_RESULTADOS / "figuras_memoria" / f"comparativa_{m}{sufijo}.png")

    print(f"\nTabla en {ruta_csv.relative_to(RAIZ)} y figuras en resultados/figuras_memoria/")
    if ocultos:
        print(f"({ocultos} resultado(s) de protocolos anteriores ocultos; usa --antiguos para verlos)")


if __name__ == "__main__":
    main()

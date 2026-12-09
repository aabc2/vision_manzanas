# Segmentación de manzanas mediante visión por computador

Proyecto de detección y segmentación de manzanas en imágenes de entornos agrícolas mediante técnicas clásicas de visión por computador.

Se implementan diferentes algoritmos de segmentación en Python y OpenCV, organizados en un pipeline modular que permite aplicar técnicas de preprocesamiento y postprocesamiento, optimizar hiperparámetros y evaluar los resultados obtenidos.

## Autores

| Autor | Métodos |
|---|---|
| Stefania Bianchi Morales | Umbralización global y Watershed |
| Ángel Adrián Bustios Cansino | Otsu y crecimiento de regiones |
| Linxi Jiang | Umbralización adaptativa y K-means |

## Instalación

Las dependencias del proyecto se gestionan mediante [uv](https://docs.astral.sh/uv/).

Desde la raíz del repositorio:

```bash
uv sync
```

Este comando crea el entorno virtual del proyecto e instala las dependencias definidas en `pyproject.toml`, utilizando las versiones fijadas en `uv.lock`.

## Dataset

El proyecto utiliza 100 imágenes de desarrollo (`train`) y 30 imágenes de evaluación (`test`), junto con sus correspondientes máscaras binarias de referencia.

La estructura de directorios esperada es:

```text
data/
├── train/
│   ├── imagenes/
│   └── mascaras/
└── test/
    ├── imagenes/
    └── mascaras/
```

Los archivos del dataset no se incluyen en el repositorio.

## Protocolo de evaluación

Las 100 imágenes de `train` están repartidas en 5 folds fijos de 20 imágenes, guardados en `src/particion.json` para que todos los métodos usen el mismo reparto:

| Conjunto | Imágenes | Uso |
|---|---|---|
| Ajuste | 80 (folds 0-3) | Elegir los hiperparámetros con validación cruzada de 4 folds |
| Validación | 20 (fold 4) | Medir una sola vez la mejor configuración, con imágenes no vistas |
| Test | 30 | Resultado final, evaluado una sola vez al terminar |

Los métodos no se entrenan: en cada fold solo se segmentan las imágenes y se calculan las métricas. La métrica principal es el Dice (equivalente al F1 a nivel de píxel), ya que la exactitud no es informativa cuando el fondo ocupa alrededor del 95 % de la imagen.

## Estructura del proyecto

```text
vision_manzanas/
├── data/                    Imágenes y máscaras
├── src/
│   ├── preprocesado/        Procesamiento de imágenes
│   ├── modelos/             Algoritmos de segmentación
│   ├── postprocesado.py     Refinamiento de máscaras
│   ├── datos.py             Carga del dataset y reparto en folds
│   ├── particion.json       Folds fijos de train
│   ├── evaluacion.py        Pipeline de evaluación
│   ├── optimizacion.py      Optimización con Optuna
│   ├── metricas.py          Cálculo de métricas
│   └── visualizacion.py     Figuras
├── experimentos_rejilla/    Búsqueda en rejilla (grid search)
├── busquedas_optuna/        Búsquedas de hiperparámetros con Optuna
│   └── mejores/             Mejor configuración de cada búsqueda
├── scripts/                 Scripts de ejecución y análisis
├── resultados/              Resultados de segmentación
├── memoria/                 Documentación del proyecto
└── pyproject.toml           Dependencias y configuración
```

## Métodos de segmentación

Se han implementado seis métodos de segmentación:

- Umbralización global
- Watershed
- Otsu
- Crecimiento de regiones
- Umbralización adaptativa
- K-means

Cada método dispone de una implementación independiente en `src/modelos/`, integrada en el pipeline común de evaluación. Todos prueban los mismos cuatro preprocesados (P0 a P3, en `src/preprocesado/variantes.py`).

## Ejecución

El trabajo se ha hecho en dos pasos: primero una búsqueda en rejilla como exploración inicial y después una búsqueda con Optuna.

### Búsqueda en rejilla

Cada método tiene tres fases en `experimentos_rejilla/`: parámetros del modelo (`expX0`), preprocesado (`expX1`) y postprocesado (`expX2`).

Listado de experimentos disponibles:

```bash
uv run python scripts/ejecutar.py --listar
```

Ejecución de una fase con validación cruzada sobre las imágenes de ajuste:

```bash
uv run python scripts/ejecutar.py exp50 --conjunto ajuste
```

Tabla comparativa de los resultados:

```bash
uv run python scripts/resumen.py --conjunto ajuste
```

### Optimización con Optuna

Cada búsqueda de `busquedas_optuna/` define los rangos de hiperparámetros que puede probar Optuna. Algunos métodos tienen una segunda ronda (`_ronda2`) que amplía o ajusta los rangos según los resultados de la primera.

Listado de búsquedas disponibles:

```bash
uv run python scripts/optimizar.py --listar
```

Ejecución de una búsqueda con 150 pruebas:

```bash
uv run python scripts/optimizar.py bus50 --pruebas 150
```

Al terminar, la mejor configuración se mide automáticamente en las 20 imágenes de validación y se guarda en `busquedas_optuna/mejores/`.

### Evaluación final

Evaluación de la mejor configuración sobre el conjunto de test (una sola vez, con la ronda final de cada método):

```bash
uv run python scripts/optimizar.py bus51 --evaluar-test
```

Tabla final con el Dice de cada búsqueda en ajuste, validación y test:

```bash
uv run python scripts/resumen.py --busquedas
```

## Resultados

Dice medio por imagen de la ronda final de cada método:

| Método | Búsqueda | Ajuste (80) | Validación (20) | Test (30) |
|---|---|---|---|---|
| Umbralización adaptativa | `bus51_adaptativa_ronda2` | 0.589 | 0.581 | 0.327 |
| Otsu | `bus30_otsu_ronda1` | 0.534 | 0.550 | 0.256 |
| Crecimiento de regiones | `bus41_regiones_ronda2` | 0.568 | 0.580 | 0.224 |
| Watershed | `bus20_watershed` | 0.528 | 0.534 | 0.222 |
| K-means | `bus61_kmeans_ronda2` | 0.641 | 0.619 | 0.191 |
| Umbralización global | `bus10_global` | 0.528 | 0.528 | 0.175 |

La tabla completa se genera en `resultados/tabla_busquedas.csv`.

Cada carpeta de evaluación contiene:

```text
resultados/
├── <busqueda>_mejor/               evaluación en test
│   ├── metricas.csv                una fila por imagen
│   ├── resumen.json                configuración y métricas medias
│   ├── mascaras/                   máscaras predichas
│   └── figuras/                    original, referencia, predicción y superposición
├── <busqueda>_mejor__validacion/   evaluación en validación
└── optuna/<busqueda>/              pruebas de Optuna y figuras de la búsqueda
```

La descripción de la metodología experimental, el análisis comparativo de los algoritmos y la discusión de los resultados se desarrollan en la memoria del proyecto.
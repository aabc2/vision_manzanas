# Segmentación de manzanas mediante visión por computador

Proyecto de detección y segmentación de manzanas en imágenes de entornos agrícolas mediante técnicas clásicas de visión por computador.

Se implementan diferentes algoritmos de segmentación en Python y OpenCV, organizados en un pipeline modular que permite aplicar técnicas de preprocesamiento y postprocesamiento, optimizar hiperparámetros y evaluar los resultados obtenidos.

## Instalación

Las dependencias del proyecto se gestionan mediante [uv](https://docs.astral.sh/uv/).

Desde la raíz del repositorio:

```bash
uv sync
```

Este comando crea el entorno virtual del proyecto e instala las dependencias definidas en `pyproject.toml`, utilizando las versiones fijadas en `uv.lock`.

## Dataset

El proyecto utiliza 100 imágenes de desarrollo y 30 imágenes de evaluación, junto con sus correspondientes máscaras binarias de referencia.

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

## Estructura del proyecto

```text
vision_manzanas/
├── data/                 Imágenes y máscaras
├── src/
│   ├── preprocesado/     Procesamiento de imágenes
│   ├── modelos/          Algoritmos de segmentación
│   ├── postprocesado.py  Refinamiento de máscaras
│   ├── datos.py          Carga del dataset
│   ├── evaluacion.py     Pipeline de evaluación
│   ├── optimizacion.py   Optimización con Optuna
│   └── metricas.py       Cálculo de métricas
├── experimentos/         Configuraciones experimentales
├── busquedas_optuna/     Búsquedas de hiperparámetros
├── scripts/              Scripts de ejecución y análisis
├── resultados/           Resultados de segmentación
├── memoria/              Documentación del proyecto
└── pyproject.toml        Dependencias y configuración
```

## Métodos de segmentación

Se han implementado seis métodos de segmentación:

- Umbralización global
- Watershed
- Otsu
- Crecimiento de regiones
- Umbralización adaptativa
- K-means

Cada método dispone de una implementación independiente en `src/modelos/`, integrada en el pipeline común de evaluación.

## Ejecución

El proyecto permite realizar experimentos con configuraciones definidas previamente y optimizar hiperparámetros mediante Optuna.

### Experimentos

Listado de experimentos disponibles:

```bash
uv run python scripts/ejecutar.py --listar
```

Ejecución de un conjunto de experimentos:

```bash
uv run python scripts/ejecutar.py exp10 --conjunto train
```

### Optimización con Optuna

Listado de búsquedas disponibles:

```bash
uv run python scripts/optimizar.py --listar
```

Ejecución de una búsqueda con 100 pruebas:

```bash
uv run python scripts/optimizar.py bus10 --pruebas 100
```

Los hiperparámetros se optimizan sobre el conjunto de desarrollo.

### Evaluación final

Evaluación de la mejor configuración sobre el conjunto de test:

```bash
uv run python scripts/optimizar.py bus10 --evaluar-test
```

Las configuraciones experimentales se encuentran en `experimentos/`, las búsquedas de hiperparámetros en `busquedas_optuna/` y los resultados generados en `resultados/`.

## Resultados

Los resultados incluyen métricas de evaluación, máscaras predichas y visualizaciones comparativas.

Cada carpeta de evaluación contiene:

```text
resultados/
└── nombre_busqueda_mejor/
    ├── metricas.csv
    ├── resumen.json
    ├── mascaras/
    └── figuras/
```

Las mejores configuraciones de hiperparámetros se almacenan en `busquedas_optuna/mejores/`.

La descripción de la metodología experimental, el análisis comparativo de los algoritmos y la discusión de los resultados se desarrollan en la memoria del proyecto.
"""Preprocesado común a todos los métodos del proyecto.

Cada paso recibe una imagen BGR uint8 y devuelve otra BGR uint8 del mismo
tamaño, así se pueden encadenar en cualquier orden.

Los cambios de espacio de color (color.py) y de tamaño (geometria.redimensionar)
no forman parte de la cadena de pasos, porque devuelven otro tipo de imagen.
Los usan directamente los modelos y la evaluación.
"""

from .color import a_gris, canal, convertir
from .geometria import redimensionar
from .pipeline_preprocesado import PASOS, aplicar, describir

# lo que se puede importar directamente con from src.preprocesado import ...
__all__ = ["PASOS", "aplicar", "describir", "canal", "convertir", "a_gris", "redimensionar"]
# Reconocimiento e Identificación Automática de Constelaciones en Fotografía Nocturna

**Proyecto de Procesamiento de Imagen Digital (PID)**  
Grado en Ingeniería Informática – Tecnologías Informáticas | Escuela Técnica Superior de Ingeniería Informática (Universidad de Sevilla)  
Curso 2026/2027 — **Grupo 1**

* **Autores:**
  * Daniel de la Rosa Fernández
  * Hugo Vargas Rodríguez de Molina
  * Inés Shanlu Rodríguez García

---

## Descripción del proyecto

Este proyecto implementa un sistema completo de identificación automática de constelaciones en fotografías del cielo nocturno basado exclusivamente en **técnicas clásicas de procesamiento de imagen y optimización**, sin entrenamiento de modelos de aprendizaje automático.

Tomando como punto de partida el trabajo *Constellation Recognition on Digital Images* (Molnár & Kiss, 2023), el sistema sigue una arquitectura modular en cuatro etapas:

1. **Construcción del dataset:** Recorte determinista (mediante hash MD5 por imagen original para evitar fugas entre entrenamiento y prueba) de las anotaciones COCO del dataset *Stars and constellation* (15 constelaciones).
2. **Preprocesado y extracción de estrellas:** Conversión a escala de grises, filtro de mediana $3\times 3$, transformación *top-hat* blanco con elemento estructurante elíptico, binarización con umbral adaptativo, etiquetado de componentes conexas (8 vecinos) y filtrado geométrico (área, relación de aspecto y compacidad) para obtener una nube ordenada de estrellas $(x, y, \text{brillo})$. Incluye además la implementación del método original del artículo como línea base comparativa.
3. **Emparejamiento (*Matching*):** Ajuste de plantillas de referencia mediante transformaciones de similitud (traslación, rotación y escala) optimizadas con el **método de Nelder-Mead** y evaluadas con el **algoritmo húngaro** con distancias truncadas ($\tau = 0,5 \cdot \text{escala}$), precedido de una búsqueda gruesa de 72 arranques y un filtrado en tres fases.
4. **Visualización (*Overlay*):** Renderizado sobre la imagen original de las estrellas detectadas, las líneas de unión y la etiqueta de cada constelación mediante mezcla alfa (*alpha blending*).

---

## Estructura del repositorio

```text
constellations-detection-pid/
├── data/
│   └── dataset.zip                              # Dataset original en formato COCO (sin modificar)
├── src/
│   ├── prepare_dataset/
│   │   └── prepare_dataset.py                   # Generación reproducible de recortes de referencia y testing
│   ├── preprocesado/
│   │   ├── preprocessing.py                     # Preprocesado propio (mediana + top-hat + componentes conexas)
│   │   ├── articulo_preprocessing.py            # Preprocesado de referencia del artículo base (Otsu + contornos)
│   │   └── testing.py                           # Comparativa visual paso a paso entre ambos preprocesados
│   ├── matching/
│   │   ├── matching.py                          # Motor de emparejamiento (búsqueda gruesa, Nelder-Mead y húngaro)
│   │   ├── evaluar_matching.py                  # Evaluación cuantitativa en paralelo sobre el conjunto de testing
│   │   └── clasificar_imagen.py                 # Clasificación de extremo a extremo sobre un recorte individual
│   └── overlay/
│       ├── constellation_overlay.py             # Lógica de dibujo y grafo de vecino más cercano
│       └── overlay_constellations.py            # CLI para anotar imágenes desde anotaciones COCO
├── .gitignore
├── README.md
└── requirements.txt
```

---

## Instalación

El proyecto está desarrollado en **Python 3.13**. Desde la raíz del repositorio, instala las dependencias (`opencv-python`, `numpy`, `scipy`, etc.):

```bash
pip install -r requirements.txt
```

---

## Guía de uso

Todos los comandos siguientes deben ejecutarse desde la **raíz del repositorio**.

### 1. Construcción del dataset procesado

Descomprime `data/dataset.zip` de forma temporal, recorta las regiones anotadas y genera `data/processed/reference/`, `data/processed/testing/` y `data/processed/index.csv`:

```bash
# Configuración con las 30 mejores referencias por constelación (rápida)
python src/prepare_dataset/prepare_dataset.py --input data/dataset.zip --out data/processed --exclude moon --top-k 30 --ref-min-stars 3

# Configuración completa con todas las plantillas de referencia válidas (3.948 plantillas)
python src/prepare_dataset/prepare_dataset.py --input data/dataset.zip --out data/processed --exclude moon --top-k 9999 --ref-min-stars 3
```

### 2. Clasificación de una imagen individual

Permite ejecutar el sistema completo (preprocesado + matching + visualización) sobre un recorte individual donde aparezca una constelación:

```bash
# Clasificación básica mostrando el ranking top-3 y los tiempos por consola
python src/matching/clasificar_imagen.py <ruta_imagen.jpg>

# Guardando la imagen anotada (círculos verdes: estrellas detectadas; puntos rojos: plantilla ajustada)
python src/matching/clasificar_imagen.py <ruta_imagen.jpg> --salida resultado.jpg

# Usando el preprocesado del artículo base y forzando el recálculo de la caché de referencias
python src/matching/clasificar_imagen.py <ruta_imagen.jpg> --metodo articulo --sin-cache
```

*(Nota: En la primera ejecución se genera el archivo de caché `data/processed/cache_referencias_<metodo>.pkl` para acelerar las siguientes consultas).*

### 3. Evaluación cuantitativa del matching

Ejecuta la evaluación completa en paralelo sobre los recortes de `testing/` y guarda los resultados detallados en `data/processed/resultados_matching_<metodo>.csv`:

```bash
# Evaluación completa con nuestro preprocesado (1.793 recortes)
python src/matching/evaluar_matching.py --data data/processed --metodo nuestro

# Evaluación completa con el preprocesado del artículo
python src/matching/evaluar_matching.py --data data/processed --metodo articulo

# Evaluación sobre una muestra reproducible de 600 recortes (usada en los barridos de parámetros)
python src/matching/evaluar_matching.py --data data/processed --metodo nuestro --limit 600 --seed 42
```

### 4. Comparativa visual del preprocesado

Genera la tabla comparativa de etapas intermedias (`test/tabla_comparativa.png`) entre nuestro preprocesado y el del artículo:

```bash
python src/preprocesado/testing.py
```

### 5. Dibujo de constelaciones sobre imagen completa (COCO)

Superpone las figuras y nombres de las constelaciones sobre una fotografía del cielo nocturno a partir de sus anotaciones COCO:

```bash
python -m src.overlay.overlay_constellations --image <imagen.jpg> --annotations <_annotations.coco.json> --output <salida.jpg>
```

---

## Resumen de resultados experimentales

Sobre el conjunto completo de prueba (**1.793 recortes** de 15 clases, sin fugas de imágenes originales respecto a referencia):

| Configuración | Recortes válidos ($\ge 3$ estrellas) | Acierto Top-1 (válidos) | Acierto Top-1 (total) | Acierto Top-3 (válidos) | Recall candidatas |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Nuestro preprocesado (todas las ref.)** | 1.640 | **87,9 %** | **80,4 %** | **92,3 %** | **96,5 %** |
| **Preprocesado artículo (todas las ref.)** | 1.678 | 83,1 % | 77,8 % | 89,6 % | 95,1 % |
| **Nuestro preprocesado (30 ref./clase)** | 1.640 | 65,7 % | 60,1 % | 78,0 % | 88,9 % |

* **Calibración de confianza:** Rechazando predicciones con margen relativo $(e_2 - e_1)/e_2 < 0,2$, el acierto asciende al **97,4 %** manteniendo una cobertura del **78,7 %** de los recortes válidos.

---

## Referencias y licencia de datos

* **Artículo base:** Z. Molnár y D. Kiss, *"Constellation Recognition on Digital Images"*, IEEE 17th International Symposium on Applied Computational Intelligence and Informatics (SACI), 2023, pp. 443–447.
* **Dataset:** ShilpiPyxeda, *Stars and constellation Computer Vision Dataset*, Roboflow Universe, 2024 (Licencia **CC BY 4.0**). Disponible en: https://universe.roboflow.com/shilpipyxeda/stars-and-constellation

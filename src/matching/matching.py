from __future__ import annotations

import math
import pickle
from pathlib import Path
from typing import Any

import numpy as np
# linear_sum_assignment: resuelve el problema de asignación 1 a 1 (algoritmo húngaro)
# minimize: optimizador numérico que usaremos con el método Nelder-Mead
from scipy.optimize import linear_sum_assignment, minimize
# cdist: calcula todas las distancias euclídeas entre dos nubes de puntos de golpe (en C, muy rápido)
from scipy.spatial.distance import cdist

# Importamos ambos métodos de preprocesado y sus excepciones personalizadas
from src.preprocesado.articulo_preprocessing import (
    EstrellasInsuficientesError as ArticuloEstrellasInsuficientesError,
    preprocessing_articulo,
)
from src.preprocesado.preprocessing import EstrellasInsuficientesError, preprocessing

# ===========================================================================
# CONSTANTES GLOBALES DE CONFIGURACIÓN
# ===========================================================================

# Límites permitidos para el cambio de tamaño respecto a la escala inicial estimada (s0).
# Evita que Nelder-Mead encoja la constelación a un punto (0.35x) o la estire demasiado (2.8x).
RANGO_ESCALA = (0.35, 2.8)

# Multiplicadores de escala que probamos inicialmente en la búsqueda gruesa:
# un poco más pequeña (0.7x), tamaño estimado (1.0x) y un poco más grande (1.4x).
FACTORES_ESCALA = (0.7, 1.0, 1.4)

# Mínimo absoluto de estrellas necesarias: con menos de 3 puntos no se puede
# fijar de forma única una rotación y escala en el plano 2D.
N_MIN_ESTRELLAS = 3

# Agrupamos las excepciones de ambos métodos en una tupla para capturarlas
# cómodamente con un solo bloque `except ErrorEstrellasInsuficientes:`.
ErrorEstrellasInsuficientes = (
    EstrellasInsuficientesError,
    ArticuloEstrellasInsuficientesError,
)


# ---------------------------------------------------------------------------
# 1. EXTRACCIÓN DE ESTRELLAS Y CARGA DE REFERENCIAS
# ---------------------------------------------------------------------------

def extraer_estrellas(ruta: str | Path, metodo: str = "nuestro") -> np.ndarray:
    """
    Lee una imagen y devuelve una matriz (N, 3) donde cada fila es [x, y, brillo].
    Permite elegir entre nuestro preprocesado morfológico ('nuestro') o el del artículo ('articulo').
    """
    # Tabla de configuración por método:
    # (función_a_llamar, excepción_que_lanza, params_intento_normal, params_intento_rescate)
    config = {
        "nuestro": (
            preprocessing,
            EstrellasInsuficientesError,
            {"umbral_min": 5},                       # En intento normal permitimos bajar umbral hasta 5
            {"umbral_min": 6, "area_min": 2},        # En rescate mantenemos área >= 2 para evitar ruido de 1 px
        ),
        "articulo": (
            preprocessing_articulo,
            ArticuloEstrellasInsuficientesError,
            {},
            {},
        ),
    }

    # Validamos que el usuario no haya pasado un nombre de método inventado
    if metodo not in config:
        raise ValueError(f"Método desconocido: {metodo!r} (usa 'nuestro' o 'articulo')")

    funcion, error_clase, params_normal, params_rescate = config[metodo]

    try:
        # INTENTO 1 (Ideal): Buscamos entre 8 y 15 estrellas para tener mucha información geométrica
        return funcion(str(ruta), "", n_min=8, n_max=15, testing=False, **params_normal)
    except error_clase:
        # INTENTO 2 (Rescate): Si la imagen es muy tenue y no llega a 8 estrellas,
        # relajamos la exigencia al mínimo absoluto (3 estrellas) para no descartar el recorte
        return funcion(str(ruta), "", n_min=N_MIN_ESTRELLAS, n_max=15, testing=False, **params_rescate)


def cargar_referencias(
    dir_referencias: str | Path,
    *,
    metodo: str = "nuestro",
    cache_path: str | Path | None = None,
    verbose: bool = False,
) -> dict[str, list[np.ndarray]]:
    """
    Recorre las carpetas de referencia (una carpeta por constelación), extrae las estrellas
    de cada imagen y devuelve un diccionario: {'orion': [matriz_1, matriz_2, ...], ...}.
    Si se indica `cache_path`, guarda/lee el resultado en disco para no recalcularlo cada vez.
    """
    # 1. Si ya existe el archivo de caché en disco, lo cargamos directamente y terminamos
    if cache_path is not None and Path(cache_path).exists():
        with open(cache_path, "rb") as f:
            return pickle.load(f)

    # 2. Si no hay caché, recorremos todas las subcarpetas de constelaciones en orden alfabético
    base: dict[str, list[np.ndarray]] = {}
    for carpeta in sorted(Path(dir_referencias).iterdir()):
        if not carpeta.is_dir():
            continue  # Ignoramos archivos sueltos que no sean carpetas de constelación

        # Procesamos cada imagen .jpg dentro de la carpeta de esa constelación
        for img in sorted(carpeta.glob("*.jpg")):
            try:
                estrellas = extraer_estrellas(img, metodo=metodo)
                # Añadimos la matriz de estrellas a la lista de plantillas de esa constelación
                base.setdefault(carpeta.name, []).append(estrellas)
            except ErrorEstrellasInsuficientes:
                # Si una foto de referencia tiene menos de 3 estrellas válidas, la descartamos
                if verbose:
                    print(f"[AVISO] Referencia descartada (pocas estrellas): {img}")

    # 3. Guardamos el diccionario precalculado en disco para futuras ejecuciones
    if cache_path is not None:
        Path(cache_path).parent.mkdir(parents=True, exist_ok=True)
        with open(cache_path, "wb") as f:
            pickle.dump(base, f)

    return base


# ---------------------------------------------------------------------------
# 2. GEOMETRÍA Y FUNCIÓN DE COSTE
# ---------------------------------------------------------------------------

def _resumir_nube(stars: np.ndarray) -> tuple[np.ndarray, np.ndarray, float] | None:
    """
    Extrae las propiedades geométricas básicas de una nube de estrellas:
      - xy: coordenadas 2D de forma (N, 2)
      - centro: punto central (usando la mediana para que estrellas intrusas no lo desvíen)
      - escala: radio característico (distancia mediana de las estrellas al centro)
    Devuelve None si la nube no es válida (< 3 estrellas o todas apiladas en el mismo punto).
    """
    # Descartamos la 3ª columna (brillo) y nos quedamos solo con (x, y)
    xy = np.asarray(stars, dtype=float)[:, :2]
    if len(xy) < N_MIN_ESTRELLAS:
        return None

    # Usamos la mediana en lugar de la media porque es mucho más robusta frente a
    # estrellas vecinas que se hayan colado en los bordes del recorte
    centro = np.median(xy, axis=0)

    # Calculamos la distancia euclídea de cada estrella al centro y tomamos su mediana
    # como medida de "tamaño" o dispersión de la constelación
    escala = float(np.median(np.linalg.norm(xy - centro, axis=1)))
    if escala < 1e-6:
        return None  # Evitamos divisiones por cero si todas las estrellas estuvieran juntas

    return xy, centro, escala


def transformar_puntos(
    puntos: np.ndarray,
    params: np.ndarray,
    centro_ref: np.ndarray,
    centro_obj: np.ndarray,
) -> np.ndarray:
    """
    Aplica una transformación de semejanza 2D a una nube de puntos:
      1. Centra los puntos respecto a `centro_ref`
      2. Los rota un ángulo `alpha` (en radianes)
      3. Los escala uniformemente un factor `k = exp(log_s)`
      4. Los lleva sobre `centro_obj` y aplica el desplazamiento fino `(tx, ty)`
    """
    tx, ty, alpha, log_s = params

    # Trabajamos con log_s en el optimizador para garantizar que k = exp(log_s) siempre sea > 0
    k = math.exp(log_s)
    cos_a, sin_a = math.cos(alpha), math.sin(alpha)

    # Matriz de rotación 2D estándar multiplicada por el factor de escala k
    matriz_rot = np.array([[cos_a, -sin_a], [sin_a, cos_a]]) * k

    # Trasladamos al origen -> rotamos y escalamos -> llevamos al centro destino + ajuste (tx, ty)
    centrados = puntos - centro_ref
    return centrados @ matriz_rot.T + centro_obj + np.array([tx, ty])


def _coste(
    params: np.ndarray,
    ref_xy: np.ndarray,
    obj_xy: np.ndarray,
    centro_ref: np.ndarray,
    centro_obj: np.ndarray,
    escala_obj: float,
    tau: float,
) -> float:
    """
    Función objetivo que minimiza Nelder-Mead. Mide qué tan mal encaja la plantilla
    transformada con `params` sobre las estrellas detectadas en la imagen de test.
    """
    # 1. Movemos las estrellas de la plantilla de referencia según los 4 parámetros actuales
    pts = transformar_puntos(ref_xy, params, centro_ref, centro_obj)

    # 2. Calculamos la matriz de distancias (M x N) entre cada estrella transformada y cada detectada.
    # Truncamos cualquier distancia superior a `tau` (np.minimum): así, si en la foto de test
    # hay estrellas de fondo lejanas que no pertenecen a la constelación, su error queda acotado
    # a `tau` y no arruina toda la alineación.
    distancias = np.minimum(cdist(pts, obj_xy), tau)

    # 3. Algoritmo húngaro (linear_sum_assignment): encuentra el emparejamiento 1 a 1
    # que minimiza la suma total de distancias sin asignar dos estrellas a la misma pareja
    filas, cols = linear_sum_assignment(distancias)

    # 4. Penalización simétrica por diferencia de tamaño entre nubes:
    # cada estrella que sobra o falta (sin pareja) suma `tau` al error. Esto evita que
    # plantillas con muy pocas estrellas tengan ventaja injusta frente a las grandes.
    estrellas_sin_pareja = abs(len(ref_xy) - len(obj_xy))
    error_total = distancias[filas, cols].sum() + tau * estrellas_sin_pareja

    # 5. Normalizamos dividiendo por el número máximo de estrellas y por `escala_obj`
    # para que el error sea adimensional e independiente de la resolución de la foto
    return float(error_total / (max(len(ref_xy), len(obj_xy)) * escala_obj))


# ---------------------------------------------------------------------------
# 3. BÚSQUEDA EN REJILLA Y OPTIMIZACIÓN NELDER-MEAD
# ---------------------------------------------------------------------------

def _simplex_inicial(x0: np.ndarray, limites: list, escala_obj: float) -> np.ndarray:
    """
    Nelder-Mead en 4 dimensiones necesita un polítopo (símplex) de 5 vértices iniciales.
    Por defecto SciPy crea un símplex minúsculo que tarda muchas iteraciones en abrirse;
    aquí construimos los 5 vértices con pasos proporcionales a la escala del problema.
    """
    # Tamaño del paso inicial para cada parámetro:
    # [0.25*escala en X, 0.25*escala en Y, 0.4 rad (~23°) en giro, 0.2 en log-escala]
    pasos = np.array([0.25 * escala_obj, 0.25 * escala_obj, 0.4, 0.2])

    # Convertimos las tuplas de límites en arrays numéricos (-inf / +inf cuando no hay límite)
    minimos = np.array([-np.inf if b[0] is None else b[0] for b in limites])
    maximos = np.array([np.inf if b[1] is None else b[1] for b in limites])

    # El primer vértice es el propio punto inicial x0
    vertices = [x0.copy()]

    # Generamos los otros 4 vértices perturbando una coordenada cada vez
    for i in range(4):
        vertice = x0.copy()
        vertice[i] += pasos[i]
        # Si al sumar el paso nos pasamos del límite superior, restamos el paso hacia el otro lado
        if vertice[i] > maximos[i]:
            vertice[i] = x0[i] - pasos[i]
        # Nos aseguramos de que ningún vértice quede fuera de los límites permitidos
        vertices.append(np.clip(vertice, minimos, maximos))

    return np.vstack(vertices)


def _preparar(
    ref_stars: np.ndarray,
    obj_stars: np.ndarray,
    n_angulos: int,
    tau_rel: float,
    resumen_obj: tuple[np.ndarray, np.ndarray, float] | None = None,
) -> dict[str, Any] | None:
    """
    Fase de búsqueda gruesa (sin optimización iterativa):
    Como Nelder-Mead solo encuentra mínimos locales cercanos al punto de partida,
    probamos primero una rejilla uniforme de (n_angulos x 3 escalas = 72 orientaciones)
    y nos quedamos con los 6 mejores arranques para refinarlos después.
    """
    # Obtenemos coordenadas, centro y escala de ambas nubes
    resumen_ref = _resumir_nube(ref_stars)
    if resumen_obj is None:
        resumen_obj = _resumir_nube(obj_stars)
    if resumen_ref is None or resumen_obj is None:
        return None

    ref_xy, centro_ref, escala_ref = resumen_ref
    obj_xy, centro_obj, escala_obj = resumen_obj

    # Estimación inicial de escala: proporción entre el tamaño en test y en referencia
    s0 = escala_obj / escala_ref
    # Umbral de truncamiento en píxeles (por defecto 50% del radio de la constelación)
    tau = tau_rel * escala_obj
    sin_pareja = abs(len(ref_xy) - len(obj_xy)) * tau
    denom = max(len(ref_xy), len(obj_xy)) * escala_obj

    # 1. Creamos las 72 hipótesis iniciales (24 ángulos de 0° a 345° x 3 escalas) con traslación (0, 0)
    angulos = np.linspace(0.0, 2.0 * np.pi, n_angulos, endpoint=False)
    rejilla = [
        np.array([0.0, 0.0, a, math.log(s0 * f)])
        for a in angulos
        for f in FACTORES_ESCALA
    ]

    # 2. Calculamos las matrices de distancia truncadas para las 72 hipótesis
    matrices_d = [
        np.minimum(cdist(transformar_puntos(ref_xy, x0, centro_ref, centro_obj), obj_xy), tau)
        for x0 in rejilla
    ]

    # Calculamos una cota inferior rápida del coste húngaro (sin ejecutar linear_sum_assignment
    # 72 veces): el coste real 1-a-1 siempre es >= que sumar el vecino más cercano por fila o columna
    cotas = [
        (max(d.min(axis=1).sum(), d.min(axis=0).sum()) + sin_pareja) / denom
        for d in matrices_d
    ]

    # 3. Seleccionamos las 6 mejores orientaciones según esa cota y calculamos su coste exacto
    mejores_idx = np.argsort(cotas)[:6]
    arranques = [rejilla[i] for i in mejores_idx]
    costes = np.array([
        (matrices_d[i][linear_sum_assignment(matrices_d[i])].sum() + sin_pareja) / denom
        for i in mejores_idx
    ])

    # Límites (bounds) que respetará Nelder-Mead durante la optimización:
    # - Traslación (tx, ty): como máximo +-escala_obj para no alejarse del centroide
    # - Ángulo (alpha): sin límites (None, None) para poder girar libremente
    # - Escala (log_s): acotada entre 0.35*s0 y 2.8*s0
    limites = [
        (-escala_obj, escala_obj),
        (-escala_obj, escala_obj),
        (None, None),
        (math.log(s0 * RANGO_ESCALA[0]), math.log(s0 * RANGO_ESCALA[1])),
    ]
    args = (ref_xy, obj_xy, centro_ref, centro_obj, escala_obj, tau)
    return {"args": args, "arranques": arranques, "costes": costes, "limites": limites}


def _refinar(prep: dict[str, Any], n_refinar: int, maxiter: int) -> tuple[float, np.ndarray]:
    """
    Toma los `n_refinar` mejores arranques encontrados en `_preparar` y ejecuta
    Nelder-Mead sobre cada uno para ajustar con precisión fina (tx, ty, alpha, log_s).
    """
    ref_xy, _, centro_ref, centro_obj, escala_obj, _ = prep["args"]
    mejor_resultado = None

    # Ordenamos los arranques de menor a mayor coste inicial y probamos los `n_refinar` mejores
    for idx in np.argsort(prep["costes"])[:n_refinar]:
        x0 = prep["arranques"][idx]
        res = minimize(
            _coste,
            x0,
            args=prep["args"],
            method="Nelder-Mead",
            bounds=prep["limites"],
            options={
                "maxiter": maxiter,
                "xatol": 1e-3,   # Para cuando los parámetros varíen menos de 0.001
                "fatol": 1e-4,   # Para cuando el error mejore menos de 0.0001
                "initial_simplex": _simplex_inicial(x0, prep["limites"], escala_obj),
            },
        )
        # Nos quedamos con la ejecución que haya alcanzado el menor error final (res.fun)
        if mejor_resultado is None or res.fun < mejor_resultado.fun:
            mejor_resultado = res

    # Aplicamos los parámetros ganadores a la plantilla para devolver dónde cayeron sus estrellas
    puntos_ajustados = transformar_puntos(ref_xy, mejor_resultado.x, centro_ref, centro_obj)
    return float(mejor_resultado.fun), puntos_ajustados


def emparejar_nubes(
    ref_stars: np.ndarray,
    obj_stars: np.ndarray,
    *,
    n_angulos: int = 24,
    n_refinar: int = 3,
    maxiter: int = 400,
    tau_rel: float = 0.5,
) -> tuple[float, np.ndarray]:
    """
    Función auxiliar para emparejar una única plantilla contra las estrellas detectadas.
    Devuelve (error_normalizado, puntos_ajustados_xy).
    """
    prep = _preparar(ref_stars, obj_stars, n_angulos, tau_rel)
    if prep is None:
        return float("inf"), np.empty((0, 2))
    return _refinar(prep, n_refinar, maxiter)


# ---------------------------------------------------------------------------
# 4. CLASIFICACIÓN EN EMBUDO (REJILLA -> RÁPIDO -> FINO)
# ---------------------------------------------------------------------------

def clasificar_estrellas(
    obj_stars: np.ndarray,
    base_referencias: dict[str, list[np.ndarray]],
    *,
    n_candidatas: int = 100,
    n_por_clase: int = 5,
    n_finalistas: int = 15,
    maxiter_previo: int = 40,
    n_angulos: int = 24,
    n_refinar: int = 3,
    maxiter: int = 150,
    tau_rel: float = 0.5,
) -> list[tuple[str, float, np.ndarray]]:
    """
    Compara una nube detectada contra miles de plantillas usando un embudo en 3 fases
    para ser rápido sin perder precisión. Devuelve [(constelacion, error, puntos), ...].
    """
    # Precalculamos una sola vez el resumen geométrico de la imagen de test
    resumen_obj = _resumir_nube(obj_stars)
    if resumen_obj is None:
        return []

    # -----------------------------------------------------------------------
    # FASE 1: Búsqueda gruesa en rejilla sobre toda la base de referencias
    # -----------------------------------------------------------------------
    candidatas = []
    for nombre, plantillas in base_referencias.items():
        # Evaluamos la rejilla de 72 orientaciones en todas las plantillas de esta clase
        preps_clase = [
            p for ref in plantillas
            if (p := _preparar(ref, obj_stars, n_angulos, tau_rel, resumen_obj)) is not None
        ]
        # Ordenamos las plantillas de esta constelación por su mejor coste en rejilla
        preps_clase.sort(key=lambda p: p["costes"].min())
        # Guardamos solo las `n_por_clase` mejores plantillas de cada constelación
        candidatas.extend((nombre, p) for p in preps_clase[:n_por_clase])

    # Ordenamos globalmente todas las candidatas y nos quedamos con el Top `n_candidatas`
    candidatas.sort(key=lambda item: item[1]["costes"].min())

    # -----------------------------------------------------------------------
    # FASE 2: Refinamiento previo rápido (1 arranque, pocas iteraciones)
    # -----------------------------------------------------------------------
    previos = []
    for nombre, prep in candidatas[:n_candidatas]:
        # Ejecutamos un Nelder-Mead corto para ajustar ligeramente posición/escala
        error, _ = _refinar(prep, n_refinar=1, maxiter=maxiter_previo)
        previos.append((error, nombre, prep))

    # Ordenamos tras el ajuste rápido y seleccionamos las `n_finalistas` mejores
    previos.sort(key=lambda item: item[0])

    # -----------------------------------------------------------------------
    # FASE 3: Refinamiento fino sobre las finalistas
    # -----------------------------------------------------------------------
    mejor_por_clase: dict[str, tuple[float, np.ndarray]] = {}
    for _, nombre, prep in previos[:n_finalistas]:
        # Ejecutamos Nelder-Mead completo desde los `n_refinar` mejores arranques
        error, pts = _refinar(prep, n_refinar=n_refinar, maxiter=maxiter)
        # Cada constelación conserva únicamente la puntuación de su mejor plantilla
        if nombre not in mejor_por_clase or error < mejor_por_clase[nombre][0]:
            mejor_por_clase[nombre] = (error, pts)

    # Devolvemos el ranking final de constelaciones ordenado de menor a mayor error
    ranking = [(nombre, err, pts) for nombre, (err, pts) in mejor_por_clase.items()]
    return sorted(ranking, key=lambda item: item[1])


def clasificar_recorte(
    img_path: str | Path,
    base_referencias: dict[str, list[np.ndarray]],
    *,
    metodo: str = "nuestro",
    umbral_rechazo: float = 0.25,
    margen_min: float = 0.0,
    **kwargs,
) -> dict[str, Any] | None:
    """
    Punto de entrada principal para clasificar un recorte de imagen.
    Devuelve un diccionario con la constelación ganadora, su error, las coordenadas
    ajustadas y el top-3, o None si no hay estrellas suficientes o la predicción es dudosa.
    """
    # 1. Extraemos las estrellas de la imagen nueva
    try:
        obj_stars = extraer_estrellas(img_path, metodo=metodo)
    except ErrorEstrellasInsuficientes:
        return None  # Descartamos si la imagen tiene menos de 3 estrellas detectables

    # 2. Obtenemos el ranking de similitud contra todas las constelaciones
    ranking = clasificar_estrellas(obj_stars, base_referencias, **kwargs)
    if not ranking:
        return None

    nombre, error, puntos = ranking[0]

    # 3. Filtro de calidad: si el mejor encaje sigue teniendo demasiado error, rechazamos
    if error > umbral_rechazo:
        return None

    # 4. Filtro de ambigüedad (opcional): si la 2ª constelación tiene casi el mismo error
    # que la 1ª (no la supera por al menos `margen_min`), rechazamos por dudosa
    if margen_min > 0 and len(ranking) > 1 and ranking[1][1] < error * (1 + margen_min):
        return None

    # 5. Devolvemos el resultado formateado y listo para dibujar o mostrar
    return {
        "name": nombre,
        "error": error,
        "stars": [(int(round(x)), int(round(y))) for x, y in puntos],
        "ranking": [(n, round(e, 4)) for n, e, _ in ranking[:3]],
    }
    
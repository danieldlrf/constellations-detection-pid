"""Clasifica UNA imagen y muestra la constelación detectada y los tiempos.

Uso (desde la raíz del repositorio):
  py -3.13 src/matching/clasificar_imagen.py foto.jpg
  py -3.13 src/matching/clasificar_imagen.py foto.jpg --salida resultado.jpg
  py -3.13 src/matching/clasificar_imagen.py foto.jpg --metodo articulo

Nota: el sistema está pensado para recortes donde aparece UNA constelación,
no para fotos del cielo completo.
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.matching.matching import (
    ErrorEstrellasInsuficientes,
    cargar_referencias,
    clasificar_estrellas,
    extraer_estrellas,
)

# Mismos parámetros que usa evaluar_matching.py por defecto. Cámbialos aquí
# si evalúas con otros valores, para que el resultado sea comparable.
PARAMS = dict(n_candidatas=12, n_por_clase=3, n_finalistas=15,
              maxiter_previo=40, n_refinar=3, maxiter=400, tau_rel=0.5)

# Solo informativo: por encima de este error el resultado es poco fiable.
ERROR_ALTO = 0.25


def nombre_bonito(nombre: str) -> str:
    return nombre.replace("_", " ").title()


def dibujar(ruta_imagen: Path, ruta_salida: Path, estrellas, puntos, nombre: str) -> None:
    """Verde: estrellas detectadas. Rojo: estrellas de la plantilla ya ajustada."""
    import cv2

    img = cv2.imread(str(ruta_imagen))
    if img is None:
        sys.exit(f"No se pudo leer la imagen para dibujar: {ruta_imagen}")
    escala = max(0.5, img.shape[1] / 800)
    for x, y, *_ in estrellas:
        cv2.circle(img, (int(round(x)), int(round(y))), int(6 * escala), (0, 255, 0), 1)
    for x, y in puntos:
        cv2.circle(img, (int(round(x)), int(round(y))), max(2, int(3 * escala)), (0, 0, 255), -1)
    cv2.putText(img, nombre, (10, int(25 * escala)), cv2.FONT_HERSHEY_SIMPLEX,
                0.7 * escala, (0, 255, 255), max(1, int(2 * escala)), cv2.LINE_AA)
    ruta_salida.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(ruta_salida), img)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("imagen", type=Path, help="imagen (recorte) a clasificar")
    ap.add_argument("--data", type=Path, default=Path("data/processed"),
                    help="carpeta que contiene reference/ (por defecto data/processed)")
    ap.add_argument("--metodo", choices=["nuestro", "articulo"], default="nuestro",
                    help="método de preprocesado")
    ap.add_argument("--salida", type=Path, default=None,
                    help="si se indica, guarda la imagen con las estrellas dibujadas")
    ap.add_argument("--sin-cache", action="store_true",
                    help="no usar la caché de referencias (recalcula todo)")
    args = ap.parse_args()

    if not args.imagen.is_file():
        sys.exit(f"No existe la imagen: {args.imagen}")
    dir_ref = args.data / "reference"
    if not dir_ref.is_dir():
        sys.exit(f"No existe {dir_ref}. Genera el dataset con prepare_dataset.py primero.")

    # 1. Referencias (se calculan una vez y se guardan en caché para las siguientes ejecuciones).
    # Si cambias el preprocesado o las referencias, borra el .pkl o usa --sin-cache.
    cache = None if args.sin_cache else args.data / f"cache_referencias_{args.metodo}.pkl"
    desde_cache = cache is not None and cache.exists()
    t0 = time.perf_counter()
    base = cargar_referencias(dir_ref, metodo=args.metodo, cache_path=cache)
    t_ref = time.perf_counter() - t0
    n_plantillas = sum(len(v) for v in base.values())

    # 2. Estrellas de la imagen
    t0 = time.perf_counter()
    try:
        estrellas = extraer_estrellas(args.imagen, metodo=args.metodo)
    except ErrorEstrellasInsuficientes:
        sys.exit("No se han detectado estrellas suficientes (mínimo 3) en la imagen.")
    t_est = time.perf_counter() - t0

    # 3. Matching
    t0 = time.perf_counter()
    ranking = clasificar_estrellas(estrellas, base, **PARAMS)
    t_cls = time.perf_counter() - t0
    if not ranking:
        sys.exit("No se pudo comparar la imagen con ninguna plantilla.")

    nombre, error, puntos = ranking[0]
    print(f"\nConstelación: {nombre_bonito(nombre)}  (error {error:.3f})")
    if error > ERROR_ALTO:
        print(f"  Aviso: error por encima de {ERROR_ALTO}, el resultado es poco fiable.")
    print("Ranking:")
    for i, (n, e, _) in enumerate(ranking[:3], start=1):
        print(f"  {i}. {nombre_bonito(n):<14} {e:.3f}")
    print(f"Estrellas detectadas: {len(estrellas)}")

    print("\nTiempos:")
    origen = "desde caché" if desde_cache else "calculadas"
    filas = [
        (f"Cargar referencias ({n_plantillas} plantillas, {origen})", f"{t_ref:.2f} s  (una sola vez)"),
        ("Extraer estrellas", f"{t_est:.2f} s"),
        ("Matching (clasificar)", f"{t_cls:.2f} s"),
        ("Total de esta imagen (sin cargar referencias)", f"{t_est + t_cls:.2f} s"),
    ]
    ancho = max(len(etiqueta) for etiqueta, _ in filas)
    for etiqueta, valor in filas:
        print(f"  {etiqueta:<{ancho}}  {valor}")

    if args.salida:
        dibujar(args.imagen, args.salida, estrellas, puntos, nombre_bonito(nombre))
        print(f"\nImagen guardada en {args.salida}")


if __name__ == "__main__":
    main()
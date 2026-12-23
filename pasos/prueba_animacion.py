"""Prueba de ANIMAR ESCENAS (pasos/animacion.py) y de lo que deja pendiente.

Tres promesas, y las tres se rompen sin dar error: que animar una escena solo
ensucie SU clip, que quitarla la deje como si nunca hubiera estado, y que lo
animado siga siendo el mismo dibujo en el mismo sitio.

No baja el modelo: el mapa de profundidad se pone a mano.

    python pasos/prueba_animacion.py
"""
import os
import shutil
import sys
import tempfile

RAIZ = os.path.dirname(os.path.abspath(__file__))
for _ruta in (RAIZ, os.path.dirname(RAIZ)):
    if _ruta not in sys.path:
        sys.path.insert(0, _ruta)

import cv2                                                  # noqa: E402
import numpy as np                                          # noqa: E402

import animacion                                            # noqa: E402
import medios                                               # noqa: E402
from nucleo.estado import Estado                            # noqa: E402
from nucleo.proyecto import Proyecto                        # noqa: E402

_ok = 0
_fallos = []


def ok(condicion, mensaje):
    global _ok
    if condicion:
        _ok += 1
        return True
    _fallos.append(mensaje)
    print(f"      FALLO: {mensaje}")
    return False


def igual(obtenido, esperado, mensaje):
    return ok(obtenido == esperado,
              f"{mensaje} (esperaba {esperado!r}, llego {obtenido!r})")


def probar_lo_elegido():
    print("\n  lo elegido")
    igual(animacion.normalizar({}), None, "sin efecto no hay animacion")
    igual(animacion.normalizar({"efecto": "lluvia"}),
          {"efecto": "lluvia", "intensidad": "suave", "relampago": False},
          "los defectos")
    for malo in ({"efecto": "granizo"}, {"efecto": "lluvia", "intensidad": "x"},
                 {"efecto": "lluvia", "luces": "x"}, [1]):
        try:
            animacion.normalizar(malo)
            ok(False, f"deberia rechazar {malo}")
        except ValueError:
            ok(True, "")
    params = {"unidades": {"escena:S002": {"animacion": {"efecto": "niebla"}},
                           "escena:S003": {"animacion": {"efecto": "granizo"}}}}
    igual(animacion.de_params(params, "S002")["efecto"], "niebla", "se lee la suya")
    igual(animacion.de_params(params, "S001"), None, "la de al lado va quieta")
    igual(animacion.de_params(params, "S003"), None,
          "un valor raro deja el plano quieto y no tumba el montaje")
    igual(animacion.de_params(None, "S001"), None, "sin params no hay nada")


def probar_que_ensucia(carpeta):
    print("\n  solo queda pendiente la escena animada")
    os.makedirs(carpeta, exist_ok=True)
    proyecto = Proyecto.crear(carpeta, "anim")
    estado = Estado(proyecto)
    escenas = ["escena:S001", "escena:S002", "escena:S003"]
    estado.set_params("assets", {"unidades": {u: {"prompt": u} for u in escenas}})
    from nucleo.estado import PASOS                         # noqa: PLC0415
    for paso in PASOS:
        os.makedirs(proyecto.ruta_trabajo(paso["id"]), exist_ok=True)
        declaradas = estado.unidades_declaradas(paso["id"])
        estado.completar(paso["id"], {}, {u: {} for u in declaradas} or None)
    igual(estado.estado_de("render"), "listo", "se parte de un video montado")
    limpios = estado.params("render")
    estado.set_params("render", {**limpios, "unidades": {
        "escena:S002": {"animacion": {"efecto": "lluvia"}}}})
    igual(estado.unidades_obsoletas("render"), ["escena:S002"],
          "animar una escena solo deja pendiente su clip")
    igual(estado.estado_de("render"), "obsoleto", "y el video pide montarse")
    for paso in ("assets", "callouts", "voz"):
        igual(estado.estado_de(paso), "listo", f"{paso} no se entera")
    estado.set_params("render", limpios)
    igual(estado.estado_de("render"), "listo",
          "quitarla lo deja como si nunca hubiera estado")


def _dibujo(carpeta, ancho, alto, nombre):
    """Un fondo con rejilla y una figura en medio, y su profundidad puesta."""
    imagen = np.full((alto, ancho, 3), 60, np.uint8)
    imagen[::40] = imagen[:, ::40] = 130
    x, y = ancho // 2, alto // 2
    caja = (slice(y - alto // 5, y + alto // 5), slice(x - ancho // 10, x + ancho // 10))
    imagen[caja] = (200, 120, 90)
    ruta = os.path.join(carpeta, nombre)
    cv2.imencode(".png", imagen)[1].tofile(ruta)
    fondo = np.zeros((alto // 2, ancho // 2), np.uint16)
    fondo[tuple(slice(c.start // 2, c.stop // 2) for c in caja)] = 65535
    destino = animacion._ruta_profundidad(ruta)
    os.makedirs(os.path.dirname(destino), exist_ok=True)
    cv2.imencode(".png", fondo)[1].tofile(destino)
    return ruta


def probar_los_fotogramas(carpeta):
    print("\n  los fotogramas")
    ancha = _dibujo(carpeta, 1536, 1024, "ñ ancha.png")
    alta = _dibujo(carpeta, 1024, 1536, "alta.png")
    for ruta, forma in ((ancha, (1280, 1920, 3)), (alta, (1920, 1280, 3))):
        for efecto in animacion.EFECTOS:
            for fuerza in animacion.INTENSIDADES:
                a = animacion.Animador(ruta, {"efecto": efecto, "intensidad": fuerza},
                                       4.0, "S001", hilos=2)
                uno, otro = a.fotograma(0.5), a.fotograma(3.0)
                caso = f"{efecto} {fuerza} {forma[1]}x{forma[0]}"
                igual((uno.shape, str(uno.dtype)), (forma, "uint8"), f"{caso}: entero")
                ok(np.abs(uno.astype(int) - otro).mean() > .05, f"{caso}: se mueve")
                # el mismo instante, el mismo fotograma: rehacer un clip no
                # puede dar otro video
                b = animacion.Animador(ruta, {"efecto": efecto, "intensidad": fuerza},
                                       4.0, "S001", hilos=2)
                ok(np.array_equal(otro, b.fotograma(3.0)), f"{caso}: siempre igual")
    quieta = animacion.Animador(ancha, {"efecto": "profundidad",
                                        "intensidad": "intensa"}, 4.0, "S001")
    for t in (0.0, 4.0):
        cuadro = quieta.fotograma(t)
        ok(np.abs(cuadro[:, :200].astype(int) - quieta.img[:, :200]).mean() < 1.5,
           f"el fondo lejano no se mueve de su sitio (t={t})")
        # y lo cercano nunca pide nada de fuera del dibujo
        mx, my = quieta._mapa(t / 4.0)
        ok(mx.min() >= -1 and my.min() >= -1 and mx.max() <= quieta.w2
           and my.max() <= quieta.h2, f"nada se sale del dibujo (t={t})")
    rayo = animacion.Animador(ancha, {"efecto": "profundidad", "relampago": True},
                              4.0, "S001")
    ok(rayo._relampago(.38 * 4) > .5 and rayo._relampago(0) == 0
       and rayo._relampago(4.0) == 0, "el relampago va a mitad y se apaga")


def probar_la_nieve(carpeta):
    print("\n  la nieve")
    imagen = np.full((1024, 1536, 3), 30, np.uint8)
    ruta = os.path.join(carpeta, "noche.png")
    cv2.imencode(".png", imagen)[1].tofile(ruta)
    # media pantalla esta cerca: ahi no puede caer la nieve fina del fondo
    fondo = np.zeros((512, 768), np.uint16)
    fondo[:, 384:] = 65535
    cv2.imencode(".png", fondo)[1].tofile(animacion._ruta_profundidad(ruta))
    cuanta = {}
    for fuerza in animacion.INTENSIDADES:
        a = animacion.Animador(ruta, {"efecto": "nieve", "intensidad": fuerza},
                               60.0, "S1", hilos=2)
        for t in (1.0, 59.0):
            blanco = a.fotograma(t).min(2) > 70
            cuanta[fuerza, t] = float(blanco.mean())
            ok(blanco[:, :600].mean() > 1.3 * blanco[:, -600:].mean(),
               f"{fuerza} t={t}: la fina cae detras de lo que esta cerca")
            ok(blanco[:300].any() and blanco[-300:].any(),
               f"{fuerza} t={t}: nieva de arriba abajo, tambien al final")
        # de un fotograma al siguiente baja un poco: ni salta ni sube
        uno, otro = (cv2.cvtColor(a.fotograma(t), cv2.COLOR_BGR2GRAY)
                     .astype(np.float32) for t in (2.0, 2.0 + 1 / 30))
        (_, baja), _ = cv2.phaseCorrelate(uno, otro)
        ok(0 < baja < 25, f"{fuerza}: cae despacio ({baja:.1f} px por fotograma)")
    ok(cuanta["intensa", 1.0] > 1.5 * cuanta["suave", 1.0], "la intensa nieva mas")
    ok(cuanta["intensa", 1.0] < .12, "y deja ver el dibujo")


def probar_las_luces(carpeta):
    print("\n  las luces")
    igual(animacion.normalizar({"efecto": "lluvia", "luces": "Brillo"})["luces"],
          "brillo", "se guarda lo elegido para las luces")
    ok("luces" not in animacion.normalizar({"efecto": "lluvia", "luces": ""}),
       "sin luces no se apunta nada: los clips de antes siguen valiendo")
    # dos farolas en la noche, y un muro claro y parejo que NO es una luz
    imagen = np.full((1024, 1536, 3), 30, np.uint8)
    imagen[300:380, 300:360] = imagen[300:380, 1100:1160] = (150, 225, 255)
    imagen[700:, :] = 150
    ruta = os.path.join(carpeta, "farolas.png")
    cv2.imencode(".png", imagen)[1].tofile(ruta)
    cv2.imencode(".png", np.zeros((512, 768), np.uint16))[1].tofile(
        animacion._ruta_profundidad(ruta))
    def de(luces):
        return animacion.Animador(ruta, {"efecto": "profundidad", "luces": luces,
                                         "intensidad": "intensa"}, 4.0, "S1", hilos=2)
    quieta, brillo, parpadeo = de(""), de("brillo"), de("parpadeo")
    igual(parpadeo.cuantas_luces - 1, 2, "encuentra las dos farolas y no el muro")
    base = quieta.fotograma(2.0).astype(int)
    cerca = (slice(380, 470), slice(330, 500))
    muro = (slice(1100, 1270), slice(0, 1900))
    mas = brillo.fotograma(2.0).astype(int)
    ok((mas - base)[cerca].mean() > 4, "«mas luz» alumbra alrededor de la farola")
    ok(abs((mas - base)[muro].mean()) < 3, "y el muro se queda como estaba")
    izq, der = [], []
    for numero in range(60):
        f = parpadeo._fuerza_luces(numero / 30.0)
        izq.append(float(f[1])); der.append(float(f[2]))
    ok(max(izq) - min(izq) > .4, "el parpadeo se nota")
    ok(max(abs(a - b) for a, b in zip(izq, der)) > .3, "cada luz va a su aire")
    for serie in (izq, der):
        bajones = sum(1 for a, b in zip(serie, serie[1:]) if a > .8 >= b)
        ok(bajones <= 6, f"no pasa de tres bajones por segundo ({bajones} en 2 s)")


def probar_la_muestra(carpeta):
    print("\n  la muestra")
    ruta = _dibujo(carpeta, 1536, 1024, "muestra.png")
    destino = os.path.join(carpeta, "muestra.mp4")
    animacion.lanzar({"muestra": {
        "imagen": ruta, "ficha": {"efecto": "polvo"}, "destino": destino,
        "duracion": 1.0, "semilla": "S001"}}, carpeta)
    ok(abs(medios.duracion_media(destino) - 1.0) < .1, "dura lo pedido")
    igual([n for n in os.listdir(carpeta) if n.startswith("animacion_")
           or ".mp4." in n], [], "no deja nada a medias")
    try:
        animacion.lanzar({"muestra": {
            "imagen": ruta + "no", "ficha": {"efecto": "polvo"},
            "destino": destino, "duracion": 1.0}}, carpeta)
        ok(False, "una imagen que no existe deberia fallar")
    except RuntimeError as fallo:
        ok(str(fallo).strip(), "y el fallo dice algo")


def main():
    carpeta = tempfile.mkdtemp(prefix="prueba_animacion_")
    animacion.CACHE = os.path.join(carpeta, "cache")
    try:
        probar_lo_elegido()
        probar_que_ensucia(os.path.join(carpeta, "proyectos"))
        probar_los_fotogramas(carpeta)
        probar_la_nieve(carpeta)
        probar_las_luces(carpeta)
        # en otro proceso la cache es la de verdad: se le pone ahi su mapa y se
        # quita al acabar
        animacion.CACHE = os.path.join(medios.RAIZ_ESTUDIO, "cache")
        ruta = os.path.join(carpeta, "muestra.png")
        try:
            probar_la_muestra(carpeta)
        finally:
            medios.borrar(animacion._ruta_profundidad(ruta))
    finally:
        shutil.rmtree(carpeta, ignore_errors=True)
    if _fallos:
        print(f"\n  {len(_fallos)} FALLO(S) de {_ok + len(_fallos)}")
        return 1
    print(f"\n  OK: {_ok} comprobaciones pasan")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

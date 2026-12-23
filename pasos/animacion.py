"""Dar vida a una escena: profundidad, ambiente y nada de dinero.

La imagen del plano es un dibujo quieto y el render solo mueve una ventana por
encima. Aqui se anima EL DIBUJO, plano a plano y solo los que se elijan:

  - PROFUNDIDAD: un modelo pequeno (Depth Anything V2 Small, Apache 2.0) dice
    que esta cerca y que esta lejos, y lo cercano se mueve mas que el fondo.
  - AMBIENTE: polvo, lluvia, nieve, niebla o fuego, pintados encima fotograma a
    fotograma; y un relampago, que va aparte porque no toda lluvia es tormenta.

TODO CORRE EN ESTA MAQUINA Y SIN TARJETA GRAFICA. No genera ninguna imagen ni
llama a ninguna API: cuesta tiempo de procesador y nada mas.

DONDE SE GUARDA LO ELEGIDO: en los params del RENDER, por unidad
(`params["unidades"]["escena:S010"]["animacion"]`). Asi animar un plano deja
obsoleto SU clip y ni una imagen, ni una cartela, ni el clip de al lado. Y sin
animacion no se escribe nada: un plano que no la tiene firma igual que siempre.

EL CUADRO NO SE RECORTA NI SE DESPLAZA. Se devuelve la imagen ENTERA, con el
fondo lejano clavado en su sitio: la camara, las cartelas y los subtitulos del
render van encima y siguen cayendo donde caian. Para que lo cercano no descubra
el borde, su acercamiento va siempre por delante de su desplazamiento (ver
`_mapa`).

OpenCV y onnxruntime se importan DENTRO de las funciones: si en una maquina
faltan, el estudio arranca y monta igual, y solo falla --diciendolo-- animar.

    python animacion.py --orden ficha.json      (asi lo lanzan el render y la API)
"""
import json
import os
import subprocess
import sys
import threading
import zlib

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import medios  # noqa: E402

EFECTOS = {
    "profundidad": "Solo profundidad",
    "polvo": "Polvo en la luz",
    "lluvia": "Lluvia",
    "nieve": "Nieve",
    "niebla": "Niebla",
    "fuego": "Fuego",
}
INTENSIDADES = {"suave": "Suave", "intensa": "Intensa"}
#: Lo que hacen las luces DIBUJADAS (farolas, neones, ventanas). Va aparte del
#: efecto, como el relampago: se combina con cualquiera. Vacio = quietas.
LUCES = {"": "Quietas", "brillo": "Más luz", "parpadeo": "Parpadeo"}

#: El lado largo con el que se trabaja. El dibujo sale de 1536 y el video de
#: 1920: mas no ensena nada que no hubiera y se paga en cada fotograma.
LADO = 1920

#: Lo que se mueve lo cercano: cuanto se desplaza de lado a lado y cuanto se
#: acerca, en fraccion del cuadro.
MOVIMIENTO = {"suave": (.026, .030), "intensa": (.046, .055)}

CACHE = os.path.join(medios.RAIZ_ESTUDIO, "cache")
#: El modelo se baja UNA vez, la primera que se anima algo, y a `cache/`: es la
#: carpeta que `asvs actualizar` no toca. Version y huella fijas.
MODELO_URL = ("https://huggingface.co/onnx-community/depth-anything-v2-small/"
              "resolve/4472b7362082ad9968fee890ca0f1e5aca36b93d/onnx/model.onnx")
MODELO_SHA256 = ("afb6a5c28f3b6bf1618c6e43f02073ef9dfdc70e937502d51603e57b0a1df10c")


def normalizar(ficha):
    """Lo elegido para un plano, limpio. -> dict o None si no se anima.

    Levanta ValueError con un valor que no existe: se rechaza al guardarlo y no
    veinte minutos despues, a mitad de un montaje.
    """
    if not ficha:
        return None
    if not isinstance(ficha, dict):
        raise ValueError("la animacion de una escena es un objeto")
    efecto = str(ficha.get("efecto") or "").strip().lower()
    if not efecto:
        return None
    if efecto not in EFECTOS:
        raise ValueError(f"no existe el efecto «{efecto}»: "
                         f"{', '.join(EFECTOS)}")
    intensidad = str(ficha.get("intensidad") or "suave").strip().lower()
    if intensidad not in INTENSIDADES:
        raise ValueError(f"no existe la intensidad «{intensidad}»: "
                         f"{', '.join(INTENSIDADES)}")
    luces = str(ficha.get("luces") or "").strip().lower()
    if luces not in LUCES:
        raise ValueError(f"no existe «{luces}» para las luces: brillo, parpadeo")
    limpia = {"efecto": efecto, "intensidad": intensidad,
              "relampago": bool(ficha.get("relampago"))}
    if luces:
        # solo si se piden: con un «luces: ""» de mas, los clips animados antes de
        # que existiera esta opcion parecerian cambiados y se montarian otra vez
        limpia["luces"] = luces
    return limpia


def de_params(params, sid):
    """La animacion guardada de un plano en los params del render, o None.

    Aqui NO se levanta: un valor raro en un fichero viejo deja el plano quieto,
    que es como salia, y no tumba el montaje.
    """
    unidad = ((params or {}).get("unidades") or {}).get(f"escena:{sid}")
    try:
        return normalizar((unidad or {}).get("animacion"))
    except (ValueError, AttributeError):
        return None


# ------------------------------------------------------------- profundidad

def _modelo():
    """La ruta del modelo, bajandolo si es la primera vez."""
    ruta = os.path.join(CACHE, "modelos", "profundidad_v2_small.onnx")
    if os.path.exists(ruta):
        return ruta
    import requests                                        # noqa: PLC0415
    import hashlib                                         # noqa: PLC0415
    os.makedirs(os.path.dirname(ruta), exist_ok=True)
    temporal = f"{ruta}.{os.getpid()}.tmp"
    huella = hashlib.sha256()
    try:
        with requests.get(MODELO_URL, stream=True, timeout=60) as respuesta:
            respuesta.raise_for_status()
            with open(temporal, "wb") as fh:
                for trozo in respuesta.iter_content(1 << 20):
                    fh.write(trozo)
                    huella.update(trozo)
        if huella.hexdigest() != MODELO_SHA256:
            raise RuntimeError("el modelo de profundidad ha bajado mal (la "
                               "huella no coincide): vuelve a intentarlo")
        medios.reemplazar(temporal, ruta)
    finally:
        if os.path.exists(temporal):
            medios.borrar(temporal)
    return ruta


def _ruta_profundidad(imagen):
    """Donde va el mapa de esa imagen. Por CONTENIDO: otro dibujo, otro mapa."""
    return os.path.join(CACHE, "profundidad",
                        f"{medios.huella_fichero(imagen)}.png")


def _leer(ruta, modo=None):
    import cv2                                             # noqa: PLC0415
    import numpy as np                                     # noqa: PLC0415
    # por imdecode y no imread: imread no abre rutas con tildes en Windows
    datos = np.fromfile(ruta, dtype=np.uint8)
    imagen = cv2.imdecode(datos, cv2.IMREAD_COLOR if modo is None else modo)
    if imagen is None:
        raise RuntimeError(f"no se puede leer la imagen {os.path.basename(ruta)}")
    return imagen


def preparar_profundidad(imagenes, hilos=0):
    """Calcula los mapas que falten. Una sola carga del modelo para todas."""
    faltan = [i for i in dict.fromkeys(imagenes)
              if not os.path.exists(_ruta_profundidad(i))]
    if not faltan:
        return 0
    import cv2                                             # noqa: PLC0415
    import numpy as np                                     # noqa: PLC0415
    import onnxruntime                                     # noqa: PLC0415
    opciones = onnxruntime.SessionOptions()
    opciones.intra_op_num_threads = int(hilos or max(1, (os.cpu_count() or 2) - 1))
    def abrir():
        return onnxruntime.InferenceSession(_modelo(), opciones,
                                            providers=["CPUExecutionProvider"])
    try:
        sesion = abrir()
    except Exception as fallo:                                 # noqa: BLE001
        # UN FICHERO ESTROPEADO EN LA CACHE no puede dejar esto roto para
        # siempre: se tira y se baja otra vez, una sola vez. Sin modelo (no ha
        # podido bajar) no hay nada que tirar y el fallo es el que es.
        ruta = os.path.join(CACHE, "modelos", "profundidad_v2_small.onnx")
        if not os.path.exists(ruta):
            raise
        print(f"[animacion] el modelo guardado no abre, se baja otra vez: {fallo}",
              file=sys.stderr, flush=True)
        medios.borrar(ruta)
        sesion = abrir()
    entrada = sesion.get_inputs()[0].name
    os.makedirs(os.path.join(CACHE, "profundidad"), exist_ok=True)
    for ruta in faltan:
        imagen = _leer(ruta)
        alto, ancho = imagen.shape[:2]
        # el modelo pide lados multiplos de 14, con el corto en 518
        escala = 518.0 / min(ancho, alto)
        tam = tuple(min(1036, max(14, int(round(v * escala / 14.0)) * 14))
                    for v in (ancho, alto))
        x = cv2.resize(imagen, tam, interpolation=cv2.INTER_AREA)
        x = x[:, :, ::-1].astype(np.float32) / 255
        x = (x - [.485, .456, .406]) / [.229, .224, .225]
        mapa = sesion.run(None, {entrada: x.transpose(2, 0, 1)[None]
                                 .astype(np.float32)})[0].squeeze()
        bajo, alto_ = np.percentile(mapa, [1, 99])
        mapa = np.clip((mapa - bajo) / max(1e-6, alto_ - bajo), 0, 1)
        bien, datos = cv2.imencode(".png", (mapa * 65535).astype(np.uint16))
        if not bien:
            raise RuntimeError("no se puede guardar el mapa de profundidad")
        destino = _ruta_profundidad(ruta)
        temporal = f"{destino}.{os.getpid()}.tmp"
        datos.tofile(temporal)
        medios.reemplazar(temporal, destino)
    return len(faltan)


# --------------------------------------------------------------- los planos

class Animador:
    """Los fotogramas de UN plano. `fotograma(t)` -> la imagen entera, en BGR.

    Sale siempre igual para el mismo plano: todo lo que es azar va sembrado con
    su id y todo lo que se mueve depende solo de `t`.
    """

    def __init__(self, imagen, ficha, duracion, semilla="", hilos=1):
        import cv2                                         # noqa: PLC0415
        import numpy as np                                 # noqa: PLC0415
        self.cv, self.np = cv2, np
        cv2.setNumThreads(int(hilos))
        self.ficha = normalizar(ficha)
        if not self.ficha:
            raise ValueError("esta escena no tiene ninguna animacion puesta")
        self.efecto = self.ficha["efecto"]
        self.fuerte = self.ficha["intensidad"] == "intensa"
        self.duracion = max(1e-3, float(duracion))
        preparar_profundidad([imagen])
        original = _leer(imagen)
        escala = LADO / float(max(original.shape[:2]))
        # pares, porque hay capas a la mitad y porque el codificador los pide
        self.w = int(round(original.shape[1] * escala / 2)) * 2
        self.h = int(round(original.shape[0] * escala / 2)) * 2
        self.w2, self.h2 = self.w // 2, self.h // 2
        self.img = cv2.resize(original, (self.w, self.h),
                              interpolation=cv2.INTER_AREA if escala < 1
                              else cv2.INTER_CUBIC)
        cruda = _leer(_ruta_profundidad(imagen), cv2.IMREAD_UNCHANGED)
        cruda = cv2.resize(cruda.astype(np.float32) / 65535,
                           (self.w2, self.h2))
        # LO CERCANO SE ENSANCHA ANTES DE SUAVIZAR, y las dos cosas mucho. Con el
        # borde tal cual, media cara es «cerca» y la otra media «lejos», y al
        # moverse se rompe: salio un personaje con dos perfiles. Y con una
        # transicion corta, todo el desnivel cae en una franja de fondo pegada
        # al personaje y lo recto se ondula: salieron unos barrotes con forma de
        # ese. Repartido en una franja ancha no se ve.
        chico = cv2.resize(cruda, (self.w2 // 4, self.h2 // 4),
                           interpolation=cv2.INTER_AREA)
        lado = int(max(chico.shape) * .085) | 1
        mancha = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (lado, lado))
        chico = cv2.GaussianBlur(cv2.dilate(chico, mancha), (0, 0), lado * .42)
        self.cerca = cv2.resize(chico, (self.w2, self.h2),
                                interpolation=cv2.INTER_CUBIC).clip(0, 1)
        self.gx, self.gy = np.meshgrid(
            (np.arange(self.w2, dtype=np.float32) + .5) / self.w2 - .5,
            (np.arange(self.h2, dtype=np.float32) + .5) / self.h2 - .5)
        self.azar = np.random.default_rng(zlib.crc32(str(semilla).encode("utf-8")))
        preparar = getattr(self, f"_preparar_{self.efecto}", None)
        if preparar:
            preparar()
        if self.ficha.get("luces"):
            self._preparar_luces()

    # ---- el movimiento

    def _a_media(self, capa, mx, my):
        """Una capa a media resolucion, leida por donde mira ahora el cuadro."""
        return self.cv.remap(capa, mx, my, self.cv.INTER_LINEAR,
                             borderMode=self.cv.BORDER_REPLICATE)

    def _mapa(self, u):
        """De que punto del dibujo sale cada pixel, a media resolucion.

        El fondo del todo (cercania 0) no se mueve. Lo cercano se acerca y se
        desplaza, y el acercamiento EMPIEZA en lo que se desplaza: asi nunca se
        pide un pixel de fuera del dibujo y no hay que recortar los bordes.
        """
        e = u * u * (3 - 2 * u)
        lado, zoom = MOVIMIENTO[self.ficha["intensidad"]]
        dx, z = (e - .5) * lado, lado + zoom * e
        qx, qy = self.gx, self.gy
        for _ in range(9):
            d = self._a_media(self.cerca, (qx + .5) * self.w2 - .5,
                              (qy + .5) * self.h2 - .5)
            qx = self.gx * (1 - z * d) + dx * d
            qy = self.gy * (1 - z * d)
        return (qx + .5) * self.w2 - .5, (qy + .5) * self.h2 - .5

    def _entero(self, mapa):
        return self.cv.resize(mapa, (self.w, self.h),
                              interpolation=self.cv.INTER_LINEAR)

    def _tomar(self, mx, my):
        return self.cv.remap(self.img, mx, my, self.cv.INTER_LINEAR,
                             borderMode=self.cv.BORDER_REFLECT)

    def _aclarar(self, im, capa, tinte):
        """Suma luz de ese color sin quemar: lo que ya es blanco no cambia."""
        np = self.np
        c = self._entero(capa)[:, :, None] * np.array(tinte, np.float32)
        im = im.astype(np.float32)
        return np.clip(im + (255 - im) * c, 0, 255).astype(np.uint8)

    def fotograma(self, t):
        np = self.np
        u = min(1.0, max(0.0, t / self.duracion))
        mx2, my2 = self._mapa(u)
        mx, my = self._entero(mx2) * 2 + .5, self._entero(my2) * 2 + .5
        im = self._tomar(mx, my)
        pintar = getattr(self, f"_pintar_{self.efecto}", None)
        if pintar:
            im = pintar(im, t, mx, my, mx2, my2)
        if self.ficha.get("luces"):
            im = self._pintar_luces(im, t, mx2, my2)
        if self.ficha["relampago"]:
            golpe = self._relampago(t)
            if golpe > 0:
                luz = np.array([.95, .75, .65], np.float32) * golpe
                im = np.clip(im * (1 + luz), 0, 255).astype(np.uint8)
        return im

    def _relampago(self, t):
        """Cuanto alumbra ahora. Dos destellos seguidos, como los de verdad."""
        fuerza = 1.0 if self.fuerte else .6
        golpes = [.38 * self.duracion]
        if self.duracion > 9:
            golpes.append(.80 * self.duracion)
        luz = 0.0
        for g in golpes:
            luz += max(0, 1 - abs(t - g) / .10)
            luz += .7 * max(0, 1 - abs(t - g - .28) / .22)
        return fuerza * luz

    # ---- las luces del dibujo

    def _preparar_luces(self):
        """Donde hay una luz encendida, y cual es cada una.

        LUZ NO ES LO MISMO QUE CLARO. Una cara iluminada o una pared blanca son
        claras y no alumbran: se pide que destaque sobre lo que tiene alrededor
        y que sea de lo mas brillante del dibujo entero.
        """
        cv, np = self.cv, self.np
        media = cv.resize(self.img, (self.w2, self.h2), interpolation=cv.INTER_AREA)
        brillo = media.max(2).astype(np.float32) / 255
        entorno = cv.GaussianBlur(brillo, (0, 0), self.w2 / 12.0)
        corte = max(.80, min(.93, float(np.percentile(brillo, 97)) - .06))
        luz = (np.clip((brillo - corte) / .10, 0, 1)
               * np.clip((brillo - entorno - .16) / .16, 0, 1))
        luz = cv.morphologyEx(luz, cv.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        # cada luz parpadea por su cuenta; las motas pegadas son la misma
        junta = cv.dilate((luz > .3).astype(np.uint8), np.ones((15, 15), np.uint8))
        self.cuantas_luces, self.cual_luz = cv.connectedComponents(junta)
        # con un poco de borde: si no, al apagarse queda encendido el contorno
        self.luz_dibujo = cv.GaussianBlur(
            cv.dilate(luz, cv.getStructuringElement(cv.MORPH_ELLIPSE, (9, 9))),
            (0, 0), 2)
        self.luz_color = media.astype(np.float32) / 255 * luz[:, :, None]
        # Una escena con media pantalla encendida no puede latir entera: cansa, y
        # a quien es sensible a los destellos le puede sentar mal.
        self.freno_luces = float(np.clip(1.25 - luz.mean() / .12, .25, 1))
        self.azar_luces = np.random.default_rng(zlib.crc32(b"luces")).random(
            (self.cuantas_luces, 4)).astype(np.float32)

    def _fuerza_luces(self, t):
        """Lo encendida que esta cada luz ahora. 1 = como en el dibujo."""
        np = self.np
        a, b, c, d = self.azar_luces.T
        if self.ficha.get("luces") == "brillo":
            # sube al empezar y respira despacio
            sube = min(1.0, .35 + t / 1.2)
            return 1 + (.9 if self.fuerte else .45) * sube * (
                1 + .18 * np.sin(t * 1.9 + a * 6.28))
        # PARPADEO DE TUBO VIEJO: casi siempre encendida, con bajones cortos y
        # sin compas. Dos ondas que no casan marcan cuando toca; como mucho dos
        # o tres bajones por segundo, y cada luz a su aire.
        onda = (np.sin(t * (4.1 + 2.2 * a) + b * 6.28)
                + np.sin(t * (6.7 + 2.6 * c) + d * 6.28)) / 2
        bajon = np.clip((onda - (.18 if self.fuerte else .42)) / .22, 0, 1)
        hondo = (.85 if self.fuerte else .55) * self.freno_luces
        temblor = .05 * np.sin(t * 17 + a * 6.28) * self.freno_luces
        return (1.25 if self.fuerte else 1.12) + temblor - (hondo + .1) * bajon

    def _pintar_luces(self, im, t, mx2, my2):
        cv, np = self.cv, self.np
        fuerza = self._fuerza_luces(t).astype(np.float32)
        fuerza[0] = 1
        capa = cv.GaussianBlur(fuerza[self.cual_luz], (0, 0), 2)
        # la luz misma: sube o se apaga donde esta dibujada
        cambio = self._a_media(self.luz_dibujo * (capa - 1), mx2, my2)
        im = im.astype(np.float32)
        # sin pasar del tope del canal que mas tiene: subirlos todos quema el
        # rojo, sigue subiendo el verde y un neon naranja acaba amarillo
        im *= np.minimum(1 + self._entero(cambio), 255 / np.maximum(im.max(2), 1)
                         )[:, :, None]
        # y lo que alumbra alrededor: un resplandor de su color, corto y largo
        chico = cv.resize(self.luz_color * np.clip(capa, 0, 2.2)[:, :, None],
                          (self.w2 // 4, self.h2 // 4), interpolation=cv.INTER_AREA)
        halo = (.9 * cv.GaussianBlur(chico, (0, 0), self.w2 / 260.0)
                + 1.5 * cv.GaussianBlur(chico, (0, 0), self.w2 / 60.0))
        halo = self._a_media(cv.resize(halo, (self.w2, self.h2)), mx2, my2)
        tope = (.75 if self.fuerte else .42)
        if self.ficha.get("luces") == "brillo":
            # que entre desde cero: en el primer fotograma es casi el dibujo
            tope *= min(1.0, .35 + t / 1.2)
        dentro = self._entero(self._a_media(self.luz_dibujo, mx2, my2))
        halo = (np.minimum(self._entero(halo) * tope, .8)
                * (1 - .75 * dentro)[:, :, None])
        return np.clip(im + (255 - np.minimum(im, 255)) * halo, 0, 255).astype(np.uint8)

    # ---- polvo

    def _preparar_polvo(self):
        cv, np = self.cv, self.np
        gris = cv.cvtColor(self.img, cv.COLOR_BGR2GRAY)
        self.luz = cv.GaussianBlur(
            cv.resize(gris, (self.w2, self.h2)).astype(np.float32) / 255,
            (0, 0), 40)
        self.motas = self.azar.random((520 if self.fuerte else 190, 5))

    def _pintar_polvo(self, im, t, mx, my, mx2, my2):
        cv, np = self.cv, self.np
        capa = np.zeros((self.h2, self.w2), np.float32)
        brillo, gordo = (3.6, 2.6) if self.fuerte else (2.6, 1.7)
        for a, b, v, r, f in self.motas:
            x = ((a + .03 * t * (v - .3) + .006 * np.sin(t * .8 + f * 9)) % 1) * self.w2
            y = ((b - .022 * t * (.3 + v)) % 1) * self.h2
            aqui = self.luz[min(int(y), self.h2 - 1), min(int(x), self.w2 - 1)]
            valor = min(1, aqui * brillo) * (.62 + .38 * np.sin(t * 1.3 + f * 20))
            cv.circle(capa, (int(x * 16), int(y * 16)),
                      int((.8 + gordo * r ** 3) * 16), float(valor), -1,
                      cv.LINE_AA, 4)
        capa = cv.GaussianBlur(capa, (0, 0), .9)
        capa = np.minimum(1, capa + .5 * cv.GaussianBlur(capa, (0, 0), 4))
        # y la luz respira: donde el dibujo ya tiene claridad, sube y baja
        claridad = self._entero(self._a_media(self.luz, mx2, my2))
        base, vaiven = (.22, .20) if self.fuerte else (.10, .09)
        sube = np.clip((claridad - .16) * 3.2, 0, 1) * (base + vaiven * np.sin(t * 1.7))
        im = np.clip(im * (1 + sube[:, :, None]), 0, 255)
        return self._aclarar(im, capa, (.62, .85, 1.))

    # ---- lluvia

    def _preparar_lluvia(self):
        cv, np = self.cv, self.np
        self.gotas = self.azar.random((2060, 5))
        # EL SUELO MOJADO: lo que esta abajo y se va acercando segun se baja.
        # Una persona de pie tiene la misma cercania de la cintura a los pies,
        # asi que queda fuera y no le tiemblan las piernas.
        baja = cv.Sobel(cv.GaussianBlur(self.cerca, (0, 0), 6), cv.CV_32F, 0, 1,
                        ksize=3) / 8 * self.h2
        altura = np.linspace(0, 1, self.h2, dtype=np.float32)[:, None]
        suelo = np.clip((baja - .5) / .7, 0, 1) * np.clip((altura - .62) / .14, 0, 1)
        self.suelo = cv.GaussianBlur(cv.erode(suelo, np.ones((9, 9), np.uint8)),
                                     (0, 0), 9)

    def _pintar_lluvia(self, im, t, mx, my, mx2, my2):
        cv, np = self.cv, self.np
        if self.fuerte:
            suelo = self._entero(self._a_media(self.suelo, mx2, my2))
            dx = suelo * (4 * np.sin(my * .085 - t * 6)
                          + 2.5 * np.sin(my * .19 + t * 8.3 + mx * .01))
            im = self._tomar(mx + dx.astype(np.float32), my)
        lejos = np.clip((.62 - self._a_media(self.cerca, mx2, my2)) / .15, 0, 1)
        capas = (((0, 1500, 15, 1.7, .34), (1500, 2060, 38, 2.9, .50))
                 if self.fuerte else
                 ((0, 600, 13, 1.5, .30), (1500, 1720, 30, 2.5, .40)))
        total = np.zeros((self.h2, self.w2), np.float32)
        # la velocidad va en altos de cuadro: en vertical es el doble de alto
        alto = self.h2 / 640.0
        for k, (desde, hasta, largo, vel, luz) in enumerate(capas):
            capa = np.zeros_like(total)
            for a, b, v, r, _ in self.gotas[desde:hasta]:
                y = ((b + vel / alto * t * (.85 + .3 * v)) % 1.15 - .1) * self.h2
                x = ((a - .09 * vel * t) % 1) * self.w2
                cv.line(capa, (int(x * 16), int(y * 16)),
                        (int((x - largo * .16) * 16), int((y + largo) * 16)),
                        float(luz * (.5 + r * .6)), 1, cv.LINE_AA, 4)
            # la fina cae DETRAS de lo que esta cerca; la gorda, delante de todo
            total += capa * (lejos if k == 0 else 1)
        total = cv.GaussianBlur(total, (0, 0), .75) * 1.5
        return self._aclarar(im, np.minimum(total, 1), (1., .93, .88))

    # ---- nieve

    def _preparar_nieve(self):
        self.copos = self.azar.random((2500, 6))

    def _pintar_nieve(self, im, t, mx, my, mx2, my2):
        cv, np = self.cv, self.np
        # (cuantos, radio, caida en altos de cuadro por segundo, luz, desenfoque)
        capas = (((1800, 1.05, .10, .72, .7), (520, 2.2, .17, .90, .8),
                  (62, 6.5, .34, .52, 3.2))
                 if self.fuerte else
                 ((800, .95, .08, .62, .7), (220, 1.9, .13, .85, .8),
                  (24, 5.2, .26, .45, 3.0)))
        lejos = np.clip((.62 - self._a_media(self.cerca, mx2, my2)) / .15, 0, 1)
        total = np.zeros((self.h2, self.w2), np.float32)
        # en vertical el cuadro es el doble de alto: la misma caida en pixeles
        alto = self.h2 / 640.0
        # El viento es lo RECORRIDO y no la velocidad: asi una racha empuja y
        # afloja, y ningun copo da un salto.
        viento = ((.050 if self.fuerte else .022) * t
                  + (.022 if self.fuerte else .010) * np.sin(t * .9))
        desde = 0
        for k, (cuantos, radio, caida, luz, borroso) in enumerate(capas):
            capa = np.zeros_like(total)
            for a, b, v, r, f, g in self.copos[desde:desde + cuantos]:
                y = ((b + caida / alto * t * (.75 + .5 * v)) % 1.12 - .06) * self.h2
                # cada copo se mece a su aire; el de cerca, mas
                x = ((a - viento * (1 + .8 * k) + (.006 + .005 * k)
                      * np.sin(t * (.9 + 1.3 * g) + f * 6.28)) % 1.08 - .04) * self.w2
                cv.circle(capa, (int(x * 16), int(y * 16)),
                          int(radio * (.6 + .8 * r) * 16),
                          float(luz * (.55 + .45 * f)), -1, cv.LINE_AA, 4)
            desde += cuantos
            capa = cv.GaussianBlur(capa, (0, 0), borroso)
            # los finos caen DETRAS de lo que esta cerca; los demas, delante
            total += capa * (lejos if k == 0 else 1)
        # un velo frio, muy leve: el aire con nieve no es negro limpio
        frio = np.array([1.05, 1.0, .95] if self.fuerte else [1.025, 1.0, .975],
                        np.float32)
        im = np.clip(im * frio, 0, 255)
        return self._aclarar(im, np.minimum(total, .95), (1., .98, .95))

    # ---- niebla

    def _preparar_niebla(self):
        cv, np = self.cv, self.np
        # Ruido que CASA consigo mismo por los bordes (filtrado en frecuencia):
        # se puede desplazar sin fin y no se ve ninguna costura.
        alto, ancho = self.h2, self.w2
        # En ondas por cada 960 pixeles: dos o tres son bancos; cien, grano.
        fy = np.fft.fftfreq(alto)[:, None] * 960
        fx = np.fft.rfftfreq(ancho)[None, :] * 960
        # los bancos son mas anchos que altos, que es como se tiende la niebla
        radio = np.hypot(fx, fy * 2.0)
        self.bancos = []
        for corte in (2.2, 5.0):
            azar = np.fft.rfft2(self.azar.standard_normal((alto, ancho)))
            filtro = 1 / (1 + (radio / corte) ** 3.2)
            filtro[0, 0] = 0
            capa = np.fft.irfft2(azar * filtro, s=(alto, ancho))
            bajo, arriba = np.percentile(capa, [3, 97])
            self.bancos.append(np.clip((capa - bajo) / (arriba - bajo), 0, 1)
                               .astype(np.float32))
        # del color del aire del dibujo: gris con un poco de su propio tono
        medio = self.img.reshape(-1, 3).mean(0)
        claro = np.percentile(cv.cvtColor(self.img, cv.COLOR_BGR2GRAY), 90)
        tono = medio / max(1.0, medio.mean())
        self.aire = (np.clip(.55 + .45 * tono, .8, 1.2)
                     * np.clip(claro * 1.25, 125, 210)).astype(np.float32)
        altura = np.linspace(0, 1, alto, dtype=np.float32)[:, None]
        self.peso_bajo = np.clip((altura - .45) / .5, 0, 1)

    def _deslizar(self, capa, dx, dy):
        cv, np = self.cv, self.np
        m = np.float32([[1, 0, dx % self.w2], [0, 1, dy % self.h2]])
        return cv.warpAffine(capa, m, (self.w2, self.h2), flags=cv.INTER_LINEAR,
                             borderMode=cv.BORDER_WRAP)

    def _pintar_niebla(self, im, t, mx, my, mx2, my2):
        np = self.np
        lejos = 1 - self._a_media(self.cerca, mx2, my2)
        ritmo = 1.0 if self.fuerte else .6
        a = self._deslizar(self.bancos[0], 26 * ritmo * t, 3 * np.sin(t * .5))
        b = self._deslizar(self.bancos[1], -17 * ritmo * t, 5 * np.sin(t * .37 + 1))
        banco = .6 * a + .4 * b
        banco = banco * banco * (3 - 2 * banco)
        # al fondo se come el dibujo; delante, solo jirones a ras de suelo
        densidad = lejos * (.22 + .78 * banco) + (1 - lejos) * self.peso_bajo * .55 * b
        tope = .78 if self.fuerte else .42
        d = self._entero(np.clip(densidad * tope, 0, .85))[:, :, None]
        return np.clip(im * (1 - d) + self.aire * d, 0, 255).astype(np.uint8)

    # ---- fuego

    def _preparar_fuego(self):
        cv, np = self.cv, self.np
        hsv = cv.cvtColor(cv.resize(self.img, (self.w2, self.h2)),
                          cv.COLOR_BGR2HSV)
        llama = ((hsv[:, :, 0] < 27) & (hsv[:, :, 2] > 190)
                 & (hsv[:, :, 1] > 110)).astype(np.uint8)
        # LA HOGUERA ES LA MANCHA GRANDE. Una cara iluminada por el fuego tiene
        # el mismo color que el fuego; si entrara, se le ondularia la cara.
        cuantas, etiquetas, medidas, centros = cv.connectedComponentsWithStats(
            cv.dilate(llama, np.ones((5, 5), np.uint8)))
        self.hay_llama = False
        self.foco = (.5, 1.02)
        mascara = np.zeros_like(llama)
        if cuantas > 1:
            mayor = 1 + int(np.argmax(medidas[1:, cv.CC_STAT_AREA]))
            mancha = llama * (etiquetas == mayor)
            # Y TIENE QUE SER NARANJA DE VERDAD. Una ventana encendida es clara
            # y palida; una llama tiene media mancha de color casi puro.
            vivo = ((hsv[:, :, 1] > 175) & (hsv[:, :, 0] < 24)
                    & (mancha > 0)).sum() / max(1, int(mancha.sum()))
            if (medidas[mayor, cv.CC_STAT_AREA] > .0008 * self.w2 * self.h2
                    and vivo > .45):
                mascara = mancha
                self.hay_llama = True
                self.foco = (centros[mayor][0] / self.w2, centros[mayor][1] / self.h2)
        self.llama = cv.GaussianBlur(mascara.astype(np.float32), (0, 0), 3)
        forma = self.w2 / float(self.h2)
        ancho = 1.0 if self.hay_llama else .55
        self.halo = np.exp(-(((self.gx + .5 - self.foco[0]) * forma * ancho) ** 2
                             + (self.gy + .5 - self.foco[1]) ** 2) / .16
                           ).astype(np.float32)
        self.pavesas = self.azar.random((190 if self.fuerte else 60, 5))

    def _pintar_fuego(self, im, t, mx, my, mx2, my2):
        cv, np = self.cv, self.np
        fuerza = 1.0 if self.fuerte else .5
        if self.hay_llama:
            oy, ox = np.mgrid[0:self.h2, 0:self.w2].astype(np.float32)
            dx = self._entero(13 * np.sin(oy * .05 + t * 10)
                              + 7 * np.sin(oy * .12 + t * 16 + ox * .03)) * fuerza
            dy = self._entero(12 * np.sin(ox * .07 + oy * .05 + t * 12)) * fuerza
            m = np.clip(self._entero(self._a_media(self.llama, mx2, my2)) * 1.6,
                        0, 1)[:, :, None]
            im = im * (1 - m) + self._tomar(mx + dx, my + dy) * m
        baile = .5 * np.sin(t * 9.1) + .3 * np.sin(t * 15.7 + 1) + .2 * np.sin(t * 23.3 + 2)
        halo = self._entero(self._a_media(self.halo, mx2, my2))[:, :, None]
        calor = np.array([.16, .36, .58], np.float32) * fuerza
        im = np.clip(im * (1 + halo * calor * (baile * .8 + .45)), 0, 255)
        capa = np.zeros((self.h2, self.w2), np.float32)
        ancho = .15 if self.hay_llama else 1.0
        for a, b, v, r, f in self.pavesas:
            k = (t * (.16 + .16 * v) + f) % 1
            x = (self.foco[0] + (a - .5) * ancho + .07 * k * np.sin(f * 30 + t * 2)
                 + (.05 + (.5 * v if self.hay_llama else 0)) * k) * self.w2
            y = (self.foco[1] - k * .75) * self.h2
            cv.circle(capa, (int(x * 16), int(y * 16)),
                      int((.8 + 1.7 * r * r) * 16),
                      float((1 - k) ** 1.3 * .95), -1, cv.LINE_AA, 4)
        capa = np.minimum(1, capa + .8 * cv.GaussianBlur(capa, (0, 0), 3))
        return self._aclarar(im, capa, (.25, .6, 1.))


def guardar_jpg(imagen, destino):
    """El fotograma en disco, para que lo cargue la pagina del render."""
    import cv2                                             # noqa: PLC0415
    bien, datos = cv2.imencode(".jpg", imagen, [cv2.IMWRITE_JPEG_QUALITY, 95])
    if not bien:
        raise RuntimeError(f"no se puede escribir {destino}")
    datos.tofile(destino)
    return destino


def muestra(imagen, ficha, destino, duracion=5.0, semilla="", fps=30, ancho=960):
    """Unos segundos de ESA escena animada, sin camara ni textos. -> destino"""
    hilos = max(1, (os.cpu_count() or 2) - 1)
    animador = Animador(imagen, ficha, duracion, semilla, hilos=hilos)
    alto = int(round(ancho * animador.h / animador.w / 2)) * 2
    temporal = f"{destino}.{os.getpid()}.mp4"
    with open(temporal + ".log", "w+", encoding="utf-8", errors="replace") as log:
        proceso = subprocess.Popen(
            [medios.ffmpeg(), "-y", "-loglevel", "error", "-f", "rawvideo",
             "-pix_fmt", "bgr24", "-s", f"{ancho}x{alto}", "-r", str(fps),
             "-i", "-", "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
             "-pix_fmt", "yuv420p", "-movflags", "+faststart", temporal],
            stdin=subprocess.PIPE, stderr=log, **medios.SIN_VENTANA)
        try:
            for numero in range(max(1, int(round(duracion * fps)))):
                cuadro = animador.cv.resize(
                    animador.fotograma(numero / float(fps)), (ancho, alto),
                    interpolation=animador.cv.INTER_AREA)
                proceso.stdin.write(cuadro.tobytes())
        finally:
            try:
                proceso.stdin.close()
            except OSError:
                pass
            codigo = proceso.wait(timeout=120)
        log.seek(0)
        dicho = log.read()[-300:]
    medios.borrar(temporal + ".log")
    if codigo != 0 or not os.path.exists(temporal):
        raise RuntimeError(f"ffmpeg no ha podido hacer la muestra: {dicho}")
    medios.reemplazar(temporal, destino)
    return destino


# ------------------------------------------------------- en su propio proceso

#: DE UNO EN UNO. El modelo ocupa medio giga y las muestras usan casi todos los
#: nucleos: tres a la vez no acaban antes, y pueden dejar sin memoria al montaje.
_TURNO = threading.Lock()


def lanzar(orden, carpeta, limite_s=1800):
    """Corre una orden de este modulo en otro proceso, y espera.

    Aparte y no aqui dentro porque quien llama es el SERVIDOR: el modelo se
    quedaria en su memoria para siempre, y un fallo de una libreria nativa se
    lo llevaria por delante.
    """
    os.makedirs(carpeta, exist_ok=True)
    ficha = os.path.join(carpeta, f"animacion_{os.getpid()}_{threading.get_ident()}.json")
    medios.escribir_json(ficha, orden)
    interprete = sys.executable
    if os.path.basename(interprete).lower() == "pythonw.exe":
        interprete = os.path.join(os.path.dirname(interprete), "python.exe")
    try:
        with _TURNO:
            proceso = subprocess.run(
                [interprete, os.path.abspath(__file__), "--orden", ficha],
                capture_output=True, text=True, encoding="utf-8",
                errors="replace", timeout=limite_s, **medios.SIN_VENTANA)
    finally:
        medios.borrar(ficha)
    if proceso.returncode != 0:
        lineas = [x for x in (proceso.stderr or "").strip().splitlines() if x.strip()]
        raise RuntimeError(lineas[-1].split("Error: ", 1)[-1][-400:] if lineas
                           else f"la animacion salio con {proceso.returncode}")


def _main(argv=None):
    import argparse                                        # noqa: PLC0415
    lector = argparse.ArgumentParser(description="Anima escenas")
    lector.add_argument("--orden", required=True)
    with open(lector.parse_args(argv).orden, "r", encoding="utf-8") as fh:
        orden = json.load(fh)
    if orden.get("profundidad"):
        preparar_profundidad(orden["profundidad"])
    if orden.get("muestra"):
        muestra(**orden["muestra"])
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())

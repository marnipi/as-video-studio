"""
Pruebas del modo economico de imagen (Batch API de OpenAI), sin salir a la red.

Lo que se protege:
  - que las peticiones que llegan a la vez salgan en UN lote y que cada una
    reciba SU imagen (las rondas de las cadenas dependen de eso);
  - que lo que el lote no devuelva -- un plano rechazado, un lote que falla --
    se termine por la via normal: una tanda nunca se queda colgada;
  - que un lote grande se parta por tamano;
  - que el coste de un plano por lote se anote a mitad de precio;
  - el ajuste `modo_imagen` y quien entra en modo economico (los retoques
    sueltos no).
"""
import base64
import json
import os
import shutil
import sys
import tempfile
import threading

TEMPORAL = tempfile.mkdtemp(prefix="prueba_imagen_economica_")
os.environ["ESTUDIO_SECRETOS"] = os.path.join(TEMPORAL, "secretos")
os.environ["ESTUDIO_AJUSTES"] = os.path.join(TEMPORAL, "ajustes.json")
os.environ["ESTUDIO_ESTADISTICAS"] = os.path.join(TEMPORAL, "estadisticas.json")
os.environ.pop("ESTUDIO_SIMULAR", None)

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import ajustes  # noqa: E402
import comun  # noqa: E402
import p6_assets  # noqa: E402
from nucleo import coste as COSTE  # noqa: E402

imagen = comun.cargar_motor("imagen_openai", "imagen.py")

fallos = []
cuenta = [0]


def comprobar(titulo, condicion, detalle=""):
    cuenta[0] += 1
    if condicion:
        print(f"  ok   {titulo}")
    else:
        print(f"  FALLA {titulo}" + (f"   -> {detalle}" if detalle else ""))
        fallos.append(titulo)


def igual(titulo, obtenido, esperado):
    comprobar(titulo, obtenido == esperado, f"esperaba {esperado!r}, salio {obtenido!r}")


class Respuesta:
    def __init__(self, codigo, datos=None, texto=None):
        self.status_code = codigo
        self._datos = datos
        self.text = texto if texto is not None else json.dumps(datos or {})
        self.headers = {}

    def json(self):
        return self._datos


USO = {"input_tokens": 6000, "output_tokens": 158,
       "input_tokens_details": {"text_tokens": 4000, "image_tokens": 2000}}


class OpenAIFalso:
    """Files + Batches + images/edits, en memoria.

    `rechazar` son prompts que el lote devuelve con error; `estado_final` es
    como acaba el lote ('completed' o 'failed').
    """

    def __init__(self, rechazar=(), estado_final="completed", sin_credito=()):
        self.rechazar = set(rechazar)
        self.estado_final = estado_final
        # como lo hace OpenAI de verdad: los rechazados NO van en la salida,
        # van en el fichero de errores (error_file_id)
        self.sin_credito = set(sin_credito)
        self.lotes = []            # lineas de cada lote creado
        self.normales = []         # prompts pedidos por la via normal
        self.ficheros = {}
        self.cerrojo = threading.Lock()

    def post(self, url, headers=None, data=None, files=None, json=None, timeout=None):
        with self.cerrojo:
            if url.endswith("/files"):
                contenido = files["file"][1]
                fid = f"file-{len(self.ficheros)}"
                self.ficheros[fid] = contenido.decode()
                return Respuesta(200, {"id": fid})
            if url.endswith("/batches"):
                lineas = [__import__("json").loads(l) for l in
                          self.ficheros[json["input_file_id"]].splitlines() if l]
                self.lotes.append(lineas)
                return Respuesta(200, {"id": f"batch_{len(self.lotes)}",
                                       "status": "validating"})
            if url.endswith("/images/edits"):
                self.normales.append(data["prompt"])
                return Respuesta(200, {"data": [{"b64_json": base64.b64encode(
                    b"normal:" + data["prompt"].encode()).decode()}], "usage": USO})
        raise AssertionError(f"POST inesperado: {url}")

    def get(self, url, headers=None, timeout=None):
        with self.cerrojo:
            if "/batches/" in url:
                n = int(url.rsplit("_", 1)[1])
                if self.estado_final != "completed":
                    return Respuesta(200, {"id": f"batch_{n}", "status": self.estado_final,
                                           "errors": {"data": [{"message": "roto"}]}})
                return Respuesta(200, {"id": f"batch_{n}", "status": "completed",
                                       "output_file_id": f"out-{n}",
                                       **({"error_file_id": f"err-{n}"}
                                          if self.sin_credito else {})})
            if "/files/err-" in url:
                n = int(url.split("/files/err-")[1].split("/")[0])
                errores = [{"custom_id": l["custom_id"], "response": {
                    "status_code": 429, "body": {"error": {
                        "code": "insufficient_quota",
                        "message": "You exceeded your current quota"}}}}
                    for l in self.lotes[n - 1]
                    if l["body"]["prompt"] in self.sin_credito]
                return Respuesta(200, texto="\n".join(__import__("json").dumps(e)
                                                       for e in errores))
            if "/files/out-" in url:
                n = int(url.split("/files/out-")[1].split("/")[0])
                salida = []
                for linea in self.lotes[n - 1]:
                    prompt = linea["body"]["prompt"]
                    if prompt in self.sin_credito:
                        continue           # va en el fichero de errores
                    if prompt in self.rechazar:
                        cuerpo = {"error": {"message": "rejected by the safety system"}}
                        salida.append({"custom_id": linea["custom_id"],
                                       "response": {"status_code": 400, "body": cuerpo}})
                        continue
                    png = base64.b64encode(b"lote:" + prompt.encode()).decode()
                    salida.append({"custom_id": linea["custom_id"],
                                   "response": {"status_code": 200,
                                                "body": {"data": [{"b64_json": png}],
                                                         "usage": USO}}})
                return Respuesta(200, texto="\n".join(__import__("json").dumps(s)
                                                       for s in salida))
        raise AssertionError(f"GET inesperado: {url}")


def montar(falso):
    imagen.requests.post = falso.post
    imagen.requests.get = falso.get


def en_paralelo(prompts, refs):
    salidas = {}

    def uno(prompt):
        salidas[prompt] = imagen.generar(prompt, refs, quality="low",
                                         tamano="apaisado", economico=True)
    hilos = [threading.Thread(target=uno, args=(p,)) for p in prompts]
    for h in hilos:
        h.start()
    for h in hilos:
        h.join(timeout=30)
    return salidas


try:
    # una cuenta de mentira, sin freno ni cubo: aqui no se mide el ritmo
    cuenta_falsa = imagen._Cuenta("prueba", "sk-prueba")
    imagen._cuentas = lambda: [cuenta_falsa]
    imagen._esperar_turno = lambda cuenta=None: None
    imagen._pedir_ficha = lambda cuantas=1, cuenta=None: None
    imagen._calibrar = lambda r, cuenta=None: None
    imagen._quizas_subir = lambda cuenta: None
    imagen.LOTE_SILENCIO_S = 0.3
    imagen.LOTE_JUNTAR_MAX_S = 3.0
    imagen.LOTE_SONDEO_S = 0.01
    requests_real = (imagen.requests.post, imagen.requests.get)

    ref = os.path.join(TEMPORAL, "ref.png")
    with open(ref, "wb") as fh:
        fh.write(b"\x89PNG falso")

    print("lo que llega a la vez sale en UN lote")
    falso = OpenAIFalso()
    montar(falso)
    salidas = en_paralelo(["plano A", "plano B", "plano C"], [ref])
    igual("un solo lote", len(falso.lotes), 1)
    igual("con las tres peticiones", len(falso.lotes[0]) if falso.lotes else 0, 3)
    igual("ninguna por la via normal", falso.normales, [])
    comprobar("cada una recibe SU imagen",
              all(salidas[p][0] == b"lote:" + p.encode() for p in salidas)
              and len(salidas) == 3, {k: v[0] for k, v in salidas.items()})
    meta = salidas["plano A"][1]
    comprobar("la ficha dice que fue por lote", meta.get("lote") is True, meta)
    igual("con su usage", meta.get("usage"), USO)
    linea = falso.lotes[0][0]
    igual("la linea va a /v1/images/edits", linea["url"], "/v1/images/edits")
    igual("con el mismo modelo", linea["body"]["model"], imagen.MODELO)
    comprobar("y las referencias como data URL",
              linea["body"]["images"][0]["image_url"].startswith("data:image/png;base64,"))

    print("lo que el lote no devuelve va por la via normal")
    falso = OpenAIFalso(rechazar={"plano malo"})
    montar(falso)
    salidas = en_paralelo(["plano bueno", "plano malo"], [ref])
    igual("el rechazado se pide por la normal", falso.normales, ["plano malo"])
    igual("y sale", salidas["plano malo"][0], b"normal:plano malo")
    comprobar("sin la marca de lote", not salidas["plano malo"][1].get("lote"))
    igual("el bueno sale del lote", salidas["plano bueno"][0], b"lote:plano bueno")

    print("un lote que falla entero no deja a nadie colgado")
    falso = OpenAIFalso(estado_final="failed")
    montar(falso)
    salidas = en_paralelo(["x1", "x2"], [ref])
    igual("los dos por la via normal", sorted(falso.normales), ["x1", "x2"])
    comprobar("y los dos salen", sorted(v[0] for v in salidas.values())
              == [b"normal:x1", b"normal:x2"])

    print("sin credito a media ronda: el motivo se lee y la tanda para con el aviso")
    falso = OpenAIFalso(sin_credito={"sin saldo"})
    montar(falso)
    resultados = {}

    def uno_sin_saldo(prompt):
        try:
            resultados[prompt] = imagen.generar(prompt, [ref], economico=True)[0]
        except imagen.SinSaldo as aviso:
            resultados[prompt] = aviso
    hilos = [threading.Thread(target=uno_sin_saldo, args=(p,))
             for p in ("con saldo", "sin saldo")]
    for h in hilos:
        h.start()
    for h in hilos:
        h.join(timeout=30)
    igual("el que salio, sale", resultados.get("con saldo"), b"lote:con saldo")
    comprobar("el rechazado por credito da SinSaldo (el aviso de recargar)",
              isinstance(resultados.get("sin saldo"), imagen.SinSaldo),
              resultados.get("sin saldo"))
    igual("y no se paga otro intento por la via normal", falso.normales, [])
    cuenta_falsa.sin_saldo = False

    print("sin referencias no hay lote: va por /generations como siempre")
    llamadas = []
    imagen.requests.post = lambda url, **kw: (llamadas.append(url), Respuesta(
        200, {"data": [{"b64_json": base64.b64encode(b"g").decode()}], "usage": USO}))[1]
    png, meta = imagen.generar("sin refs", [], economico=True)
    comprobar("una llamada a /generations", llamadas == [imagen.API_URL_SIN_REFS], llamadas)

    print("una ronda grande se parte por tamano")
    viejo = imagen.LOTE_MAX_BYTES
    imagen.LOTE_MAX_BYTES = 200 * 1024
    pedidos = [imagen._Pedido(f"p{i}", [ref], "low", "apaisado") for i in range(5)]
    trozos = imagen._partir_por_tamano(pedidos)
    imagen.LOTE_MAX_BYTES = viejo
    igual("en trozos de lo que cabe", [len(t) for t in trozos], [3, 2])
    igual("sin perder ninguno", sum(len(t) for t in trozos), 5)

    imagen.requests.post, imagen.requests.get = requests_real

    print("muchos hilos preparando a la vez la MISMA referencia")
    from PIL import Image
    origen = os.path.join(TEMPORAL, "hoja.png")
    Image.new("L", (1400, 900), 128).save(origen)
    cache = os.path.join(TEMPORAL, "_refs")
    errores, rutas = [], []

    def normalizar_uno():
        try:
            rutas.append(imagen.normalizar(origen, cache))
        except Exception as fallo:              # noqa: BLE001
            errores.append(repr(fallo))
    for _ in range(5):                          # varias tandas, por si acaso
        for f in os.listdir(cache) if os.path.isdir(cache) else []:
            os.remove(os.path.join(cache, f))
        hilos = [threading.Thread(target=normalizar_uno) for _ in range(40)]
        for h in hilos:
            h.start()
        for h in hilos:
            h.join()
    igual("ningun hilo falla (antes: No such file or directory ... .tmp)",
          errores[:3], [])
    igual("todos devuelven el mismo fichero", len(set(rutas)), 1)
    comprobar("que se puede abrir y esta en RGBA",
              Image.open(rutas[0]).mode == "RGBA" if rutas else False)
    comprobar("y no quedan temporales sueltos",
              not [f for f in os.listdir(cache) if f.endswith(".tmp")],
              os.listdir(cache))

    print("el coste por lote es la mitad")
    normal, _ = COSTE.coste_openai(USO, "1536x1024", "low")
    por_lote, procedencia = COSTE.coste_openai(USO, "1536x1024", "low", lote=True)
    comprobar("hay tarifa", normal is not None and normal > 0, normal)
    if normal:
        igual("la mitad exacta", round(por_lote, 6), round(normal / 2, 6))
    comprobar("y lo dice", procedencia.get("lote") is True, procedencia)

    print("el ajuste")
    igual("por defecto, rapido", ajustes.modo_imagen(), "rapido")
    ajustes.guardar({"modo_imagen": "economico"})
    igual("se guarda", ajustes.modo_imagen(), "economico")
    try:
        ajustes.guardar({"modo_imagen": "gratis"})
        comprobar("un modo desconocido se rechaza", False)
    except ValueError:
        comprobar("un modo desconocido se rechaza", True)

    print("quien va en modo economico")
    comprobar("la tanda entera", p6_assets._modo_economico(None))
    comprobar("una tanda de muchos planos",
              p6_assets._modo_economico([f"escena:S{i:03d}" for i in range(20)]))
    comprobar("un retoque suelto NO", not p6_assets._modo_economico(["escena:S001"]))
    ajustes.guardar({"modo_imagen": "rapido"})
    comprobar("en modo rapido, nada", not p6_assets._modo_economico(None))
finally:
    shutil.rmtree(TEMPORAL, ignore_errors=True)

print()
if fallos:
    print(f"{len(fallos)} de {cuenta[0]} comprobaciones FALLAN")
    sys.exit(1)
print(f"OK: {cuenta[0]} comprobaciones pasan")

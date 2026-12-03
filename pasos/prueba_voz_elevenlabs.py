"""
Pruebas de la voz con ElevenLabs, sin salir a la red.

Lo que se protege:
  - que un video o un estilo de antes (voz de Cartesia) siga resolviendo
    EXACTAMENTE la misma configuracion: si cambiara, su voz quedaria obsoleta;
  - que una voz de ElevenLabs se reconozca por su id y vaya por su motor;
  - el paso de marcas por caracter a marcas por palabra, que es de lo que vive
    el montaje entero;
  - la traduccion de las anotaciones de voz al dialecto de ElevenLabs;
  - la toma entera de punta a punta con el motor doblado: trozos, reparto de
    palabras entre bloques y aire entre bloques;
  - la clave en el almacen y el ajuste del proveedor.
"""
import json
import os
import shutil
import struct
import sys
import tempfile

# TODO LO QUE ESCRIBE, A UNA CARPETA DE USAR Y TIRAR, y antes de importar nada:
# las rutas de secretos y ajustes se fijan al importar los modulos.
TEMPORAL = tempfile.mkdtemp(prefix="prueba_elevenlabs_")
os.environ["ESTUDIO_SECRETOS"] = os.path.join(TEMPORAL, "secretos")
os.environ["ESTUDIO_AJUSTES"] = os.path.join(TEMPORAL, "ajustes.json")
os.environ["ESTUDIO_ESTADISTICAS"] = os.path.join(TEMPORAL, "estadisticas.json")
os.environ.pop("ESTUDIO_SIMULAR", None)
os.environ.pop("ELEVENLABS_API_KEY", None)

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import ajustes  # noqa: E402
import claves  # noqa: E402
import comun  # noqa: E402
import marcas_tts  # noqa: E402
import p4_voz  # noqa: E402

motor_el = comun.cargar_motor("voz_elevenlabs", "voz.py")

VOZ_EL = "JBFqnCBsd6RMkjVDRZzb"
VOZ_CARTESIA = "b042270c-d46f-4d4f-8fb0-7dd7c5fe5615"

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


def alineacion_de(texto, por_letra=0.05):
    """Una alignment como la que devuelve ElevenLabs: caracter a caracter."""
    letras, inicios, finales = [], [], []
    reloj = 0.0
    for letra in texto:
        letras.append(letra)
        inicios.append(round(reloj, 3))
        reloj += por_letra
        finales.append(round(reloj, 3))
    return {"characters": letras, "character_start_times_seconds": inicios,
            "character_end_times_seconds": finales}


try:
    print("\n== de que proveedor es una voz ==")
    igual("un UUID es de Cartesia", p4_voz.proveedor_de_voz(VOZ_CARTESIA), "cartesia")
    igual("veinte caracteres son de ElevenLabs", p4_voz.proveedor_de_voz(VOZ_EL),
          "elevenlabs")
    igual("sin voz no se sabe", p4_voz.proveedor_de_voz(""), "")

    print("\n== un video de antes resuelve lo mismo que resolvia ==")
    antes = p4_voz.resolver_params({"voz_id": VOZ_CARTESIA, "velocidad": "slow",
                                    "emociones": ["curiosity"]})
    comprobar("sin clave 'proveedor' en la configuracion de Cartesia",
              "proveedor" not in antes, sorted(antes))
    comprobar("ni 'voice_settings'", "voice_settings" not in antes)
    igual("modelo de Cartesia por defecto", antes["modelo"], p4_voz.MODELO_POR_DEFECTO)
    igual("controles de sonic-3", antes["controles_por"], "generation_config")
    sin_voz = p4_voz.resolver_params({})
    comprobar("sin voz ni proveedor sigue siendo Cartesia",
              not p4_voz.es_elevenlabs(sin_voz) and
              sin_voz["voz_id"] == p4_voz.motor.VOCES["es"]["id"])

    print("\n== una voz de ElevenLabs va por ElevenLabs ==")
    el = p4_voz.resolver_params({"voz_id": VOZ_EL, "velocidad": "slow",
                                 "modelo": "sonic-3.5"})
    comprobar("proveedor elevenlabs", p4_voz.es_elevenlabs(el))
    igual("un modelo de Cartesia no vale aqui: el de ElevenLabs por defecto",
          el["modelo"], motor_el.MODELO_POR_DEFECTO)
    comprobar("la velocidad viaja en voice_settings, dentro de rango",
              motor_el.SPEED_MIN <= el["voice_settings"].get("speed", 0) < 1.0,
              el["voice_settings"])
    normal = p4_voz.resolver_params({"voz_id": VOZ_EL})
    igual("a velocidad normal no se manda speed", normal["voice_settings"], {})
    por_ajuste = p4_voz.resolver_params({"proveedor": "elevenlabs", "idioma": "es"})
    comprobar("sin voz pero con proveedor escrito: la voz por defecto de ElevenLabs",
              p4_voz.es_elevenlabs(por_ajuste)
              and por_ajuste["voz_id"] == motor_el.VOCES["es"]["id"])
    mezcla = p4_voz.resolver_params({"proveedor": "elevenlabs", "voz_id": VOZ_CARTESIA})
    comprobar("la voz elegida manda sobre el proveedor escrito",
              not p4_voz.es_elevenlabs(mezcla))
    try:
        p4_voz.resolver_params({"proveedor": "otro"})
        comprobar("un proveedor desconocido se rechaza", False)
    except ValueError:
        comprobar("un proveedor desconocido se rechaza", True)

    print("\n== de caracteres a palabras ==")
    texto = 'Hola, mundo. <break time="0.7s" /> El G-P-T va.'
    palabras = motor_el.palabras_de_alineacion(alineacion_de(texto))
    igual("palabras sin la etiqueta", [p["w"] for p in palabras],
          ["Hola,", "mundo.", "El", "G-P-T", "va."])
    igual("la primera empieza en cero", palabras[0]["s"], 0.0)
    comprobar("los tiempos crecen", all(a["e"] <= b["s"] + 1e-9
                                        for a, b in zip(palabras, palabras[1:])))
    desplazadas = motor_el.palabras_de_alineacion(alineacion_de("Uno dos"), desde=10.0)
    igual("con 'desde' los tiempos se corren", desplazadas[0]["s"], 10.0)
    igual("alineacion vacia, ninguna palabra", motor_el.palabras_de_alineacion({}), [])

    print("\n== las anotaciones, al dialecto de ElevenLabs ==")
    saneado = marcas_tts.sanear(
        '<speed ratio="0.9"/>El <spell>MFA</spell> fallo.<break time="700ms"/>'
        '<emotion value="sad"/>Y ya.')
    traducido = marcas_tts.para_elevenlabs(saneado)
    comprobar("el break pasa a segundos", '<break time="0.7s" />' in traducido, traducido)
    comprobar("la sigla va con guiones", "M-F-A" in traducido, traducido)
    comprobar("sin speed, emotion ni spell",
              not any(x in traducido for x in ("<speed", "<emotion", "<spell")),
              traducido)
    igual("lo que se oye sigue siendo lo mismo",
          motor_el.palabras_de_alineacion(alineacion_de(traducido)) and
          [p4_voz.motor._normalizar(p["w"]) for p in
           motor_el.palabras_de_alineacion(alineacion_de(traducido))],
          [p4_voz.motor._normalizar(w) for w in marcas_tts.limpiar(saneado).split()])

    print("\n== audio ==")
    pcm24 = struct.pack("<2400h", *([1000] * 2400))           # 0,1 s a 24 kHz
    pcm44 = motor_el.remuestrear(pcm24)
    igual("0,1 s siguen siendo 0,1 s a 44,1 kHz", len(pcm44) // 2, 4410)
    igual("la amplitud se conserva", struct.unpack("<h", pcm44[200:202])[0], 1000)
    igual("partir respeta el tope sin cortar textos",
          motor_el.partir(["a" * 5, "b" * 5, "c" * 5], 11), ["a" * 5 + " " + "b" * 5, "c" * 5])

    print("\n== la toma entera, con el motor doblado ==")
    pedidas = []

    def tts_doblado(api_key, voz_id, piezas, modelo, idioma, ajustes_voz, progreso):
        pedidas.append({"voz": voz_id, "piezas": list(piezas), "modelo": modelo,
                        "ajustes": ajustes_voz})
        palabras, reloj = [], 0.0
        for pieza in piezas:
            for palabra in motor_el.palabras_de_alineacion(alineacion_de(pieza)):
                palabras.append({"w": palabra["w"], "s": round(reloj, 3),
                                 "e": round(reloj + 0.3, 3)})
                reloj += 0.35
        pcm = b"\x00\x00" * int((reloj + 0.2) * motor_el.SR)
        return pcm, palabras

    class Doble:
        def __getattr__(self, nombre):
            if nombre == "tts_por_trozos":
                return tts_doblado
            if nombre == "cargar_api_key":
                return lambda: "clave-de-prueba"
            return getattr(motor_el, nombre)

    real = p4_voz.motor_el
    p4_voz.motor_el = Doble()
    destino = os.path.join(TEMPORAL, "toma")
    try:
        bloques = [
            {"id": "B001", "texto": 'Empieza el relato.<break time="900ms"/>',
             "abre_seccion": True},
            {"id": "B002", "texto": "El <spell>FBI</spell> no sabia nada."},
            {"id": "B003", "texto": "Y entonces todo cambio.", "abre_seccion": True},
        ]
        cfg = p4_voz.resolver_params({"voz_id": VOZ_EL, "hueco_minimo": 1.0})
        salidas = p4_voz.sintetizar_bloques(bloques, destino, cfg)
    finally:
        p4_voz.motor_el = real

    igual("una peticion con las secciones como trozos", len(pedidas), 1)
    igual("dos secciones declaradas, dos trozos", len(pedidas[0]["piezas"]), 2)
    comprobar("los trozos van traducidos",
              all("<spell>" not in p for p in pedidas[0]["piezas"])
              and "F-B-I" in pedidas[0]["piezas"][0], pedidas[0]["piezas"])
    igual("con la voz elegida", pedidas[0]["voz"], VOZ_EL)
    igual("todas las palabras habladas en las marcas", len(salidas["palabras"]), 12)
    comprobar("cada bloque con su tramo de audio",
              all(b["t_in"] is not None and b["t_out"] is not None
                  for b in salidas["bloques"]), salidas["bloques"])
    comprobar("el aire entre bloques se ha anadido", salidas["silencio_anadido"] > 0,
              salidas["silencio_anadido"])
    igual("los controles dicen quien la grabo", salidas["controles"].get("proveedor"),
          "elevenlabs")
    with open(salidas["pista"], "rb") as fh:
        cabecera = fh.read(44)
    igual("la pista es un WAV a 44,1 kHz", struct.unpack("<I", cabecera[24:28])[0], 44100)
    duracion_fichero = (os.path.getsize(salidas["pista"]) - 44) / (2 * 44100)
    comprobar("la duracion apuntada es la del fichero",
              abs(duracion_fichero - salidas["duracion"]) < 0.01,
              (duracion_fichero, salidas["duracion"]))

    print("\n== la clave en el almacen ==")
    resumen = claves.guardar({"elevenlabs": {"clave": "sk_prueba_1234567890abcd"}})
    comprobar("puesta y tapada", resumen["elevenlabs"]["puesta"]
              and resumen["elevenlabs"]["cola"] == "…abcd", resumen["elevenlabs"])
    resumen = claves.guardar({"cartesia": {"clave": "otra"}})
    comprobar("guardar otra no borra la de ElevenLabs", resumen["elevenlabs"]["puesta"])
    with open(claves.FICHERO_ENV, encoding="utf-8") as fh:
        comprobar("se espeja en el .env", "ELEVENLABS_API_KEY=sk_prueba_1234567890abcd"
                  in fh.read())
    igual("el motor la lee del almacen", motor_el.cargar_api_key(),
          "sk_prueba_1234567890abcd")

    print("\n== el ajuste ==")
    igual("por defecto, Cartesia", ajustes.proveedor_voz(), "cartesia")
    ajustes.guardar({"proveedor_voz": "elevenlabs"})
    igual("se guarda", ajustes.proveedor_voz(), "elevenlabs")
    igual("y el paso de voz lo ve", p4_voz.proveedor_de_configuracion(), "elevenlabs")
    try:
        ajustes.guardar({"proveedor_voz": "otro"})
        comprobar("un proveedor desconocido no se guarda", False)
    except ValueError:
        comprobar("un proveedor desconocido no se guarda", True)

    print("\n== el catalogo de ElevenLabs ==")
    ficha = p4_voz._ficha_voz_elevenlabs({
        "voice_id": VOZ_EL, "name": "Mi voz", "category": "cloned",
        "labels": {"gender": "male", "accent": "castilian"},
        "verified_languages": [{"language": "es", "locale": "es-ES"}]})
    comprobar("una clonada es propia", ficha["publica"] is False)
    igual("idioma y pais", (ficha["idioma"], ficha["pais"]), ("es", "ES"))
    fabrica = p4_voz._ficha_voz_elevenlabs({"voice_id": "a" * 20, "name": "George",
                                            "category": "premade",
                                            "labels": {"accent": "british",
                                                       "language": "en"}})
    lista = p4_voz._filtrar_idioma_elevenlabs([fabrica, ficha], "es")
    igual("las propias primero", [f["nombre"] for f in lista], ["Mi voz", "George"])
    comprobar("una de fabrica en otro idioma se queda, marcada como no nativa",
              lista[1]["nativa"] is False)

    print("\n== una clave que graba pero no lee las voces ==")

    class SinPermiso:
        def __getattr__(self, nombre):
            if nombre == "descargar_voces":
                def falla(api_key, paginas=20):
                    raise RuntimeError("ElevenLabs /voices HTTP 401: missing_permissions: "
                                       "The API key you used is missing the permission "
                                       "voices_read to execute this operation.")
                return falla
            if nombre == "cargar_api_key":
                return lambda: "clave-recortada"
            return getattr(motor_el, nombre)

    real, cache_real = p4_voz.motor_el, p4_voz.RUTA_CACHE_VOCES_EL
    p4_voz.motor_el = SinPermiso()
    p4_voz.RUTA_CACHE_VOCES_EL = os.path.join(TEMPORAL, "voces_el.json")
    try:
        voces = p4_voz.listar_voces("es", refrescar=True, proveedor="elevenlabs")
        comprobar("el catalogo no falla: ensena la voz de fabrica",
                  [v["id"] for v in voces] == [motor_el.VOCES["es"]["id"]], voces)
    finally:
        p4_voz.motor_el, p4_voz.RUTA_CACHE_VOCES_EL = real, cache_real
finally:
    shutil.rmtree(TEMPORAL, ignore_errors=True)

print()
if fallos:
    print(f"{len(fallos)} de {cuenta[0]} comprobaciones FALLAN")
    sys.exit(1)
print(f"OK: {cuenta[0]} comprobaciones pasan")

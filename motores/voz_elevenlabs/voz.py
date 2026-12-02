"""
Motor de voz: ElevenLabs con marcas de tiempo por CARACTER.

El otro motor, el de siempre, es Cartesia (`motores/voz_cartesia`). Este existe
para poder narrar con las voces de ElevenLabs --las de su biblioteca y las
clonadas en la cuenta-- sin que nada aguas abajo se entere: devuelve lo mismo
que devuelve Cartesia, PCM s16le mono a 44,1 kHz y una lista de palabras
[{"w","s","e"}] con tiempos absolutos.

Lo que cambia por dentro
------------------------
1. ElevenLabs no da marcas por PALABRA sino por CARACTER
   (`/with-timestamps` -> alignment.characters + tiempos de inicio y fin). Las
   palabras se rehacen aqui juntando caracteres hasta cada espacio, y lo que va
   entre < y > (un <break/>) no cuenta: no es una palabra que se oiga.

2. El PCM a 44,1 kHz es solo de los planes Pro en adelante; a 24 kHz lo da
   cualquier plan. Se pide a 24 kHz y se remuestrea aqui, porque todo el
   Estudio --el aire entre bloques, el cosido de una seccion regrabada, el
   montaje-- hace la aritmetica con 44.100 muestras por segundo.

3. Una peticion tiene tope de caracteres (10.000 en multilingual v2), asi que
   una toma larga va en TROZOS encadenados con `previous_request_ids` y
   `next_text`: es lo que ElevenLabs llama «request stitching» y lo que hace
   que la entonacion no arranque en frio en cada trozo. Los tiempos de cada
   trozo empiezan en cero y se corren aqui por lo que ya va grabado.

Uso:
    python voz.py --texto "Hola, esto es una prueba." --out prueba.wav [--voz ID]
"""
import argparse
import base64
import json
import os
import re
import struct
import sys

import requests

API = "https://api.elevenlabs.io"
SR = 44100
#: Lo que se pide a la API: lo da cualquier plan (44,1 kHz solo el Pro).
SR_API = 24000

MODELOS = ("eleven_multilingual_v2", "eleven_turbo_v2_5", "eleven_flash_v2_5")
MODELO_POR_DEFECTO = "eleven_multilingual_v2"

#: Solo estos aceptan `language_code`; multilingual v2 deduce el idioma del
#: texto y contesta 400 si se le pasa.
MODELOS_CON_IDIOMA = ("eleven_turbo_v2_5", "eleven_flash_v2_5")

#: Tope de caracteres por peticion de cada modelo, con margen. Por encima se
#: parte en trozos (ver `tts_por_trozos`).
TOPE_CARACTERES = {"eleven_multilingual_v2": 9000,
                   "eleven_turbo_v2_5": 30000,
                   "eleven_flash_v2_5": 30000}

#: Rango de `voice_settings.speed`. Fuera de el la API contesta 400.
SPEED_MIN, SPEED_MAX = 0.7, 1.2

#: Voces por defecto: de las «premade», que estan en TODAS las cuentas sin
#: anadirlas a la biblioteca. Son multilingues: multilingual v2 las hace hablar
#: castellano. Una voz nativa o la clonada del canal se elige en la pantalla.
VOCES = {
    "es": {"id": "JBFqnCBsd6RMkjVDRZzb", "nombre": "George"},
    "en": {"id": "JBFqnCBsd6RMkjVDRZzb", "nombre": "George"},
}

#: Ajustes de voz por defecto. Mas estabilidad que la de fabrica (0,5): una
#: narracion documental quiere la misma voz de principio a fin, no una
#: interpretacion que cambia de animo entre trozos.
AJUSTES_POR_DEFECTO = {"stability": 0.6, "similarity_boost": 0.75,
                       "style": 0.0, "use_speaker_boost": True}

#: Un id de voz de ElevenLabs: 20 caracteres alfanumericos. Los de Cartesia son
#: UUID (8-4-4-4-12 con guiones), asi que la forma basta para saber de quien es.
_ID_VOZ = re.compile(r"^[A-Za-z0-9]{20}$")

#: La carpeta de secretos, igual que en el motor de Cartesia: se puede mover
#: con ESTUDIO_SECRETOS.
CARPETA_SECRETOS = os.environ.get("ESTUDIO_SECRETOS") or os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    "secretos")
RUTAS_ENV = [os.path.join(CARPETA_SECRETOS, ".env")]
#: El almacen de Configuracion (pasos/claves.py), leido por CONTRATO: una ruta
#: y una forma, nunca importando codigo del Estudio.
RUTA_CLAVES = os.path.join(CARPETA_SECRETOS, "claves.json")


def es_id_de_voz(texto):
    """True si eso tiene forma de id de voz de ElevenLabs."""
    return bool(_ID_VOZ.match(str(texto or "").strip()))


def _del_almacen():
    if not os.path.exists(RUTA_CLAVES):
        return ""
    try:
        with open(RUTA_CLAVES, "r", encoding="utf-8-sig") as fh:
            datos = json.load(fh)
    except (OSError, ValueError):
        return ""
    ficha = datos.get("elevenlabs") if isinstance(datos, dict) else None
    if isinstance(ficha, dict):
        return str(ficha.get("clave") or "").strip()
    return ""


def cargar_api_key():
    """Del entorno, del almacen de Configuracion o del .env, por ese orden.

    Aborta con SystemExit como el motor de Cartesia: quien llama desde un hilo
    lo envuelve con `comun.llamar_motor`.
    """
    clave = os.environ.get("ELEVENLABS_API_KEY")
    if clave:
        return clave.strip()
    clave = _del_almacen()
    if clave:
        return clave
    for ruta in RUTAS_ENV:
        if not os.path.exists(ruta):
            continue
        with open(ruta, "r", encoding="utf-8-sig") as fh:
            for linea in fh:
                encaje = re.match(r"^ELEVENLABS_API_KEY=(.*)$", linea.strip())
                if encaje and encaje.group(1).strip():
                    return encaje.group(1).strip()
    raise SystemExit(
        "No encuentro ELEVENLABS_API_KEY. Ponla en la pantalla de Configuracion "
        f"(se guarda en {RUTA_CLAVES}), o en el entorno.")


def cabeceras(api_key):
    return {"xi-api-key": api_key, "Content-Type": "application/json"}


# ------------------------------------------------------------------- audio

def wav_desde_pcm(pcm: bytes) -> bytes:
    """Cabecera WAV PCM s16le mono a 44,1 kHz sobre PCM crudo."""
    cabecera = b"RIFF" + struct.pack("<I", 36 + len(pcm)) + b"WAVE"
    cabecera += b"fmt " + struct.pack("<IHHIIHH", 16, 1, 1, SR, SR * 2, 2, 16)
    cabecera += b"data" + struct.pack("<I", len(pcm))
    return cabecera + pcm


def remuestrear(pcm, sr_origen=SR_API, sr_destino=SR):
    """PCM s16le mono de una frecuencia a otra, por interpolacion lineal.

    Lineal basta para voz: lo que se pierde por encima de 12 kHz al pedir 24 kHz
    ya no estaba, y esto no tiene que inventarlo, solo cambiar la rejilla.
    """
    if sr_origen == sr_destino or not pcm:
        return pcm
    import numpy as np  # noqa: PLC0415 -- solo hace falta por aqui

    muestras = np.frombuffer(pcm[:len(pcm) & ~1], dtype="<i2").astype(np.float64)
    if muestras.size < 2:
        return pcm
    largo = int(round(muestras.size * sr_destino / sr_origen))
    origen = np.arange(muestras.size, dtype=np.float64) / sr_origen
    destino = np.arange(largo, dtype=np.float64) / sr_destino
    nuevas = np.interp(destino, origen, muestras)
    return np.clip(np.round(nuevas), -32768, 32767).astype("<i2").tobytes()


# --------------------------------------------------------------- marcas

def palabras_de_alineacion(alineacion, desde=0.0):
    """alignment de ElevenLabs (por caracter) -> [{"w","s","e"}] por palabra.

    Una palabra es lo que hay entre dos espacios. Lo de dentro de < > no cuenta
    --es una etiqueta, un <break/>, y no se oye--, y un caracter sin tiempo no
    rompe nada: la palabra se queda con los tiempos de los que si lo tengan.
    """
    alineacion = alineacion or {}
    letras = alineacion.get("characters") or []
    inicios = alineacion.get("character_start_times_seconds") or []
    finales = alineacion.get("character_end_times_seconds") or []
    palabras = []
    actual, t_ini, t_fin = [], None, None
    dentro_etiqueta = False

    def cerrar():
        if actual and t_ini is not None:
            palabras.append({"w": "".join(actual),
                             "s": round(t_ini + desde, 3),
                             "e": round((t_fin if t_fin is not None else t_ini) + desde, 3)})

    for indice, letra in enumerate(letras):
        letra = str(letra)
        if dentro_etiqueta:
            if ">" in letra:
                dentro_etiqueta = False
            continue
        if "<" in letra:
            cerrar()
            actual, t_ini, t_fin = [], None, None
            dentro_etiqueta = ">" not in letra.split("<", 1)[1]
            continue
        if not letra.strip():
            cerrar()
            actual, t_ini, t_fin = [], None, None
            continue
        actual.append(letra)
        ini = inicios[indice] if indice < len(inicios) else None
        fin = finales[indice] if indice < len(finales) else None
        if t_ini is None and ini is not None:
            t_ini = float(ini)
        if fin is not None:
            t_fin = float(fin)
    cerrar()
    return palabras


# ------------------------------------------------------------- llamadas

def velocidad_api(multiplicador):
    """Un multiplicador de velocidad cualquiera -> el rango que acepta la API."""
    if multiplicador is None:
        return None
    return round(max(SPEED_MIN, min(SPEED_MAX, float(multiplicador))), 3)


def cuerpo_peticion(texto, modelo, idioma="", ajustes=None, previos=None,
                    texto_siguiente=""):
    """El JSON de una peticion de sintesis."""
    modelo = modelo if modelo in MODELOS else MODELO_POR_DEFECTO
    cuerpo = {"text": texto, "model_id": modelo,
              "voice_settings": dict(AJUSTES_POR_DEFECTO, **(ajustes or {}))}
    codigo = re.split(r"[-_]", str(idioma or "").strip().lower())[0]
    if codigo and modelo in MODELOS_CON_IDIOMA:
        cuerpo["language_code"] = codigo
    if previos:
        # como mucho tres: es lo que admite la API
        cuerpo["previous_request_ids"] = list(previos)[-3:]
    if texto_siguiente:
        cuerpo["next_text"] = texto_siguiente
    return cuerpo


def _mensaje_de_error(respuesta):
    """El motivo que da la API, legible. ElevenLabs lo mete en detail.message."""
    try:
        detalle = respuesta.json().get("detail")
    except ValueError:
        return respuesta.text[:300]
    if isinstance(detalle, dict):
        estado = detalle.get("status") or ""
        mensaje = detalle.get("message") or json.dumps(detalle)[:300]
        return f"{estado}: {mensaje}" if estado else mensaje
    if isinstance(detalle, list):
        return "; ".join(str(d.get("msg") or d) for d in detalle)[:300]
    return str(detalle or respuesta.text)[:300]


def tts_con_marcas(api_key, voz_id, texto, modelo=MODELO_POR_DEFECTO, idioma="",
                   ajustes=None, previos=None, texto_siguiente="", desde=0.0):
    """Una peticion. -> (pcm a 44,1 kHz, palabras con `desde` sumado, request_id)."""
    url = (f"{API}/v1/text-to-speech/{voz_id}/with-timestamps"
           f"?output_format=pcm_{SR_API}")
    respuesta = requests.post(
        url, headers=cabeceras(api_key),
        json=cuerpo_peticion(texto, modelo, idioma, ajustes, previos,
                             texto_siguiente),
        timeout=(30, 600))
    if respuesta.status_code != 200:
        motivo = _mensaje_de_error(respuesta)
        if respuesta.status_code == 401 and "quota" in motivo.lower():
            raise RuntimeError("ElevenLabs: la cuenta se ha quedado sin "
                               f"caracteres este mes ({motivo})")
        raise RuntimeError(f"ElevenLabs HTTP {respuesta.status_code}: {motivo}")
    datos = respuesta.json()
    crudo = base64.b64decode(datos.get("audio_base64") or "")
    if not crudo:
        raise RuntimeError("ElevenLabs devolvio la toma sin audio")
    palabras = palabras_de_alineacion(datos.get("alignment"), desde)
    return (remuestrear(crudo), palabras,
            respuesta.headers.get("request-id") or "")


def tts_por_trozos(api_key, voz_id, trozos, modelo=MODELO_POR_DEFECTO,
                   idioma="", ajustes=None, progreso=None):
    """Varios trozos encadenados en una sola toma. -> (pcm, palabras).

    Cada trozo lleva los ids de los anteriores (`previous_request_ids`) y el
    texto del siguiente (`next_text`): asi el locutor sabe de donde viene y a
    donde va, y la costura no se oye. Las marcas salen con tiempos ABSOLUTOS,
    igual que las de Cartesia.
    """
    avisa = progreso if callable(progreso) else (lambda *a, **k: None)
    trozos = [t for t in (str(x or "").strip() for x in trozos) if t]
    if not trozos:
        raise ValueError("no hay texto que sintetizar")
    pcm, palabras, previos = [], [], []
    reloj = 0.0
    for indice, texto in enumerate(trozos):
        siguiente = trozos[indice + 1] if indice + 1 < len(trozos) else ""
        avisa(indice / len(trozos), f"trozo {indice + 1} de {len(trozos)}")
        trozo_pcm, trozo_palabras, peticion = tts_con_marcas(
            api_key, voz_id, texto, modelo, idioma, ajustes,
            previos, siguiente, desde=reloj)
        pcm.append(trozo_pcm)
        palabras.extend(trozo_palabras)
        if peticion:
            previos.append(peticion)
        reloj += len(trozo_pcm) / (SR * 2)
    avisa(1.0, f"{len(palabras)} palabras")
    return b"".join(pcm), palabras


def partir(textos, tope):
    """Junta textos consecutivos en trozos que no pasen de `tope` caracteres.

    Nunca parte un texto por dentro: un bloque mas largo que el tope va solo, y
    la API dira si no cabe. Es lo que conserva las fronteras de bloque como
    unicos sitios de costura.
    """
    trozos, actual = [], ""
    for texto in (str(t or "").strip() for t in textos):
        if not texto:
            continue
        if actual and len(actual) + 1 + len(texto) > tope:
            trozos.append(actual)
            actual = texto
        else:
            actual = f"{actual} {texto}" if actual else texto
    if actual:
        trozos.append(actual)
    return trozos


# ---------------------------------------------------------------- voces

def descargar_voces(api_key, paginas=20):
    """Las voces de la CUENTA: premade, las anadidas de la biblioteca y las
    clonadas. -> [ficha cruda]. Pagina de 100 en 100."""
    voces, token = [], None
    for _ in range(paginas):
        url = f"{API}/v2/voices?page_size=100"
        if token:
            url += f"&next_page_token={token}"
        respuesta = requests.get(url, headers=cabeceras(api_key), timeout=60)
        if respuesta.status_code != 200:
            raise RuntimeError(f"ElevenLabs /voices HTTP {respuesta.status_code}: "
                               f"{_mensaje_de_error(respuesta)}")
        datos = respuesta.json()
        voces.extend(datos.get("voices") or [])
        token = datos.get("next_page_token")
        if not datos.get("has_more") or not token:
            break
    return voces


def main():
    parser = argparse.ArgumentParser(description="Prueba del motor de ElevenLabs")
    parser.add_argument("--texto", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--voz", default=VOCES["es"]["id"])
    parser.add_argument("--modelo", default=MODELO_POR_DEFECTO, choices=MODELOS)
    parser.add_argument("--idioma", default="es")
    args = parser.parse_args()
    pcm, palabras = tts_por_trozos(cargar_api_key(), args.voz, [args.texto],
                                   args.modelo, args.idioma)
    with open(args.out, "wb") as fh:
        fh.write(wav_desde_pcm(pcm))
    json.dump(palabras, sys.stdout, ensure_ascii=False, indent=1)
    print(f"\n{len(pcm) / (SR * 2):.2f}s -> {args.out}")


if __name__ == "__main__":
    main()

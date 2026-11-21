"""Voz a texto con Azure AI Speech, REST de audio corto, y conversión de audio. Ver SPEC.md, "Proveedor".

Requisitos de Azure: AZURE_SPEECH_KEY y AZURE_SPEECH_REGION en backend/.env (los carga core.config).
Todo audio se convierte antes a WAV PCM 16 kHz mono (`a_wav_16k_mono`, con el ffmpeg de imageio-ffmpeg): es lo que
reciben Azure y el modelo propio (proveedores.py).
"""
import io
import os
import subprocess
import wave

import httpx
import imageio_ffmpeg

import core.config  # noqa: F401  (carga backend/.env)
from core.errores import ApiError

URL = "https://{region}.stt.speech.microsoft.com/speech/recognition/conversation/cognitiveservices/v1"
LIMITE_SEGUNDOS = 15
TIPO_WAV = "audio/wav; codecs=audio/pcm; samplerate=16000"
SIN_RESULTADO = ("NoMatch", "InitialSilenceTimeout", "BabbleTimeout")


def _credenciales() -> tuple[str, str]:
    clave, region = os.getenv("AZURE_SPEECH_KEY", ""), os.getenv("AZURE_SPEECH_REGION", "")
    if not clave or not region:
        raise ApiError(501, "NO_IMPLEMENTADO", "La transcripción de voz no está configurada (faltan AZURE_SPEECH_KEY o AZURE_SPEECH_REGION).")
    return clave, region


def es_wav_16k_mono(contenido: bytes) -> bool:
    """True si es un WAV PCM de 16 bits, 16 kHz y un canal (lo que Azure acepta sin convertir)."""
    try:
        with wave.open(io.BytesIO(contenido)) as archivo_wav:
            return (archivo_wav.getframerate() == 16000 and archivo_wav.getnchannels() == 1
                    and archivo_wav.getsampwidth() == 2)
    except (wave.Error, EOFError):
        return False


def a_wav_16k(contenido: bytes) -> bytes:
    """Convierte cualquier audio que ffmpeg entienda (webm/Opus, WAV a otra frecuencia…) a WAV PCM 16 kHz mono."""
    # PCM crudo y cabecera escrita aquí: el WAV que ffmpeg escribe a un pipe declara un tamaño ficticio (0xFFFFFFFF)
    # y su duración no se puede leer.
    orden = [imageio_ffmpeg.get_ffmpeg_exe(), "-hide_banner", "-loglevel", "error", "-i", "pipe:0",
             "-ac", "1", "-ar", "16000", "-f", "s16le", "pipe:1"]
    try:
        salida = subprocess.run(orden, input=contenido, capture_output=True, timeout=LIMITE_SEGUNDOS, check=True)
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as error:
        raise ApiError(400, "SOLICITUD_INVALIDA", "No se pudo leer el audio recibido.") from error
    wav = io.BytesIO()
    with wave.open(wav, "wb") as archivo_wav:
        archivo_wav.setnchannels(1)
        archivo_wav.setsampwidth(2)
        archivo_wav.setframerate(16000)
        archivo_wav.writeframes(salida.stdout)
    return wav.getvalue()


def a_wav_16k_mono(contenido: bytes, tipo: str) -> bytes:
    """Audio recibido → WAV PCM 16 kHz mono (lo que reciben todos los proveedores, §4). Un WAV que ya lo es pasa tal cual."""
    if tipo not in ("audio/webm", "audio/ogg") and es_wav_16k_mono(contenido):
        return contenido
    return a_wav_16k(contenido)


def duracion_wav(wav: bytes) -> float:
    """Duración en segundos de un WAV PCM."""
    with wave.open(io.BytesIO(wav)) as archivo_wav:
        return archivo_wav.getnframes() / archivo_wav.getframerate()


def cliente_http() -> httpx.Client:
    """Punto único de creación del cliente HTTP (las pruebas lo sustituyen por uno con transporte simulado)."""
    return httpx.Client(timeout=LIMITE_SEGUNDOS)


def transcribir_wav(wav: bytes, idioma: str) -> tuple[str, float]:
    """Transcribe un WAV PCM 16 kHz mono con Azure Speech. Devuelve `(texto, confianza)`; `("", 0.0)` si no entendió."""
    clave, region = _credenciales()
    try:
        with cliente_http() as http:
            respuesta = http.post(
                URL.format(region=region),
                params={"language": idioma, "format": "detailed"},
                headers={"Ocp-Apim-Subscription-Key": clave, "Content-Type": TIPO_WAV, "Accept": "application/json"},
                content=wav,
            )
    except httpx.TimeoutException as error:
        raise ApiError(502, "SERVICIO_EXTERNO", "Azure Speech no respondió a tiempo.") from error
    except httpx.HTTPError as error:
        raise ApiError(502, "SERVICIO_EXTERNO", "No se pudo conectar con Azure Speech.") from error

    if respuesta.status_code != 200:
        raise ApiError(502, "SERVICIO_EXTERNO", f"Azure Speech respondió {respuesta.status_code}.",
                       {"proveedor": "azure_speech", "status": respuesta.status_code})
    cuerpo = respuesta.json()
    estado = cuerpo.get("RecognitionStatus")
    if estado in SIN_RESULTADO:
        return "", 0.0
    if estado != "Success" or not cuerpo.get("NBest"):
        raise ApiError(502, "SERVICIO_EXTERNO", f"Azure Speech no pudo transcribir el audio ({estado}).",
                       {"proveedor": "azure_speech", "estado": estado})
    mejor = cuerpo["NBest"][0]
    return mejor.get("Display", "").strip(), round(float(mejor.get("Confidence", 0.0)), 4)

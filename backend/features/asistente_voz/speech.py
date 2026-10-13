"""Voz a texto con Azure AI Speech, REST de audio corto (Dev B). Ver SPEC.md, "Proveedor".

Requisitos: AZURE_SPEECH_KEY y AZURE_SPEECH_REGION en backend/.env (los carga core.config).
Azure recibe WAV PCM 16 kHz mono u OGG/Opus; el webm de MediaRecorder (y cualquier otro WAV) se convierte
antes con el ffmpeg que trae imageio-ffmpeg.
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
TIPO_OGG = "audio/ogg; codecs=opus"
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
    orden = [imageio_ffmpeg.get_ffmpeg_exe(), "-hide_banner", "-loglevel", "error", "-i", "pipe:0",
             "-ac", "1", "-ar", "16000", "-sample_fmt", "s16", "-f", "wav", "pipe:1"]
    try:
        salida = subprocess.run(orden, input=contenido, capture_output=True, timeout=LIMITE_SEGUNDOS, check=True)
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as error:
        raise ApiError(400, "SOLICITUD_INVALIDA", "No se pudo leer el audio recibido.") from error
    return salida.stdout


def preparar(contenido: bytes, tipo: str) -> tuple[bytes, str]:
    """Audio y Content-Type que se envían a Azure según el tipo recibido."""
    if tipo == "audio/ogg":
        return contenido, TIPO_OGG
    if tipo != "audio/webm" and es_wav_16k_mono(contenido):
        return contenido, TIPO_WAV
    return a_wav_16k(contenido), TIPO_WAV


def cliente_http() -> httpx.Client:
    """Punto único de creación del cliente HTTP (las pruebas lo sustituyen por uno con transporte simulado)."""
    return httpx.Client(timeout=LIMITE_SEGUNDOS)


def transcribir_audio(contenido: bytes, tipo: str, idioma: str) -> dict:
    """Devuelve {"texto", "confianza", "idioma"} según specs/api_rest_spec.md §4."""
    clave, region = _credenciales()
    audio, tipo_azure = preparar(contenido, tipo)
    try:
        with cliente_http() as http:
            respuesta = http.post(
                URL.format(region=region),
                params={"language": idioma, "format": "detailed"},
                headers={"Ocp-Apim-Subscription-Key": clave, "Content-Type": tipo_azure, "Accept": "application/json"},
                content=audio,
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
        return {"texto": "", "confianza": 0.0, "idioma": idioma}
    if estado != "Success" or not cuerpo.get("NBest"):
        raise ApiError(502, "SERVICIO_EXTERNO", f"Azure Speech no pudo transcribir el audio ({estado}).",
                       {"proveedor": "azure_speech", "estado": estado})
    mejor = cuerpo["NBest"][0]
    return {"texto": mejor.get("Display", "").strip(), "confianza": round(float(mejor.get("Confidence", 0.0)), 4), "idioma": idioma}

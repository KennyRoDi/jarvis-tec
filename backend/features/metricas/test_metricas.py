"""GET /api/metricas/latencia (spec §2): resumen de las inferencias medidas por los endpoints de voz y visión."""
import io
import wave

from PIL import Image

from core import latencia


def jpeg() -> bytes:
    salida = io.BytesIO()
    Image.new("RGB", (32, 32)).save(salida, format="JPEG")
    return salida.getvalue()


def wav() -> bytes:
    salida = io.BytesIO()
    with wave.open(salida, "wb") as archivo_wav:
        archivo_wav.setnchannels(1)
        archivo_wav.setsampwidth(2)
        archivo_wav.setframerate(16000)
        archivo_wav.writeframes(b"\x00\x00" * 8000)
    return salida.getvalue()


def test_sin_mediciones(cliente):
    latencia.reiniciar()
    assert cliente.get("/api/metricas/latencia").json() == {"operaciones": []}


def test_registra_las_cuatro_operaciones(cliente, monkeypatch):
    monkeypatch.setenv("PROVEEDOR_VISION", "mock")
    monkeypatch.setenv("PROVEEDOR_VOZ", "mock")
    latencia.reiniciar()
    imagen = {"imagen": ("a.jpg", jpeg(), "image/jpeg")}
    cliente.post("/api/vision/emocion", files=imagen)
    cliente.post("/api/vision/clasificar", files={"imagen": ("a.jpg", jpeg(), "image/jpeg")})
    cliente.post("/api/vision/clasificar", files={"imagen": ("a.jpg", jpeg(), "image/jpeg")})
    cliente.post("/api/vision/video", files={"video": ("v.webm", b"\x1a\x45\xdf\xa3" + b"\x00" * 32, "video/webm")})
    cliente.post("/api/voz/transcribir", files={"audio": ("a.wav", wav(), "audio/wav")})
    cliente.post("/api/vision/clasificar", files={"imagen": ("a.jpg", b"", "image/jpeg")})  # 400: no se registra

    operaciones = cliente.get("/api/metricas/latencia").json()["operaciones"]
    assert {(fila["operacion"], fila["proveedor"]): fila["n"] for fila in operaciones} == {
        ("vision.clasificar", "mock"): 2, ("vision.emocion", "mock"): 1,
        ("vision.video", "mock"): 1, ("voz.transcribir", "mock"): 1,
    }
    assert all(set(fila) == {"operacion", "proveedor", "n", "media_ms", "mediana_ms", "p95_ms", "ultima_ms"} for fila in operaciones)

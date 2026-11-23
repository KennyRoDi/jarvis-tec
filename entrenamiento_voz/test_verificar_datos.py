"""Pruebas de verificar_datos.py: un conjunto pequeño y válido, y una variante rota por cada regla que protege."""
import csv
import sys
import wave
from pathlib import Path

import numpy
import pytest

import verificar_datos

FRASES = """# comentario
entrenamiento | Jarvis, precio del bitcoin
entrenamiento | cuánto cuesta el aguacate
validacion | precio de la acción de apple
"""


def escribir_wav(ruta: Path, segundos: float = 2.0, frecuencia: int = 16_000, canales: int = 1, semilla: int = 0) -> None:
    ruta.parent.mkdir(parents=True, exist_ok=True)
    ruido = numpy.random.default_rng(semilla).normal(0, 3_000, int(segundos * frecuencia) * canales).astype(numpy.int16)
    with wave.open(str(ruta), "wb") as audio:
        audio.setnchannels(canales)
        audio.setsampwidth(2)
        audio.setframerate(frecuencia)
        audio.writeframes(ruido.tobytes())


def fila(frase_id: int, texto: str, particion: str, hablante: str = "h01", duracion: str = "2.00") -> dict:
    return {"archivo": f"{frase_id:03d}_{hablante}.wav", "hablante": hablante, "frase_id": str(frase_id), "texto": texto,
            "texto_normalizado": verificar_datos.normalizar(texto), "particion": particion, "duracion_s": duracion}


def escribir_csv(ruta: Path, filas: list[dict]) -> None:
    with ruta.open("w", encoding="utf-8", newline="") as archivo:
        escritor = csv.DictWriter(archivo, fieldnames=verificar_datos.COLUMNAS)
        escritor.writeheader()
        escritor.writerows(filas)


@pytest.fixture
def conjunto(tmp_path, monkeypatch):
    """Tres audios válidos (2 de entrenamiento y 1 de validación); el mínimo se baja a 3 para la prueba."""
    monkeypatch.setattr(verificar_datos, "MINIMO_AUDIOS", 3)
    (tmp_path / "frases.txt").write_text(FRASES, encoding="utf-8")
    filas = [fila(1, "Jarvis, precio del bitcoin", "entrenamiento"), fila(2, "cuánto cuesta el aguacate", "entrenamiento"),
             fila(3, "precio de la acción de apple", "validacion")]
    escribir_csv(tmp_path / "transcripciones.csv", filas)
    for semilla, datos in enumerate(filas):
        escribir_wav(tmp_path / "crudos" / datos["archivo"], semilla=semilla)
    return tmp_path, filas


def verificar(carpeta: Path, con_audios: bool = True) -> verificar_datos.Informe:
    return verificar_datos.verificar(carpeta / "frases.txt", carpeta / "transcripciones.csv",
                                     carpeta / "crudos" if con_audios else None)


def un_problema_con(informe: verificar_datos.Informe, texto: str) -> bool:
    return any(texto in problema for problema in informe.problemas)


def test_conjunto_valido_no_tiene_problemas(conjunto):
    carpeta, _ = conjunto
    informe = verificar(carpeta)
    assert informe.problemas == []
    assert informe.audios_por_particion == {"entrenamiento": 2, "validacion": 1}
    assert informe.frases_por_particion == {"entrenamiento": 2, "validacion": 1}
    assert informe.segundos_por_particion == pytest.approx({"entrenamiento": 4.0, "validacion": 2.0})
    assert informe.hablantes == {"h01"}


def test_frase_en_las_dos_particiones_es_fuga(conjunto):
    carpeta, _ = conjunto
    (carpeta / "frases.txt").write_text(FRASES + "validacion | ¿Cuánto cuesta el AGUACATE?\n", encoding="utf-8")
    assert un_problema_con(verificar(carpeta), "fuga: la frase «cuanto cuesta el aguacate»")


def test_frase_repetida_en_la_misma_particion(conjunto):
    carpeta, _ = conjunto
    (carpeta / "frases.txt").write_text(FRASES + "entrenamiento | cuanto cuesta el aguacate\n", encoding="utf-8")
    assert un_problema_con(verificar(carpeta), "frase repetida en entrenamiento")


def test_linea_mal_escrita_en_frases(conjunto):
    carpeta, _ = conjunto
    (carpeta / "frases.txt").write_text(FRASES + "prueba | hola jarvis\n", encoding="utf-8")
    assert un_problema_con(verificar(carpeta), "línea 5")


def test_menos_audios_que_el_minimo(conjunto, monkeypatch):
    carpeta, _ = conjunto
    monkeypatch.setattr(verificar_datos, "MINIMO_AUDIOS", 4)
    assert un_problema_con(verificar(carpeta), "hay 3 audios; el enunciado pide al menos 4")


def test_sin_audios_de_validacion(conjunto):
    carpeta, filas = conjunto
    escribir_csv(carpeta / "transcripciones.csv", filas[:2])
    assert un_problema_con(verificar(carpeta), "no hay audios de validacion")


@pytest.mark.parametrize(("cambio", "problema"), [
    ({"texto": "precio del bitcoin"}, "el texto no coincide"),
    ({"particion": "validacion"}, "partición «validacion», en frases.txt es «entrenamiento»"),
    ({"texto_normalizado": "Jarvis, precio del bitcoin"}, "texto_normalizado no está normalizado"),
    ({"texto_normalizado": "JARVIS PRECIO DEL BITCOIN"}, "texto_normalizado no está normalizado"),
    ({"hablante": "jose"}, "no es un identificador anónimo"),
    ({"frase_id": "9"}, "frase_id «9» no existe"),
    ({"archivo": "002_h01.wav"}, "el nombre no coincide"),
    ({"archivo": "uno.wav"}, "el nombre debe ser NNN_hXX.wav"),
    ({"duracion_s": "3.00"}, "duracion_s dice 3.00"),
])
def test_fila_inconsistente(conjunto, cambio, problema):
    carpeta, filas = conjunto
    filas[0] |= cambio
    escribir_csv(carpeta / "transcripciones.csv", filas)
    assert un_problema_con(verificar(carpeta), problema)


def test_columnas_distintas(conjunto):
    carpeta, _ = conjunto
    (carpeta / "transcripciones.csv").write_text("archivo,texto\n001_h01.wav,hola\n", encoding="utf-8")
    assert un_problema_con(verificar(carpeta), "columnas")


def test_archivo_repetido_en_el_csv(conjunto):
    carpeta, filas = conjunto
    escribir_csv(carpeta / "transcripciones.csv", [*filas, filas[0]])
    assert un_problema_con(verificar(carpeta), "aparece más de una vez")


@pytest.mark.parametrize(("parametros", "problema"), [
    ({"canales": 2}, "2 canal(es)"),
    ({"frecuencia": 44_100}, "44100 Hz"),
    ({"segundos": 15.01}, "001_h01.wav: dura 15.01 s (permitido"),  # justo encima del límite de 15 s
    ({"segundos": 0.49}, "001_h01.wav: dura 0.49 s (permitido"),  # justo debajo del mínimo de 0.5 s
])
def test_audio_con_formato_o_duracion_invalidos(conjunto, parametros, problema):
    carpeta, filas = conjunto
    filas[0]["duracion_s"] = f"{parametros.get('segundos', 2.0):.2f}"  # que solo falle la regla que se prueba
    escribir_csv(carpeta / "transcripciones.csv", filas)
    escribir_wav(carpeta / "crudos" / "001_h01.wav", **parametros)
    assert un_problema_con(verificar(carpeta), problema)


@pytest.mark.parametrize(("segundos", "duracion"), [(15.0, "15.00"), (0.5, "0.50")])
def test_duraciones_en_el_borde_se_aceptan(conjunto, segundos, duracion):
    carpeta, filas = conjunto
    filas[0]["duracion_s"] = duracion
    escribir_csv(carpeta / "transcripciones.csv", filas)
    escribir_wav(carpeta / "crudos" / "001_h01.wav", segundos=segundos)
    assert verificar(carpeta).problemas == []


def test_audio_que_no_es_wav(conjunto):
    carpeta, _ = conjunto
    (carpeta / "crudos" / "001_h01.wav").write_bytes(b"esto no es un wav")
    assert un_problema_con(verificar(carpeta), "no es un WAV PCM válido")


def test_audio_faltante_sobrante_o_duplicado(conjunto):
    carpeta, _ = conjunto
    (carpeta / "crudos" / "001_h01.wav").unlink()
    escribir_wav(carpeta / "crudos" / "004_h01.wav")
    escribir_wav(carpeta / "crudos" / "003_h01.wav", semilla=1)  # mismas muestras que 002_h01.wav
    informe = verificar(carpeta)
    assert un_problema_con(informe, "001_h01.wav: falta el archivo de audio")
    assert un_problema_con(informe, "004_h01.wav: está en crudos/ pero no en transcripciones.csv")
    assert un_problema_con(informe, "003_h01.wav: es el mismo audio que 002_h01.wav")


def test_sin_audios_no_abre_los_wav(conjunto):
    carpeta, _ = conjunto
    escribir_wav(carpeta / "crudos" / "001_h01.wav", canales=2)
    assert verificar(carpeta, con_audios=False).problemas == []


def test_conjunto_del_repositorio_cumple_sin_audios():
    """Lo versionado (frases.txt y transcripciones.csv) es coherente y suma al menos 100 audios."""
    informe = verificar_datos.verificar(carpeta_audios=None)
    assert informe.problemas == []
    assert sum(informe.audios_por_particion.values()) >= 100


def test_normalizar_es_la_misma_regla_que_la_app():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))
    from features.asistente_voz.comandos import normalizar as normalizar_de_la_app

    for frase in verificar_datos.leer_frases(verificar_datos.ARCHIVO_FRASES, verificar_datos.Informe()).values():
        assert verificar_datos.normalizar(frase.texto) == normalizar_de_la_app(frase.texto)
    for texto in ("¿Cuánto  VALE?", "mañana, ñandú", "Precio: 15 $ (hoy)"):
        assert verificar_datos.normalizar(texto) == normalizar_de_la_app(texto)

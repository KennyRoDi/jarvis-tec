"""herramientas/descargar_modelos.py (A-08): descarga con huella, archivos al día, fallos sin dejar basura y manifiesto."""
import hashlib
import importlib.util
import json
from contextlib import contextmanager
from pathlib import Path

import pytest

RUTA = Path(__file__).resolve().parents[2] / "herramientas" / "descargar_modelos.py"
_spec = importlib.util.spec_from_file_location("descargar_modelos", RUTA)
descargar_modelos = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(descargar_modelos)

CONTENIDO = b"onnx falso " * 1000


def entrada(ruta: str, contenido: bytes = CONTENIDO) -> dict:
    return {"ruta": ruta, "nombre_release": ruta.replace("/", "--"), "bytes": len(contenido),
            "sha256": hashlib.sha256(contenido).hexdigest()}


class ClienteFalso:
    """Imita `httpx.Client.stream`: sirve `contenidos[url]` en bloques y anota las URL pedidas."""

    def __init__(self, contenidos: dict[str, bytes], recursos: list[dict] | None = None):
        self.contenidos, self.recursos, self.pedidas, self.cabeceras = contenidos, recursos, [], []

    def get(self, url, headers):
        self.pedidas.append(url)
        self.cabeceras.append(headers)
        recursos = self.recursos

        class Respuesta:
            def raise_for_status(self):
                pass

            def json(self):
                return {"assets": recursos}

        return Respuesta()

    @contextmanager
    def stream(self, metodo, url, follow_redirects, headers):
        assert (metodo, follow_redirects) == ("GET", True)
        self.pedidas.append(url)
        self.cabeceras.append(headers)
        contenido = self.contenidos[url]

        class Respuesta:
            def raise_for_status(self):
                pass

            def iter_bytes(self, tamano):
                return (contenido[inicio:inicio + 1000] for inicio in range(0, len(contenido), 1000))

        yield Respuesta()


def manifiesto(*archivos) -> dict:
    return {"repositorio": "dueno/repo", "etiqueta": "v1", "archivos": list(archivos)}


URL_VOZ = "https://github.com/dueno/repo/releases/download/v1/asistente_voz--modelos--ctc--modelo.onnx"


def test_el_manifiesto_versionado_tiene_el_modelo_de_voz():
    datos = descargar_modelos.leer_manifiesto()
    rutas = {archivo["ruta"] for archivo in datos["archivos"]}
    assert {f"asistente_voz/modelos/ctc/{nombre}" for nombre in
            ("modelo.onnx", "vocabulario.json", "featurizador.json", "metricas.json")} <= rutas
    assert all(len(archivo["sha256"]) == 64 and archivo["bytes"] > 0 for archivo in datos["archivos"])
    assert len({archivo["nombre_release"] for archivo in datos["archivos"]}) == len(datos["archivos"])


def test_descarga_comprueba_y_luego_salta_lo_que_esta_al_dia(tmp_path):
    datos = manifiesto(entrada("asistente_voz/modelos/ctc/modelo.onnx"))
    cliente = ClienteFalso({URL_VOZ: CONTENIDO})
    assert descargar_modelos.sincronizar(datos, None, cliente, tmp_path) == {"al_dia": 0, "descargados": 1, "fallidos": 0}
    assert (tmp_path / "asistente_voz/modelos/ctc/modelo.onnx").read_bytes() == CONTENIDO
    assert descargar_modelos.sincronizar(datos, None, cliente, tmp_path) == {"al_dia": 1, "descargados": 0, "fallidos": 0}
    assert cliente.pedidas == [URL_VOZ]


@pytest.mark.parametrize("servido", [CONTENIDO[:-1], CONTENIDO[:-1] + b"X"], ids=["incompleto", "alterado"])
def test_un_archivo_que_no_coincide_falla_sin_dejar_nada(tmp_path, servido):
    datos = manifiesto(entrada("asistente_voz/modelos/ctc/modelo.onnx"))
    cuenta = descargar_modelos.sincronizar(datos, None, ClienteFalso({URL_VOZ: servido}), tmp_path)
    assert cuenta == {"al_dia": 0, "descargados": 0, "fallidos": 1}
    assert list((tmp_path / "asistente_voz/modelos/ctc").iterdir()) == []


def test_un_archivo_local_alterado_se_vuelve_a_descargar(tmp_path):
    datos = manifiesto(entrada("asistente_voz/modelos/ctc/modelo.onnx"))
    destino = tmp_path / "asistente_voz/modelos/ctc/modelo.onnx"
    destino.parent.mkdir(parents=True)
    destino.write_bytes(CONTENIDO[:-1] + b"X")  # mismo tamaño, otra huella
    assert descargar_modelos.sincronizar(datos, None, ClienteFalso({URL_VOZ: CONTENIDO}), tmp_path)["descargados"] == 1
    assert destino.read_bytes() == CONTENIDO


def test_solo_una_feature(tmp_path):
    datos = manifiesto(entrada("asistente_voz/modelos/ctc/modelo.onnx"), entrada("vision_facial/modelos/a/modelo.onnx"))
    cliente = ClienteFalso({URL_VOZ: CONTENIDO})
    assert descargar_modelos.sincronizar(datos, "asistente_voz", cliente, tmp_path)["descargados"] == 1
    assert not (tmp_path / "vision_facial").exists()
    assert descargar_modelos.sincronizar(datos, "asistente", cliente, tmp_path) == {"al_dia": 0, "descargados": 0, "fallidos": 0}


def test_generar_reemplaza_solo_la_carpeta_pedida(tmp_path):
    carpeta = tmp_path / "asistente_voz" / "modelos" / "ctc"
    carpeta.mkdir(parents=True)
    (carpeta / "modelo.onnx").write_bytes(CONTENIDO)
    (carpeta / "vocabulario.json").write_text(json.dumps(["_", " "]))
    (carpeta / "modelo.onnx.parcial").write_bytes(b"a medias")
    vision = entrada("vision_facial/modelos/a/modelo.onnx")
    datos = manifiesto(vision, entrada("asistente_voz/modelos/ctc/viejo.onnx"))
    descargar_modelos.generar(datos, "asistente_voz/modelos/ctc", tmp_path)
    assert [archivo["ruta"] for archivo in datos["archivos"]] == [
        "asistente_voz/modelos/ctc/modelo.onnx", "asistente_voz/modelos/ctc/vocabulario.json", vision["ruta"]]
    assert datos["archivos"][0] == entrada("asistente_voz/modelos/ctc/modelo.onnx")


def test_preparar_publicacion_usa_los_nombres_del_release(tmp_path):
    carpeta = tmp_path / "asistente_voz" / "modelos" / "ctc"
    carpeta.mkdir(parents=True)
    (carpeta / "modelo.onnx").write_bytes(CONTENIDO)
    salida = descargar_modelos.preparar_publicacion([carpeta / "modelo.onnx"], tmp_path)
    assert [ruta.name for ruta in salida.iterdir()] == ["asistente_voz--modelos--ctc--modelo.onnx"]
    assert (salida / "asistente_voz--modelos--ctc--modelo.onnx").read_bytes() == CONTENIDO


def test_con_token_usa_la_api_del_release_privado(tmp_path):
    datos = manifiesto(entrada("asistente_voz/modelos/ctc/modelo.onnx"))
    api = "https://api.github.com/repos/dueno/repo/releases/assets/7"
    cliente = ClienteFalso({api: CONTENIDO}, recursos=[{"name": "asistente_voz--modelos--ctc--modelo.onnx", "url": api}])
    urls, cabeceras = descargar_modelos.urls_privadas(datos, cliente, "secreto")
    assert cliente.pedidas == ["https://api.github.com/repos/dueno/repo/releases/tags/v1"]
    assert cabeceras == {"Authorization": "Bearer secreto", "Accept": "application/octet-stream"}
    cuenta = descargar_modelos.sincronizar(datos, None, cliente, tmp_path, urls=urls, cabeceras=cabeceras)
    assert cuenta["descargados"] == 1
    assert cliente.pedidas[-1] == api and cliente.cabeceras[-1] == cabeceras


def test_un_recurso_que_falta_en_el_release_es_un_fallo(tmp_path):
    datos = manifiesto(entrada("asistente_voz/modelos/ctc/modelo.onnx"))
    cuenta = descargar_modelos.sincronizar(datos, None, ClienteFalso({}), tmp_path, urls={}, cabeceras={})
    assert cuenta == {"al_dia": 0, "descargados": 0, "fallidos": 1}


@pytest.mark.parametrize("variable", ["GITHUB_TOKEN", "GH_TOKEN"])
def test_el_token_sale_del_entorno_antes_que_de_gh(monkeypatch, variable):
    monkeypatch.delenv("GITHUB_TOKEN", raising=False)
    monkeypatch.delenv("GH_TOKEN", raising=False)
    monkeypatch.setenv(variable, "del-entorno")
    assert descargar_modelos.token_github() == "del-entorno"

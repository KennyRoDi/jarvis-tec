"""Descarga los modelos propios (Etapa 2) desde el Release de GitHub y comprueba su SHA-256 (A-08).

    python herramientas/descargar_modelos.py                 # todos los del manifiesto
    python herramientas/descargar_modelos.py --solo asistente_voz
    python herramientas/descargar_modelos.py --generar asistente_voz/modelos/ctc   # (quien publica) actualiza el manifiesto

Los modelos pesan demasiado para git (el de voz, 1.2 GB), así que viven como archivos de un Release. El manifiesto
`herramientas/modelos.json` (versionado) dice, para cada archivo, dónde va dentro de `backend/features/`, su nombre en el
Release, su tamaño y su SHA-256. Este script:
- salta un archivo si ya está y su huella coincide (se puede volver a correr sin bajar todo de nuevo);
- descarga a un `.parcial`, comprueba tamaño y huella y solo entonces lo renombra: un corte de red o un archivo alterado
  nunca deja un modelo a medias donde la app lo cargaría.

Mientras el repositorio sea privado, los recursos del Release solo se pueden bajar con un token: el script usa
`GITHUB_TOKEN` / `GH_TOKEN` o, si no están, la sesión de `gh` (`gh auth login` una vez). Sin token prueba las URL públicas.

`--generar` lo usa quien publica: calcula tamaño y huella de los archivos locales de esa carpeta, los escribe en el
manifiesto, deja enlaces con el nombre del Release en una carpeta temporal e imprime el comando `gh release upload`.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
FEATURES = RAIZ / "backend" / "features"
MANIFIESTO = Path(__file__).parent / "modelos.json"
BLOQUE = 2**20


def huella(ruta: Path) -> str:
    sha = hashlib.sha256()
    with ruta.open("rb") as archivo:
        for bloque in iter(lambda: archivo.read(BLOQUE), b""):
            sha.update(bloque)
    return sha.hexdigest()


def leer_manifiesto(ruta: Path = MANIFIESTO) -> dict:
    return json.loads(ruta.read_text(encoding="utf-8"))


def url_de(manifiesto: dict, archivo: dict) -> str:
    return f"https://github.com/{manifiesto['repositorio']}/releases/download/{manifiesto['etiqueta']}/{archivo['nombre_release']}"


def token_github() -> str | None:
    """El token de GitHub de quien corre el script: `GITHUB_TOKEN` / `GH_TOKEN` o la sesión de `gh` (`gh auth token`).
    Hace falta mientras el repositorio sea privado: sin él, los recursos del Release responden 404."""
    import os
    import subprocess

    for variable in ("GITHUB_TOKEN", "GH_TOKEN"):
        if os.environ.get(variable):
            return os.environ[variable]
    try:
        salida = subprocess.run(["gh", "auth", "token"], capture_output=True, text=True, timeout=15)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return salida.stdout.strip() or None if salida.returncode == 0 else None


def urls_privadas(manifiesto: dict, cliente, token: str) -> tuple[dict[str, str], dict]:
    """URL de la API de cada recurso del Release (la única que acepta un token) y las cabeceras para descargarlo.
    GitHub redirige al almacenamiento; httpx quita el token al cambiar de dominio."""
    respuesta = cliente.get(f"https://api.github.com/repos/{manifiesto['repositorio']}/releases/tags/{manifiesto['etiqueta']}",
                            headers={"Authorization": f"Bearer {token}", "Accept": "application/vnd.github+json"})
    respuesta.raise_for_status()
    urls = {recurso["name"]: recurso["url"] for recurso in respuesta.json()["assets"]}
    return urls, {"Authorization": f"Bearer {token}", "Accept": "application/octet-stream"}


def esta_al_dia(destino: Path, archivo: dict) -> bool:
    return destino.is_file() and destino.stat().st_size == archivo["bytes"] and huella(destino) == archivo["sha256"]


def descargar(url: str, destino: Path, archivo: dict, cliente, cabeceras: dict | None = None) -> None:
    """Descarga `url` a `destino` pasando por `.parcial`; lanza ValueError si el tamaño o la huella no coinciden."""
    destino.parent.mkdir(parents=True, exist_ok=True)
    parcial = destino.with_name(destino.name + ".parcial")
    sha, recibidos = hashlib.sha256(), 0
    try:
        with cliente.stream("GET", url, follow_redirects=True, headers=cabeceras or {}) as respuesta:
            respuesta.raise_for_status()
            with parcial.open("wb") as salida:
                for bloque in respuesta.iter_bytes(BLOQUE):
                    salida.write(bloque)
                    sha.update(bloque)
                    recibidos += len(bloque)
                    print(f"\r  {destino.name}: {recibidos / 2**20:,.0f} / {archivo['bytes'] / 2**20:,.0f} MB", end="", flush=True)
        print()
        if recibidos != archivo["bytes"] or sha.hexdigest() != archivo["sha256"]:
            raise ValueError(f"{destino.name}: llegaron {recibidos} bytes con huella {sha.hexdigest()[:12]}…; se esperaban "
                             f"{archivo['bytes']} con {archivo['sha256'][:12]}…")
        parcial.replace(destino)
    finally:
        parcial.unlink(missing_ok=True)


def sincronizar(manifiesto: dict, solo: str | None, cliente, features: Path = FEATURES,
                urls: dict[str, str] | None = None, cabeceras: dict | None = None) -> dict:
    """Descarga lo que falte o no coincida. Devuelve cuántos archivos se saltaron, bajaron o fallaron. Con `urls`
    (de `urls_privadas`) usa esas direcciones y `cabeceras`; si no, las públicas del Release."""
    cuenta = {"al_dia": 0, "descargados": 0, "fallidos": 0}
    for archivo in manifiesto["archivos"]:
        if solo and not archivo["ruta"].startswith(solo.rstrip("/") + "/"):
            continue
        destino = features / archivo["ruta"]
        if esta_al_dia(destino, archivo):
            print(f"  {archivo['ruta']}: al día")
            cuenta["al_dia"] += 1
            continue
        try:
            if urls is not None and archivo["nombre_release"] not in urls:
                raise FileNotFoundError(f"el Release no tiene el recurso {archivo['nombre_release']}")
            url = urls[archivo["nombre_release"]] if urls is not None else url_de(manifiesto, archivo)
            descargar(url, destino, archivo, cliente, cabeceras)
            cuenta["descargados"] += 1
        except Exception as error:  # se informa y se sigue con los demás
            print(f"\n  {archivo['ruta']}: FALLÓ ({type(error).__name__}: {error})")
            cuenta["fallidos"] += 1
    return cuenta


def generar(manifiesto: dict, carpeta: str, features: Path = FEATURES) -> list[Path]:
    """Reemplaza en el manifiesto las entradas de `carpeta` (relativa a backend/features) por sus archivos locales."""
    base = features / carpeta
    if not base.is_dir():
        raise SystemExit(f"No existe {base}")
    prefijo = carpeta.rstrip("/") + "/"
    archivos = sorted(ruta for ruta in base.rglob("*") if ruta.is_file() and not ruta.name.endswith(".parcial"))
    nuevos = [{"ruta": ruta.relative_to(features).as_posix(), "nombre_release": nombre_release(ruta, features),
               "bytes": ruta.stat().st_size, "sha256": huella(ruta)} for ruta in archivos]
    manifiesto["archivos"] = [archivo for archivo in manifiesto["archivos"] if not archivo["ruta"].startswith(prefijo)] + nuevos
    manifiesto["archivos"].sort(key=lambda archivo: archivo["ruta"])
    return archivos


def nombre_release(ruta: Path, features: Path = FEATURES) -> str:
    """`asistente_voz/modelos/ctc/modelo.onnx` → `asistente_voz--modelos--ctc--modelo.onnx` (un Release no tiene carpetas
    y varias features tienen un `modelo.onnx`)."""
    return ruta.relative_to(features).as_posix().replace("/", "--")


def preparar_publicacion(archivos: list[Path], features: Path = FEATURES) -> Path:
    """Enlaces (o copias) con el nombre que tendrán en el Release, en una carpeta temporal fuera del repositorio."""
    import os
    import shutil
    import tempfile

    carpeta = Path(tempfile.mkdtemp(prefix="jarvis_release_"))
    for ruta in archivos:
        destino = carpeta / nombre_release(ruta, features)
        try:
            os.link(ruta, destino)
        except OSError:
            shutil.copy2(ruta, destino)
    return carpeta


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    argumentos = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    argumentos.add_argument("--solo", help="solo una feature, p. ej. asistente_voz o vision_facial")
    argumentos.add_argument("--generar", metavar="CARPETA", help="(quien publica) p. ej. asistente_voz/modelos/ctc")
    opciones = argumentos.parse_args()
    manifiesto = leer_manifiesto()

    if opciones.generar:
        archivos = generar(manifiesto, opciones.generar)
        MANIFIESTO.write_text(json.dumps(manifiesto, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        carpeta = preparar_publicacion(archivos)
        print(f"Manifiesto actualizado con {len(archivos)} archivos. Copias con el nombre del Release en {carpeta}.")
        print("Para publicarlas:")
        print(f'  gh release upload {manifiesto["etiqueta"]} --repo {manifiesto["repositorio"]} --clobber "{carpeta}"/*')
        return

    import httpx

    token = token_github()
    print(f"Release {manifiesto['etiqueta']} de {manifiesto['repositorio']} "
          f"({'con tu sesión de GitHub' if token else 'sin token: solo funciona si el repositorio es público'})")
    with httpx.Client(timeout=httpx.Timeout(60, read=300)) as cliente:
        urls, cabeceras = None, None
        if token:
            try:
                urls, cabeceras = urls_privadas(manifiesto, cliente, token)
            except httpx.HTTPStatusError as error:
                sys.exit(f"No se pudo leer el Release ({error.response.status_code}): ¿existe la etiqueta "
                         f"{manifiesto['etiqueta']} y tu cuenta tiene acceso a {manifiesto['repositorio']}?")
        cuenta = sincronizar(manifiesto, opciones.solo, cliente, urls=urls, cabeceras=cabeceras)
    print(f"Listo: {cuenta['al_dia']} al día, {cuenta['descargados']} descargados, {cuenta['fallidos']} con error.")
    if cuenta["fallidos"]:
        sys.exit(1)


if __name__ == "__main__":
    main()

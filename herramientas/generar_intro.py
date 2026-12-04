"""Genera `frontend/public/audio/intro.mp3`: una pista electrónica original (bombo con graves, bajo y pad), ~26 s.

Es sintética y de autoría propia (dedicada al dominio público, CC0), así que no tiene derechos de terceros. Los graves
marcan un pulso fuerte que la intro lee como "beat" (`frontend/src/audio/intro.js`).

    python herramientas/generar_intro.py        # necesita numpy y ffmpeg
"""
import subprocess
import wave
from pathlib import Path

import numpy as np

SR, DURACION, BPM = 44100, 26.0, 120
SALIDA = Path(__file__).resolve().parents[1] / "frontend" / "public" / "audio" / "intro.mp3"


def bombo(n: int) -> np.ndarray:
    t = np.arange(n) / SR
    frecuencia = 45 + 90 * np.exp(-t * 28)
    return np.sin(2 * np.pi * np.cumsum(frecuencia) / SR) * np.exp(-t * 7)


def tono(f: float, n: int, ataque: float = 0.05) -> np.ndarray:
    t = np.arange(n) / SR
    onda = np.sin(2 * np.pi * f * t) + 0.4 * np.sin(2 * np.pi * 2 * f * t) + 0.2 * np.sin(2 * np.pi * 3 * f * t)
    return onda * np.minimum(1, t / ataque) * np.minimum(1, (n / SR - t) / 0.2)


def main() -> None:
    total = int(SR * DURACION)
    pista = np.zeros(total)
    paso = 60 / BPM
    notas = [55.0, 55.0, 43.65, 49.0]  # La, La, Fa, Sol (graves)
    acordes = [(220.0, 261.63, 329.63), (220.0, 261.63, 329.63), (174.61, 220.0, 261.63), (196.0, 246.94, 293.66)]
    for i in range(int(DURACION / paso)):
        inicio = int(i * paso * SR)
        entra = min(1.0, i / 8)  # crece durante los primeros 8 pulsos
        golpe = bombo(int(0.45 * SR))
        pista[inicio:inicio + golpe.size] += 1.0 * entra * golpe[: total - inicio]
        n = int(paso * SR)
        bajo = tono(notas[(i // 2) % 4], n)
        pista[inicio:inicio + n] += 0.35 * entra * bajo[: total - inicio]
        if i % 2 == 0:
            n2 = int(2 * paso * SR)
            pad = sum(tono(f, n2, 0.4) for f in acordes[(i // 2) % 4]) / 3
            fin = min(total, inicio + n2)
            pista[inicio:fin] += 0.18 * entra * pad[: fin - inicio]
    pista /= np.abs(pista).max() * 1.1
    pista[-SR:] *= np.linspace(1, 0, SR)
    wav = SALIDA.with_suffix(".wav")
    with wave.open(str(wav), "wb") as f:
        f.setnchannels(1), f.setsampwidth(2), f.setframerate(SR)
        f.writeframes((pista * 32767).astype(np.int16).tobytes())
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(wav), "-b:a", "128k", str(SALIDA)], check=True)
    wav.unlink()
    print(f"Escrito {SALIDA}")


if __name__ == "__main__":
    main()

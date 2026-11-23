"""Modelo A: CNN + BiGRU entrenado desde cero con CTC, al estilo de DeepSpeech2 (Amodei et al., 2016) en pequeño.

    espectrograma (cuadros × 80) ─► 2 convoluciones ─► proyección ─► 2 BiGRU ─► lineal ─► log-probabilidades por cuadro

- Las convoluciones detectan patrones locales del espectrograma y reducen el tiempo y las frecuencias a la cuarta parte
  (un cuadro cada 40 ms): la red recurrente trabaja con secuencias más cortas. Con el habla de este conjunto quedan al
  menos 2 cuadros por letra, suficiente para CTC. Se eligió por costo: en CPU, la GRU sobre cuadros de 20 ms tardaba
  12 s por época; así, unos 4 s.
- Las BiGRU leen la secuencia en los dos sentidos: cada cuadro ve lo que se dijo antes y lo que viene después.
- La salida tiene un valor por símbolo del vocabulario (blank, espacio y 26 letras) en cada cuadro.
"""
from torch import nn

from ctc import FEATURIZADOR, VOCABULARIO

CANALES = 32
PROYECCION = 256
OCULTAS = 192
CAPAS_GRU = 2
ABANDONO = 0.3


def _reducir(cuadros):
    """Cuadros que salen de una convolución de núcleo 3, paso 2 y relleno 1 en el tiempo: ⌊(T − 1) / 2⌋ + 1."""
    return (cuadros - 1) // 2 + 1


def cuadros_de_salida(cuadros_de_entrada):
    """Cuadros que salen de las dos convoluciones. Funciona con enteros y con tensores (lo usa la pérdida CTC para
    saber cuánto mide cada audio)."""
    return _reducir(_reducir(cuadros_de_entrada))


def _bloque(entrada: int) -> nn.Sequential:
    return nn.Sequential(nn.Conv2d(entrada, CANALES, kernel_size=3, stride=(2, 2), padding=1),  # (tiempo, frecuencia)
                         nn.BatchNorm2d(CANALES), nn.GELU())


def _anular_relleno(mapa, cuadros_validos):
    """Pone en cero los cuadros posteriores al largo real. Tras una convolución, el relleno deja de valer cero (sesgo,
    normalización y activación) y la siguiente lo vería en el borde: el último cuadro de un audio cambiaría según con
    quién va en el lote."""
    posiciones = mapa.new_tensor(range(mapa.shape[2]))[None, :]
    return mapa * (posiciones < cuadros_validos[:, None]).to(mapa.dtype)[:, None, :, None]


class ModeloDesdeCero(nn.Module):
    def __init__(self, bandas: int = FEATURIZADOR["bandas_mel"], simbolos: int = len(VOCABULARIO)):
        super().__init__()
        self.convolucion_1 = _bloque(1)
        self.convolucion_2 = _bloque(CANALES)
        bandas_reducidas = ((bandas - 1) // 2 + 1 - 1) // 2 + 1
        self.proyeccion = nn.Sequential(nn.Linear(CANALES * bandas_reducidas, PROYECCION), nn.GELU(), nn.Dropout(ABANDONO))
        self.recurrente = nn.GRU(PROYECCION, OCULTAS, num_layers=CAPAS_GRU, batch_first=True, bidirectional=True,
                                 dropout=ABANDONO)
        self.salida = nn.Sequential(nn.Dropout(ABANDONO), nn.Linear(2 * OCULTAS, simbolos))

    def forward(self, caracteristicas, cuadros_validos=None):
        """(lote, cuadros, bandas) → log-probabilidades (lote, cuadros_de_salida, símbolos).

        `cuadros_validos` (lote,) es el largo real de cada audio antes del relleno: sin él, la GRU que lee hacia atrás
        empezaría por los ceros del relleno. Con un solo audio (la app) no hace falta."""
        mapa = self.convolucion_1(caracteristicas.unsqueeze(1))  # (lote, canales, cuadros', bandas')
        if cuadros_validos is not None:
            mapa = _anular_relleno(mapa, _reducir(cuadros_validos))
        mapa = self.convolucion_2(mapa)
        if cuadros_validos is not None:
            mapa = _anular_relleno(mapa, cuadros_de_salida(cuadros_validos))
        lote, canales, cuadros, bandas = mapa.shape
        secuencia = self.proyeccion(mapa.permute(0, 2, 1, 3).reshape(lote, cuadros, canales * bandas))
        if cuadros_validos is None:
            secuencia, _ = self.recurrente(secuencia)
        else:
            empacada = nn.utils.rnn.pack_padded_sequence(secuencia, cuadros_de_salida(cuadros_validos).cpu(),
                                                         batch_first=True, enforce_sorted=False)
            secuencia, _ = nn.utils.rnn.pad_packed_sequence(self.recurrente(empacada)[0], batch_first=True,
                                                            total_length=cuadros)
        return self.salida(secuencia).log_softmax(dim=-1)

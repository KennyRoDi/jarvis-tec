"""Modelo B: XLS-R 300M (Babu et al., 2022) preentrenado sin transcripciones y ajustado con CTC.

    onda 16 kHz ─► 7 convoluciones (congeladas) ─► 24 capas Transformer ─► lineal (nueva) ─► log-probabilidades por cuadro

- XLS-R aprendió a representar el habla con 436 000 horas de audio sin transcribir en 128 idiomas (aprendizaje
  autosupervisado, como wav2vec 2.0 de Baevski et al., 2020). No sabe escribir: no está ajustado para reconocer ningún
  idioma, así que se cumple la regla de no partir de un reconocedor de español.
- Se agrega una capa lineal nueva con los 28 símbolos de `ctc.VOCABULARIO` (índice 0 = blank) y se ajusta todo con CTC
  salvo las convoluciones de entrada, que se dejan congeladas como en el ajuste original de wav2vec 2.0.
- Recibe la onda normalizada (no un espectrograma) y devuelve un cuadro cada 20 ms.
"""
import numpy
import torch
from transformers import Wav2Vec2ForCTC
from transformers.utils import logging

from ctc import VOCABULARIO

MODELO_BASE = "facebook/wav2vec2-xls-r-300m"
REVISION = "1a640f32ac3e39899438a2931f9924c02f080a54"  # versión exacta de los pesos en Hugging Face
# Regularización del ajuste: SpecAugment propio del modelo sobre sus representaciones (5 % de los cuadros tapados en
# tramos de 10) y abandono de 0.1; sin `layerdrop`, que vuelve aleatoria la profundidad y complica reproducir.
CONFIGURACION = {"mask_time_prob": 0.05, "mask_time_length": 10, "attention_dropout": 0.1, "hidden_dropout": 0.1,
                 "feat_proj_dropout": 0.0, "activation_dropout": 0.0, "final_dropout": 0.0, "layerdrop": 0.0}
FEATURIZADOR = {"tipo": "onda", "frecuencia": 16_000, "normalizacion": "media cero y varianza uno en cada audio"}


def dispositivo() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def crear() -> Wav2Vec2ForCTC:
    logging.set_verbosity_error()  # el aviso de pesos nuevos (lm_head) y descartados (cuantizador) es el esperado
    modelo = Wav2Vec2ForCTC.from_pretrained(MODELO_BASE, revision=REVISION, vocab_size=len(VOCABULARIO), pad_token_id=0,
                                            ctc_zero_infinity=True, **CONFIGURACION)
    modelo.freeze_feature_encoder()
    return modelo.to(dispositivo())


def congelar_transformer(modelo: Wav2Vec2ForCTC, congelado: bool) -> None:
    """Con `congelado`, solo aprende la capa nueva: al principio sus salidas son al azar y sus gradientes dañarían lo
    preentrenado (Baevski et al., 2020, no entrenan el Transformer en las primeras actualizaciones)."""
    for nombre, parametro in modelo.named_parameters():
        if not nombre.startswith("lm_head") and not nombre.startswith("wav2vec2.feature_extractor"):
            parametro.requires_grad = not congelado


def normalizar_onda(onda: numpy.ndarray) -> numpy.ndarray:
    """Media cero y varianza uno, como el extractor de características de XLS-R (la app debe hacer lo mismo)."""
    return ((onda - onda.mean()) / numpy.sqrt(onda.var() + 1e-7)).astype(numpy.float32)


def cuadros_de_salida(modelo: Wav2Vec2ForCTC, muestras):
    return modelo._get_feat_extract_output_lengths(muestras)


def salida(modelo: Wav2Vec2ForCTC, lote) -> tuple[torch.Tensor, torch.Tensor]:
    """(ondas rellenadas, muestras válidas, …) → (log-probabilidades (lote, cuadros, símbolos), cuadros válidos)."""
    ondas, muestras = lote[0], lote[1]
    mascara = (torch.arange(ondas.shape[1])[None, :] < muestras[:, None]).long()
    destino = next(modelo.parameters()).device
    logits = modelo(ondas.to(destino), attention_mask=mascara.to(destino)).logits
    return logits.float().log_softmax(dim=-1), cuadros_de_salida(modelo, muestras)

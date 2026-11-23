"""Arquitecturas preentrenadas para transfer learning (V-02): MobileNetV3-Large y EfficientNet-B0 (torchvision, ImageNet).

Estrategia de fine-tuning en dos fases (justificación en el análisis):
1. **Cabeza:** la base (`features`) congelada; solo se entrena el clasificador nuevo con una tasa alta. Con pocos datos
   evita destruir las características de ImageNet mientras la cabeza aún es aleatoria.
2. **Ajuste:** se descongelan los últimos `bloques` de `features` (los más específicos de la tarea) con una tasa 10 veces
   menor. Los primeros bloques (bordes, texturas) siguen congelados.
"""
from torch import nn
from torchvision import models

ARQUITECTURAS = {
    "mobilenet_v3": ("MobileNetV3-Large", models.mobilenet_v3_large, models.MobileNet_V3_Large_Weights.IMAGENET1K_V2),
    "efficientnet_b0": ("EfficientNet-B0", models.efficientnet_b0, models.EfficientNet_B0_Weights.IMAGENET1K_V1),
}
# Normalización de ImageNet: la misma que usaron los pesos preentrenados (va a preproceso.json en V-03).
MEDIA = (0.485, 0.456, 0.406)
DESVIACION = (0.229, 0.224, 0.225)


def construir(arquitectura: str, n_clases: int, preentrenado: bool = True) -> nn.Module:
    """Modelo con la última capa reemplazada por una de `n_clases` salidas. `preentrenado=False` solo para pruebas."""
    if arquitectura not in ARQUITECTURAS:
        raise ValueError(f"Arquitectura desconocida '{arquitectura}' (use {', '.join(ARQUITECTURAS)}).")
    _, fabrica, pesos = ARQUITECTURAS[arquitectura]
    modelo = fabrica(weights=pesos if preentrenado else None)
    ultima = modelo.classifier[-1]
    modelo.classifier[-1] = nn.Linear(ultima.in_features, n_clases)
    return modelo


def congelar_base(modelo: nn.Module) -> None:
    """Fase 1: solo el clasificador se entrena."""
    for parametro in modelo.features.parameters():
        parametro.requires_grad = False
    for parametro in modelo.classifier.parameters():
        parametro.requires_grad = True


def descongelar_ultimos(modelo: nn.Module, bloques: int) -> None:
    """Fase 2: además del clasificador, los últimos `bloques` de `features`."""
    congelar_base(modelo)
    for bloque in list(modelo.features.children())[-bloques:] if bloques > 0 else []:
        for parametro in bloque.parameters():
            parametro.requires_grad = True


def modo_entrenamiento(modelo: nn.Module) -> None:
    """`model.train()`, pero las BatchNorm cuyos parámetros están congelados quedan en modo evaluación. Si no, siguen
    actualizando sus estadísticas con los datos nuevos aunque su capa esté "congelada", y en la fase de cabeza la
    validación se degrada (medido con FER-2013 en MobileNetV3, ver SPEC.md)."""
    modelo.train()
    for modulo in modelo.modules():
        if isinstance(modulo, nn.modules.batchnorm._BatchNorm) and not any(p.requires_grad for p in modulo.parameters()):
            modulo.eval()


def entrenables(modelo: nn.Module) -> list[nn.Parameter]:
    return [parametro for parametro in modelo.parameters() if parametro.requires_grad]

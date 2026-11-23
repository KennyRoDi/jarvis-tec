"""Genera `modelo_prueba.onnx`: un clasificador diminuto con el contrato de `entrenamiento_vision/exportar.py`.

Entrada `float32[N, 3, H, W]` (ya normalizada), salida logits `[N, 4]` = promedio de cada canal × PESOS + SESGO.
Con la media y desviación de `preproceso.json` de las pruebas, un rostro rojo da felicidad, uno verde tristeza,
uno azul sorpresa y uno gris neutral. Sirve para que la CI pruebe la inferencia sin los modelos reales (17 MB).

    venv-vision/bin/python backend/features/vision_facial/pruebas/generar_modelo_prueba.py   # necesita `onnx`
"""
from pathlib import Path

import numpy as np

PESOS = np.array([[4.0, -2.0, -2.0, 0.0],    # rojo
                  [-2.0, 4.0, -2.0, 0.0],    # verde
                  [-2.0, -2.0, 4.0, 0.0]],   # azul
                 dtype=np.float32)
SESGO = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32)  # sin color dominante: neutral


def construir():
    import onnx  # solo aquí: las pruebas importan PESOS y SESGO sin tener `onnx` instalado
    from onnx import TensorProto, helper, numpy_helper
    nodos = [helper.make_node("GlobalAveragePool", ["entrada"], ["promedio"]),
             helper.make_node("Flatten", ["promedio"], ["plano"]),
             helper.make_node("Gemm", ["plano", "pesos", "sesgo"], ["logits"])]
    grafo = helper.make_graph(
        nodos, "modelo_prueba",
        [helper.make_tensor_value_info("entrada", TensorProto.FLOAT, ["lote", 3, "alto", "ancho"])],
        [helper.make_tensor_value_info("logits", TensorProto.FLOAT, ["lote", 4])],
        [numpy_helper.from_array(PESOS, "pesos"), numpy_helper.from_array(SESGO, "sesgo")])
    modelo = helper.make_model(grafo, opset_imports=[helper.make_opsetid("", 18)], ir_version=8)
    onnx.checker.check_model(modelo)
    return modelo


if __name__ == "__main__":
    import onnx
    onnx.save(construir(), Path(__file__).with_name("modelo_prueba.onnx"))

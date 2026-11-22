"""Configuración de pytest para `entrenamiento_voz/` (se ejecuta con `cd entrenamiento_voz && pytest`)."""


def pytest_configure(config):
    config.addinivalue_line("markers", "reproduce: reentrena el modelo y compara con metricas.json (lento; "
                                       "excluir en desarrollo con -m 'not reproduce')")

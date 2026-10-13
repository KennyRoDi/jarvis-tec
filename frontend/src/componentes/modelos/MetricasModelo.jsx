// Métricas del último entrenamiento (de /info) dentro de la tarjeta seleccionada.

import { useInfoModelo } from '../../hooks/useInfoModelo'
import { formatearMetrica, metricasPrincipales } from '../../utilidades/formato'
import ESTILOS from './MetricasModelo.module.css'

export function MetricasModelo({ modelo }) {
  const info = useInfoModelo(modelo.slug)
  const metricas = metricasPrincipales(info.datos?.metricas)

  let contenido
  if (!modelo.entrenado || (info.estado === 'listo' && !info.datos.metricas)) {
    contenido = <span className={ESTILOS.pendiente}>SIN MÉTRICAS · REQUIERE ENTRENAMIENTO</span>
  } else if (info.estado === 'cargando') {
    contenido = <span className={ESTILOS.tenue}>CARGANDO MÉTRICAS…</span>
  } else if (info.estado === 'error') {
    contenido = <span className={ESTILOS.pendiente}>NO SE PUDIERON CARGAR LAS MÉTRICAS</span>
  } else if (!metricas.length) {
    contenido = <span className={ESTILOS.tenue}>MÉTRICAS EN /info</span>
  } else {
    contenido = metricas.map(({ clave, etiqueta, valor }) => (
      <span key={clave} className={ESTILOS.metrica}>
        {etiqueta} <span className={ESTILOS.valor}>{formatearMetrica(valor)}</span>
      </span>
    ))
  }

  return <span className={ESTILOS.metricas}>{contenido}</span>
}

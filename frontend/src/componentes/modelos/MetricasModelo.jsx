// Métricas del último entrenamiento (de /info) dentro de la tarjeta seleccionada.

import { useInfoModelo } from '../../hooks/useInfoModelo'
import { formatearMetrica, metricasPrincipales } from '../../utilidades/formato'
import estilos from './MetricasModelo.module.css'

export function MetricasModelo({ modelo }) {
  const info = useInfoModelo(modelo.slug)
  const metricas = metricasPrincipales(info.datos?.metricas)

  let contenido
  if (!modelo.entrenado || (info.estado === 'listo' && !info.datos.metricas)) {
    contenido = <span className={estilos.pendiente}>SIN MÉTRICAS · REQUIERE ENTRENAMIENTO</span>
  } else if (info.estado === 'cargando') {
    contenido = <span className={estilos.tenue}>CARGANDO MÉTRICAS…</span>
  } else if (info.estado === 'error') {
    contenido = <span className={estilos.pendiente}>NO SE PUDIERON CARGAR LAS MÉTRICAS</span>
  } else if (!metricas.length) {
    contenido = <span className={estilos.tenue}>MÉTRICAS EN /info</span>
  } else {
    contenido = metricas.map(({ clave, etiqueta, valor }) => (
      <span key={clave} className={estilos.metrica}>
        {etiqueta} <span className={estilos.valor}>{formatearMetrica(valor)}</span>
      </span>
    ))
  }

  return <span className={estilos.metricas}>{contenido}</span>
}

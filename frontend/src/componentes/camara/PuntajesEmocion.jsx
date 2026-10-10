// Rejilla de las 8 emociones del contrato con su puntaje. Sin datos, los valores quedan en «—».

import { EMOCIONES } from '../../utilidades/formato'
import estilos from './PuntajesEmocion.module.css'

export function PuntajesEmocion({ puntajes }) {
  const maximo = puntajes ? Math.max(...EMOCIONES.map((e) => puntajes[e] ?? 0)) : null

  return (
    <dl className={estilos.rejilla}>
      {EMOCIONES.map((emocion) => {
        const valor = puntajes?.[emocion] ?? null
        const dominante = valor != null && valor === maximo
        return (
          <div key={emocion} className={estilos.emocion} data-dominante={dominante}>
            <div className={estilos.fila}>
              <dt className={estilos.nombre}>{emocion.toUpperCase()}</dt>
              <dd className={estilos.valor}>{valor == null ? '—' : valor.toFixed(2)}</dd>
            </div>
            <div className={estilos.pista}>
              <div className={estilos.barra} style={{ width: `${(valor ?? 0) * 100}%` }} />
            </div>
          </div>
        )
      })}
    </dl>
  )
}

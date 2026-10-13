// Rejilla de las 8 emociones del contrato con su puntaje. Sin datos, los valores quedan en «—».

import { EMOCIONES } from '../../utilidades/formato'
import ESTILOS from './PuntajesEmocion.module.css'

export function PuntajesEmocion({ puntajes }) {
  const maximo = puntajes ? Math.max(...EMOCIONES.map((emocion) => puntajes[emocion] ?? 0)) : null

  return (
    <dl className={ESTILOS.rejilla}>
      {EMOCIONES.map((emocion) => {
        const valor = puntajes?.[emocion] ?? null
        const dominante = valor != null && valor === maximo
        return (
          <div key={emocion} className={ESTILOS.emocion} data-dominante={dominante}>
            <div className={ESTILOS.fila}>
              <dt className={ESTILOS.nombre}>{emocion.toUpperCase()}</dt>
              <dd className={ESTILOS.valor}>{valor == null ? '—' : valor.toFixed(2)}</dd>
            </div>
            <div className={ESTILOS.pista}>
              <div className={ESTILOS.barra} style={{ width: `${(valor ?? 0) * 100}%` }} />
            </div>
          </div>
        )
      })}
    </dl>
  )
}

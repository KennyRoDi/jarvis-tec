// Barras horizontales por clase con su probabilidad, en el orden de la API; la clase predicha va resaltada.

import ESTILOS from './BarrasProbabilidad.module.css'

export function BarrasProbabilidad({ probabilidades, prediccion }) {
  const entradas = Object.entries(probabilidades)
  const ganadora = String(prediccion)

  return (
    <ul className={ESTILOS.barras}>
      {entradas.map(([clase, valor]) => (
        <li key={clase} className={ESTILOS.fila} data-ganadora={clase === ganadora}>
          <span className={ESTILOS.clase}>{clase}</span>
          <span className={ESTILOS.pista}>
            <span className={ESTILOS.barra} style={{ width: `${valor * 100}%` }} />
          </span>
          <span className={ESTILOS.valor}>{valor.toFixed(2)}</span>
        </li>
      ))}
    </ul>
  )
}

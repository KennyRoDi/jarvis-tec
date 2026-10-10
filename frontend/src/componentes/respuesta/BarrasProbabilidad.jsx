// Barras horizontales por clase con su probabilidad, en el orden de la API; la clase predicha va resaltada.

import estilos from './BarrasProbabilidad.module.css'

export function BarrasProbabilidad({ probabilidades, prediccion }) {
  const entradas = Object.entries(probabilidades)
  const ganadora = String(prediccion)

  return (
    <ul className={estilos.barras}>
      {entradas.map(([clase, valor]) => (
        <li key={clase} className={estilos.fila} data-ganadora={clase === ganadora}>
          <span className={estilos.clase} title={clase}>
            {clase}
          </span>
          <span className={estilos.pista}>
            <span className={estilos.barra} style={{ width: `${valor * 100}%` }} />
          </span>
          <span className={estilos.valor}>{valor.toFixed(2)}</span>
        </li>
      ))}
    </ul>
  )
}

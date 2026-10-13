// «CARGA DEL NÚCLEO» con porcentaje y barra (8–14 s). La animación escribe el número y el ancho de la barra.

import ESTILOS from './CargaNucleo.module.css'

export function CargaNucleo({ ref, refNumero, refBarra }) {
  return (
    <div ref={ref} className={ESTILOS.carga}>
      <div className={ESTILOS.rotulo}>CARGA DEL NÚCLEO</div>
      <div ref={refNumero} className={ESTILOS.numero}>
        0%
      </div>
      <div className={ESTILOS.pista}>
        <div ref={refBarra} className={ESTILOS.barra} />
      </div>
    </div>
  )
}

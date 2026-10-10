// «CARGA DEL NÚCLEO» con porcentaje y barra (8–14 s). La animación escribe el número y el ancho de la barra.

import estilos from './CargaNucleo.module.css'

export function CargaNucleo({ ref, refNumero, refBarra }) {
  return (
    <div ref={ref} className={estilos.carga}>
      <div className={estilos.rotulo}>CARGA DEL NÚCLEO</div>
      <div ref={refNumero} className={estilos.numero}>
        0%
      </div>
      <div className={estilos.pista}>
        <div ref={refBarra} className={estilos.barra} />
      </div>
    </div>
  )
}

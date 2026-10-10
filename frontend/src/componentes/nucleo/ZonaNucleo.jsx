// Zona central: marco, cabecera, área del núcleo animado con telemetría y pie con nombre, estado y voz.

import { AvisoDesconexion } from './AvisoDesconexion'
import { PieNucleo } from './PieNucleo'
import { SelectorEstado } from './SelectorEstado'
import { Telemetria } from './Telemetria'
import estilos from './ZonaNucleo.module.css'

export function ZonaNucleo() {
  return (
    <section className={estilos.zona} aria-label="Núcleo de JARVIS">
      <div className={estilos.marco} aria-hidden="true">
        <span className={estilos.esquina} data-pos="si" />
        <span className={estilos.esquina} data-pos="sd" />
        <span className={estilos.esquina} data-pos="ii" />
        <span className={estilos.esquina} data-pos="id" />
      </div>
      <div className={estilos.cabecera}>
        <span className={estilos.rotulo}>NÚCLEO // N-01</span>
        {import.meta.env.DEV && <SelectorEstado />}
      </div>
      <div className={estilos.area}>
        <Telemetria />
        <AvisoDesconexion />
      </div>
      <PieNucleo />
    </section>
  )
}

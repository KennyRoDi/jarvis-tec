// Zona central: marco, cabecera, área del núcleo animado con telemetría y pie con nombre, estado y voz.

import { useAtajosEstado } from '../../hooks/useAtajosEstado'
import { Aviso } from '../comunes/Aviso'
import { AvisoDesconexion } from './AvisoDesconexion'
import { Nucleo } from './Nucleo'
import { PieNucleo } from './PieNucleo'
import { Telemetria } from './Telemetria'
import estilos from './ZonaNucleo.module.css'

export function ZonaNucleo() {
  useAtajosEstado()

  return (
    <section className={estilos.zona} aria-label="Núcleo de JARVIS">
      <div className={estilos.marco} aria-hidden="true" data-despliegue="0">
        <span className={estilos.esquina} data-pos="si" />
        <span className={estilos.esquina} data-pos="sd" />
        <span className={estilos.esquina} data-pos="ii" />
        <span className={estilos.esquina} data-pos="id" />
      </div>
      <div className={estilos.cabecera} data-despliegue="3">
        <span className={estilos.rotulo}>NÚCLEO // N-01</span>
      </div>
      <div className={estilos.area}>
        <Nucleo />
        <Telemetria />
        <AvisoDesconexion />
        <Aviso />
      </div>
      <PieNucleo />
    </section>
  )
}

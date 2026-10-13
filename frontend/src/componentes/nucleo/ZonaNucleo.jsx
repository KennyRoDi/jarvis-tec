// Zona central: marco, cabecera, área del núcleo animado con telemetría y pie con nombre, estado y voz.

import { useAtajosEstado } from '../../hooks/useAtajosEstado'
import { Aviso } from '../comunes/Aviso'
import { AvisoDesconexion } from './AvisoDesconexion'
import { Nucleo } from './Nucleo'
import { PieNucleo } from './PieNucleo'
import { Telemetria } from './Telemetria'
import ESTILOS from './ZonaNucleo.module.css'

export function ZonaNucleo() {
  useAtajosEstado()

  return (
    <section className={ESTILOS.zona} aria-label="Núcleo de JARVIS">
      <div className={ESTILOS.marco} aria-hidden="true" data-despliegue="0">
        <span className={ESTILOS.esquina} data-pos="si" />
        <span className={ESTILOS.esquina} data-pos="sd" />
        <span className={ESTILOS.esquina} data-pos="ii" />
        <span className={ESTILOS.esquina} data-pos="id" />
      </div>
      <div className={ESTILOS.cabecera} data-despliegue="3">
        <span className={ESTILOS.rotulo}>NÚCLEO // N-01</span>
      </div>
      <div className={ESTILOS.area}>
        <Nucleo />
        <Telemetria />
        <AvisoDesconexion />
        <Aviso />
      </div>
      <PieNucleo />
    </section>
  )
}

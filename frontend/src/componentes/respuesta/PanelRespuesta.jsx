// Panel de respuesta: última predicción (o aviso), barras de probabilidad si es clasificación e historial.
// Los textos de los modelos pueden ser largos: si no caben como titular, el titular es el resultado corto y el
// texto completo va debajo con scroll (JARVIS lo lee entero).

import { useStore } from '../../estado/store'
import { Panel } from '../comunes/Panel'
import { BarrasProbabilidad } from './BarrasProbabilidad'
import { Historial } from './Historial'
import estilos from './PanelRespuesta.module.css'

const MAXIMO_TITULAR = 90

export function PanelRespuesta() {
  const respuesta = useStore((s) => s.respuesta)
  const meta = respuesta ? `${respuesta.nombre.toUpperCase()} · ${respuesta.hora}` : null
  const largo = respuesta && respuesta.texto.length > MAXIMO_TITULAR

  return (
    <Panel corte="a" titulo="RESPUESTA" meta={meta} interiorClassName={estilos.interior} data-despliegue="8">
      {!respuesta && <p className={`${estilos.titular} ${estilos.vacio}`}>Sin respuestas todavía.</p>}
      {respuesta && (
        <>
          <p className={estilos.titular} data-aviso={respuesta.aviso}>
            {largo ? respuesta.corto : respuesta.texto}
          </p>
          {largo && <p className={estilos.detalle}>{respuesta.texto}</p>}
          {respuesta.probabilidades && (
            <BarrasProbabilidad probabilidades={respuesta.probabilidades} prediccion={respuesta.prediccion} />
          )}
        </>
      )}
      <Historial />
    </Panel>
  )
}

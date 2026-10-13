// Panel de respuesta: última predicción (o aviso), barras de probabilidad si es clasificación e historial.
// Los textos de los modelos pueden ser largos: si no caben como titular, el titular es el resultado corto y el
// texto completo va debajo. Nada se corta: el cuerpo de la respuesta tiene su propio scroll.

import { useStore } from '../../estado/store'
import { numeroModelo } from '../../utilidades/formato'
import { Panel } from '../comunes/Panel'
import { BarrasProbabilidad } from './BarrasProbabilidad'
import { Historial } from './Historial'
import ESTILOS from './PanelRespuesta.module.css'

const MAXIMO_TITULAR = 90

/** «PRUEBA CON» de un comando no reconocido (SPEC §6): clic = copiar la sugerencia al campo de comando. */
function Sugerencias({ sugerencias }) {
  const setComando = useStore((estado) => estado.setComandoBorrador)
  const usar = (texto) => {
    setComando(texto)
    document.getElementById('campo-comando')?.focus()
  }
  return (
    <div className={ESTILOS.sugerencias}>
      <span className={ESTILOS.pruebaCon}>PRUEBA CON</span>
      {sugerencias.map((texto) => (
        <button key={texto} type="button" className={ESTILOS.sugerencia} onClick={() => usar(texto)}>
          › {texto}
        </button>
      ))}
    </div>
  )
}

export function PanelRespuesta() {
  const respuesta = useStore((estado) => estado.respuesta)
  const id = useStore((estado) => estado.modelos.find((candidato) => candidato.slug === respuesta?.slug)?.id)
  const largo = respuesta && respuesta.texto.length > MAXIMO_TITULAR
  const origen = respuesta && (id != null ? `${numeroModelo(id)} · ${respuesta.nombre}` : respuesta.nombre)

  return (
    <Panel corte="a" titulo="RESPUESTA" meta={respuesta?.hora} interiorClassName={ESTILOS.interior} data-despliegue="8">
      {respuesta && (
        <p className={`${ESTILOS.origen} dos-lineas`} title={origen}>
          {origen}
        </p>
      )}
      <div className={ESTILOS.cuerpo}>
        {!respuesta && <p className={`${ESTILOS.titular} ${ESTILOS.vacio}`}>Sin respuestas todavía.</p>}
        {respuesta && (
          <>
            <p className={ESTILOS.titular} data-aviso={respuesta.aviso}>
              {largo ? respuesta.corto : respuesta.texto}
            </p>
            {largo && <p className={ESTILOS.detalle}>{respuesta.texto}</p>}
            {respuesta.probabilidades && (
              <BarrasProbabilidad probabilidades={respuesta.probabilidades} prediccion={respuesta.prediccion} />
            )}
            {respuesta.sugerencias?.length > 0 && <Sugerencias sugerencias={respuesta.sugerencias} />}
          </>
        )}
      </div>
      <Historial />
    </Panel>
  )
}

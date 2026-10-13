// Panel de modelos: las tarjetas de GET /api/modelos con su estado; el conteo sale de la API.

import { useEffect, useRef } from 'react'
import { useStore } from '../../estado/store'
import { Panel } from '../comunes/Panel'
import { MetricasModelo } from './MetricasModelo'
import { TarjetaModelo } from './TarjetaModelo'
import ESTILOS from './PanelModelos.module.css'

export function PanelModelos() {
  const modelos = useStore((estado) => estado.modelos)
  const cargando = useStore((estado) => estado.cargandoModelos)
  const seleccionado = useStore((estado) => estado.slugSeleccionado)
  const seleccionar = useStore((estado) => estado.seleccionarModelo)
  const lista = useRef(null)

  // Lleva la tarjeta seleccionada a la vista (p. ej. al elegirla por voz). Se ajusta solo la lista:
  // scrollIntoView también desplazaría los contenedores del lienzo.
  useEffect(() => {
    const contenedor = lista.current
    const tarjeta = contenedor?.querySelector('[aria-pressed="true"]')
    if (!tarjeta) return
    const arriba = tarjeta.offsetTop - contenedor.offsetTop
    const abajo = arriba + tarjeta.offsetHeight
    if (arriba < contenedor.scrollTop) contenedor.scrollTop = arriba
    else if (abajo > contenedor.scrollTop + contenedor.clientHeight) contenedor.scrollTop = abajo - contenedor.clientHeight
  }, [seleccionado, modelos])

  const entrenados = modelos.filter((modelo) => modelo.entrenado).length
  const pendientes = modelos.length - entrenados
  const meta = modelos.length ? (
    <>
      {entrenados} ENTRENADOS
      {pendientes > 0 && <span className={ESTILOS.pendientes}> · {pendientes} PENDIENTES</span>}
    </>
  ) : null

  return (
    <Panel corte="b" titulo="MODELOS" meta={meta} className={ESTILOS.panel} interiorClassName={ESTILOS.interior} data-despliegue="7">
      <div ref={lista} className={ESTILOS.lista}>
        {modelos.map((modelo) => (
          <TarjetaModelo
            key={modelo.slug}
            modelo={modelo}
            seleccionado={modelo.slug === seleccionado}
            alSeleccionar={() => seleccionar(modelo.slug)}
          >
            <MetricasModelo modelo={modelo} />
          </TarjetaModelo>
        ))}
        {!modelos.length && <p className={ESTILOS.vacio}>{cargando ? 'CARGANDO MODELOS…' : 'SIN MODELOS'}</p>}
      </div>
    </Panel>
  )
}

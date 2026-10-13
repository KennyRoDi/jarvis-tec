// Panel de modelos: las tarjetas de GET /api/modelos con su estado; el conteo sale de la API.

import { useEffect, useRef } from 'react'
import { useStore } from '../../estado/store'
import { Panel } from '../comunes/Panel'
import { MetricasModelo } from './MetricasModelo'
import { TarjetaModelo } from './TarjetaModelo'
import estilos from './PanelModelos.module.css'

export function PanelModelos() {
  const modelos = useStore((s) => s.modelos)
  const cargando = useStore((s) => s.cargandoModelos)
  const seleccionado = useStore((s) => s.slugSeleccionado)
  const seleccionar = useStore((s) => s.seleccionarModelo)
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

  const entrenados = modelos.filter((m) => m.entrenado).length
  const pendientes = modelos.length - entrenados
  const meta = modelos.length ? (
    <>
      {entrenados} ENTRENADOS
      {pendientes > 0 && <span className={estilos.pendientes}> · {pendientes} PENDIENTES</span>}
    </>
  ) : null

  return (
    <Panel corte="b" titulo="MODELOS" meta={meta} className={estilos.panel} interiorClassName={estilos.interior} data-despliegue="7">
      <div ref={lista} className={estilos.lista}>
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
        {!modelos.length && <p className={estilos.vacio}>{cargando ? 'CARGANDO MODELOS…' : 'SIN MODELOS'}</p>}
      </div>
    </Panel>
  )
}

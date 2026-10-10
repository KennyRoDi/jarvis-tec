// Panel de modelos: las tarjetas de GET /api/modelos con su estado; el conteo sale de la API.

import { useStore } from '../../estado/store'
import { Panel } from '../comunes/Panel'
import { TarjetaModelo } from './TarjetaModelo'
import estilos from './PanelModelos.module.css'

export function PanelModelos() {
  const modelos = useStore((s) => s.modelos)
  const cargando = useStore((s) => s.cargandoModelos)
  const seleccionado = useStore((s) => s.slugSeleccionado)
  const seleccionar = useStore((s) => s.seleccionarModelo)

  const entrenados = modelos.filter((m) => m.entrenado).length
  const pendientes = modelos.length - entrenados
  const meta = modelos.length ? (
    <>
      {entrenados} ENTRENADOS
      {pendientes > 0 && <span className={estilos.pendientes}> · {pendientes} PENDIENTES</span>}
    </>
  ) : null

  return (
    <Panel corte="b" titulo="MODELOS" meta={meta} className={estilos.panel} interiorClassName={estilos.interior}>
      <div className={estilos.lista}>
        {modelos.map((modelo) => (
          <TarjetaModelo
            key={modelo.slug}
            modelo={modelo}
            seleccionado={modelo.slug === seleccionado}
            alSeleccionar={() => seleccionar(modelo.slug)}
          />
        ))}
        {!modelos.length && <p className={estilos.vacio}>{cargando ? 'CARGANDO MODELOS…' : 'SIN MODELOS'}</p>}
      </div>
    </Panel>
  )
}

// Formulario del modelo seleccionado. Los campos se generan desde `esquema_entrada` (fase de modelos).

import { useStore } from '../../estado/store'
import { etiquetaTipo, numeroModelo } from '../../utilidades/formato'
import { Panel } from '../comunes/Panel'
import estilos from './FormularioModelo.module.css'

export function FormularioModelo() {
  const modelo = useStore((s) => s.modelos.find((m) => m.slug === s.slugSeleccionado) ?? null)
  const bloqueado = modelo != null && !modelo.entrenado

  return (
    <Panel corte="b" titulo="FORMULARIO DEL MODELO" meta="ESQUEMA · — CAMPOS" interiorClassName={estilos.interior}>
      {modelo ? (
        <>
          <div className={estilos.encabezado}>
            <h3 className={estilos.nombre}>
              <span className={estilos.numero}>{numeroModelo(modelo.id)}</span> · {modelo.nombre}
            </h3>
            <span className={estilos.tipo}>{etiquetaTipo(modelo.tipo)}</span>
          </div>
          {bloqueado && (
            <div className={estilos.aviso} role="status">
              <strong className={estilos.avisoTitulo}>MODELO AÚN NO ENTRENADO</strong>
              <span className={estilos.avisoTexto}>Entrena «{modelo.nombre}» en el backend para habilitar el formulario.</span>
            </div>
          )}
          <div className={estilos.campos} data-bloqueado={bloqueado} />
          {bloqueado ? (
            <button type="button" className={`${estilos.boton} ${estilos.botonBloqueado}`} disabled>
              MODELO NO DISPONIBLE
            </button>
          ) : (
            <button type="button" className={estilos.boton}>
              EJECUTAR MODELO ▸
            </button>
          )}
        </>
      ) : (
        <p className={estilos.vacio}>Selecciona un modelo del panel.</p>
      )}
    </Panel>
  )
}

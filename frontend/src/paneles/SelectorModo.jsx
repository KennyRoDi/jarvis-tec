// Pestañas de los modos de la interfaz unificada (Etapa 2). El modo vive en el store (useStore.modo).

import { useStore } from '../estado/store'
import { MODOS } from './modos'
import ESTILOS from './SelectorModo.module.css'

export function SelectorModo() {
  const modo = useStore((estado) => estado.modo)
  const setModo = useStore((estado) => estado.setModo)

  return (
    <nav className={ESTILOS.selector} role="tablist" aria-label="Modo de la interfaz">
      {MODOS.map((opcion) => (
        <button
          key={opcion.id}
          type="button"
          role="tab"
          aria-selected={modo === opcion.id}
          title={opcion.descripcion}
          className={`${ESTILOS.pestana} ${modo === opcion.id ? ESTILOS.activa : ''}`}
          onClick={() => setModo(opcion.id)}
        >
          {opcion.etiqueta}
        </button>
      ))}
    </nav>
  )
}

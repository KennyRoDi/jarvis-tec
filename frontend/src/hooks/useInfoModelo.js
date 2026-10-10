// GET /api/modelos/{slug}/info con caché en el store. Al cargar por primera vez prellena el formulario con
// entrada_ejemplo (SPEC §5). Reintenta al recuperar la conexión si había fallado.

import { useEffect } from 'react'
import { infoModelo, SIN_CONEXION } from '../api/cliente'
import { CONEXION, useStore } from '../estado/store'
import { camposDesdeEsquema, valoresIniciales } from '../utilidades/esquema'

// Peticiones en curso por slug. El resultado va al store, así que no se cancelan al desmontar.
const enCurso = new Set()

function cargar(slug) {
  enCurso.add(slug)
  useStore.getState().setInfoModelo(slug, { estado: 'cargando', datos: null, error: null })
  infoModelo(slug)
    .then((datos) => {
      const estado = useStore.getState()
      estado.setInfoModelo(slug, { estado: 'listo', datos, error: null })
      if (!estado.formularios[slug]) {
        const campos = camposDesdeEsquema(datos.esquema_entrada)
        estado.setFormulario(slug, { valores: valoresIniciales(campos, datos.entrada_ejemplo), errores: {} })
      }
    })
    .catch((error) => {
      useStore.getState().setInfoModelo(slug, { estado: 'error', datos: null, error })
      if (error.codigo === SIN_CONEXION) useStore.getState().marcarDesconectada()
    })
    .finally(() => enCurso.delete(slug))
}

export function useInfoModelo(slug) {
  const info = useStore((s) => (slug ? s.infoModelos[slug] : null))
  const enLinea = useStore((s) => s.conexion === CONEXION.EN_LINEA)

  useEffect(() => {
    if (!slug || !enLinea || enCurso.has(slug)) return
    const actual = useStore.getState().infoModelos[slug]
    if (!actual || actual.estado === 'error') cargar(slug)
  }, [slug, enLinea])

  return info ?? { estado: 'cargando', datos: null, error: null }
}

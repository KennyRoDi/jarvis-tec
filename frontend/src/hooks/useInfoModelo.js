// GET /api/modelos/{slug}/info con caché en el store. Al cargar por primera vez prellena el formulario con
// entrada_ejemplo (SPEC §5). Reintenta al recuperar la conexión si había fallado.

import { useEffect } from 'react'
import { infoModelo, SIN_CONEXION } from '../api/cliente'
import { CONEXION, useStore } from '../estado/store'
import { camposDesdeEsquema, valoresIniciales } from '../utilidades/esquema'

// Peticiones en curso por slug. El resultado va al store, así que no se cancelan al desmontar.
const enCurso = new Map()

function cargar(slug) {
  useStore.getState().setInfoModelo(slug, { estado: 'cargando', datos: null, error: null })
  const pedido = infoModelo(slug)
    .then((datos) => {
      const estado = useStore.getState()
      estado.setInfoModelo(slug, { estado: 'listo', datos, error: null })
      if (!estado.formularios[slug]) {
        const campos = camposDesdeEsquema(datos.esquema_entrada)
        estado.setFormulario(slug, { valores: valoresIniciales(campos, datos.entrada_ejemplo), errores: {} })
      }
      return datos
    })
    .catch((error) => {
      useStore.getState().setInfoModelo(slug, { estado: 'error', datos: null, error })
      if (error.codigo === SIN_CONEXION) useStore.getState().marcarDesconectada()
      throw error
    })
    .finally(() => enCurso.delete(slug))
  enCurso.set(slug, pedido)
  return pedido
}

/** La info de `slug` desde la caché, o la pide (esperando la petición en curso si la hay). Lanza el ApiError. */
export function cargarInfo(slug) {
  const actual = useStore.getState().infoModelos[slug]
  if (actual?.estado === 'listo') return Promise.resolve(actual.datos)
  return enCurso.get(slug) ?? cargar(slug)
}

export function useInfoModelo(slug) {
  const info = useStore((estado) => (slug ? estado.infoModelos[slug] : null))
  const enLinea = useStore((estado) => estado.conexion === CONEXION.EN_LINEA)

  useEffect(() => {
    if (!slug || !enLinea || enCurso.has(slug)) return
    const actual = useStore.getState().infoModelos[slug]
    if (!actual || actual.estado === 'error') cargar(slug).catch(() => {})
  }, [slug, enLinea])

  return info ?? { estado: 'cargando', datos: null, error: null }
}

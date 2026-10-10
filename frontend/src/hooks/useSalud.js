// Comprueba GET /api/salud al montar y reintenta cada REINTENTO_SALUD_MS mientras el backend no responda.

import { useEffect } from 'react'
import { observarLatencia, salud } from '../api/cliente'
import { REINTENTO_SALUD_MS } from '../configuracion'
import { CONEXION, useStore } from '../estado/store'

export function useSalud() {
  useEffect(() => {
    const { setConexion, setLatencia } = useStore.getState()
    observarLatencia(setLatencia)
    let cancelado = false
    let temporizador

    async function comprobar() {
      try {
        const { version } = await salud()
        if (!cancelado) setConexion({ conexion: CONEXION.EN_LINEA, version, proximoReintento: null })
      } catch {
        if (cancelado) return
        setConexion({ conexion: CONEXION.DESCONECTADA, proximoReintento: Date.now() + REINTENTO_SALUD_MS })
        temporizador = setTimeout(comprobar, REINTENTO_SALUD_MS)
      }
    }

    comprobar()
    return () => {
      cancelado = true
      clearTimeout(temporizador)
      observarLatencia(() => {})
    }
  }, [])
}

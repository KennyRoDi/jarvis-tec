// Conexión con la API: comprueba GET /api/salud al montar y, mientras esté desconectada (al arrancar o porque
// otra llamada falló), reintenta cada REINTENTO_SALUD_MS.

import { useEffect } from 'react'
import { observarLatencia, salud } from '../api/cliente'
import { REINTENTO_SALUD_MS } from '../configuracion'
import { CONEXION, useStore } from '../estado/store'

async function comprobar() {
  const { setConexion } = useStore.getState()
  try {
    const { version } = await salud()
    setConexion({ conexion: CONEXION.EN_LINEA, version, proximoReintento: null })
  } catch {
    setConexion({ conexion: CONEXION.DESCONECTADA, proximoReintento: Date.now() + REINTENTO_SALUD_MS })
  }
}

export function useSalud() {
  const conexion = useStore((estado) => estado.conexion)
  const proximoReintento = useStore((estado) => estado.proximoReintento)

  useEffect(() => {
    observarLatencia(useStore.getState().setLatencia)
    return () => observarLatencia(() => {})
  }, [])

  useEffect(() => {
    if (conexion === CONEXION.PENDIENTE) {
      comprobar()
      return undefined
    }
    if (conexion !== CONEXION.DESCONECTADA) return undefined
    const espera = Math.max(0, (proximoReintento ?? Date.now()) - Date.now())
    const temporizador = setTimeout(comprobar, espera)
    return () => clearTimeout(temporizador)
  }, [conexion, proximoReintento])
}

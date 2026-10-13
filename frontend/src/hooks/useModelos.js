// Carga GET /api/modelos cada vez que la API queda en línea.

import { useEffect } from 'react'
import { listarModelos, SIN_CONEXION } from '../api/cliente'
import { CONEXION, useStore } from '../estado/store'

export function useModelos() {
  const conexion = useStore((estado) => estado.conexion)

  useEffect(() => {
    if (conexion !== CONEXION.EN_LINEA) return
    const { setModelos, setCargandoModelos } = useStore.getState()
    let cancelado = false
    setCargandoModelos(true)
    listarModelos()
      .then(({ modelos }) => !cancelado && setModelos(modelos))
      .catch((error) => error.codigo === SIN_CONEXION && useStore.getState().marcarDesconectada())
      .finally(() => !cancelado && setCargandoModelos(false))
    return () => {
      cancelado = true
    }
  }, [conexion])
}

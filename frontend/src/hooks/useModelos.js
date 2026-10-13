// Carga GET /api/modelos cada vez que la API queda en línea.

import { useEffect } from 'react'
import { listarModelos } from '../api/cliente'
import { CONEXION, useStore } from '../estado/store'

export function useModelos() {
  const conexion = useStore((s) => s.conexion)

  useEffect(() => {
    if (conexion !== CONEXION.EN_LINEA) return
    const { setModelos, setCargandoModelos } = useStore.getState()
    let cancelado = false
    setCargandoModelos(true)
    listarModelos()
      .then(({ modelos }) => !cancelado && setModelos(modelos))
      .catch(() => {}) // La desconexión la reporta useSalud
      .finally(() => !cancelado && setCargandoModelos(false))
    return () => {
      cancelado = true
    }
  }, [conexion])
}

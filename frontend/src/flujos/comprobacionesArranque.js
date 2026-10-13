// Comprobaciones reales del registro de arranque (SPEC §3), en paralelo y con 3 s como máximo cada una.
// Cada resultado se entrega por `alResultado(clave, valor)` en cuanto llega y además actualiza el store
// (conexión, modelos, permisos), así que la barra superior refleja lo mismo que el registro.

import { listarModelos, salud } from '../api/cliente'
import { REINTENTO_SALUD_MS } from '../configuracion'
import { CONEXION, useStore } from '../estado/store'
import { comprobarPermiso, conLimite } from './medios'

export const LIMITE_COMPROBACION_MS = 3000

const VENCIDA = Symbol('vencida')

async function comprobarSalud() {
  try {
    const respuesta = await conLimite(salud(), LIMITE_COMPROBACION_MS, VENCIDA)
    if (respuesta === VENCIDA) throw new Error('Sin respuesta')
    useStore.getState().setConexion({ conexion: CONEXION.EN_LINEA, version: respuesta.version, proximoReintento: null })
    return { ok: true, version: respuesta.version }
  } catch {
    useStore.getState().setConexion({ conexion: CONEXION.DESCONECTADA, proximoReintento: Date.now() + REINTENTO_SALUD_MS })
    return { ok: false }
  }
}

async function comprobarModelos() {
  try {
    const respuesta = await conLimite(listarModelos(), LIMITE_COMPROBACION_MS, VENCIDA)
    if (respuesta === VENCIDA) throw new Error('Sin respuesta')
    useStore.getState().setModelos(respuesta.modelos)
    return { ok: true, total: respuesta.modelos.length, entrenados: respuesta.modelos.filter((modelo) => modelo.entrenado).length }
  } catch {
    return { ok: false }
  }
}

async function comprobarSensor(tipo, claveStore) {
  const permiso = await comprobarPermiso(tipo, LIMITE_COMPROBACION_MS)
  useStore.setState((estado) => ({ [claveStore]: { ...estado[claveStore], permiso } }))
  return permiso
}

/** Lanza las 4 comprobaciones. Devuelve una promesa que se resuelve cuando todas terminan. */
export function comprobarSistemas(alResultado) {
  const tareas = {
    salud: comprobarSalud(),
    modelos: comprobarModelos(),
    camara: comprobarSensor('video', 'camara'),
    microfono: comprobarSensor('audio', 'microfono'),
  }
  return Promise.all(Object.entries(tareas).map(([clave, tarea]) => tarea.then((valor) => alResultado(clave, valor))))
}

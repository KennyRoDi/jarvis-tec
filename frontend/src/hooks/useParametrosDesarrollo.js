// Solo desarrollo (SPEC §10): aplica ?model=N (selecciona el modelo N) y ?run=1 (lo ejecuta una vez).

import { useEffect, useRef } from 'react'
import { ESTADOS } from '../estado/maquinaNucleo'
import { useStore } from '../estado/store'
import { ejecutarModelo } from '../flujos/ejecutarModelo'
import { leerParametrosDesarrollo } from '../utilidades/desarrollo'
import { numeroModelo } from '../utilidades/formato'

const PARAMETROS = import.meta.env.DEV ? leerParametrosDesarrollo(window.location.search) : {}

export function useParametrosDesarrollo() {
  const modelos = useStore((s) => s.modelos)
  const slug = useStore((s) => s.slugSeleccionado)
  const infoLista = useStore((s) => s.infoModelos[s.slugSeleccionado]?.estado === 'listo')
  const enReposo = useStore((s) => s.nucleo === ESTADOS.REPOSO)
  const hecho = useRef({ seleccion: false, ejecucion: false })

  useEffect(() => {
    if (!PARAMETROS.modelo || hecho.current.seleccion || !modelos.length) return
    hecho.current.seleccion = true
    const buscado = String(PARAMETROS.modelo).padStart(2, '0')
    const modelo = modelos.find((m) => numeroModelo(m.id) === buscado)
    if (modelo) useStore.getState().seleccionarModelo(modelo.slug)
  }, [modelos])

  useEffect(() => {
    if (!PARAMETROS.ejecutar || hecho.current.ejecucion || !infoLista || !enReposo) return
    if (PARAMETROS.modelo && !hecho.current.seleccion) return
    hecho.current.ejecucion = true
    ejecutarModelo(slug)
  }, [slug, infoLista, enReposo])
}

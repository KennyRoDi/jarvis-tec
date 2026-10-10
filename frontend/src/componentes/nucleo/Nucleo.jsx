// Canvas del núcleo animado. Solo monta y desmonta el motor: el motor lee el store y la fuente de nivel en
// cada cuadro con getState(), así que la animación no re-renderiza React.

import { useEffect, useRef } from 'react'
import { leerNivel } from '../../audio/fuenteNivel'
import { leerArranque } from '../../estado/arranque'
import { estadoVisual } from '../../estado/maquinaNucleo'
import { useStore } from '../../estado/store'
import { montarNucleo } from './motorNucleo'
import estilos from './Nucleo.module.css'

const leer = () => ({
  estado: estadoVisual(useStore.getState().nucleo),
  nivel: leerNivel(),
  arranque: leerArranque(),
})

export function Nucleo() {
  const lienzo = useRef(null)
  useEffect(() => montarNucleo(lienzo.current, leer), [])
  return <canvas ref={lienzo} className={estilos.lienzo} aria-hidden="true" data-centro-nucleo />
}

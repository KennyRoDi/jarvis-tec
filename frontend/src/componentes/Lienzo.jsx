// Lienzo fijo de 1280×800 escalado para caber en la ventana, centrado y sin reacomodarse (SPEC, zonas).

import { useEffect, useRef, useState } from 'react'
import estilos from './Lienzo.module.css'

const ANCHO = 1280
const ALTO = 800

export function Lienzo({ children }) {
  const ventana = useRef(null)
  const [escala, setEscala] = useState(1)

  useEffect(() => {
    // ResizeObserver en lugar de `resize`: también detecta cambios del viewport que no disparan el evento.
    const observador = new ResizeObserver(([{ contentRect }]) => {
      setEscala(Math.min(contentRect.width / ANCHO, contentRect.height / ALTO))
    })
    observador.observe(ventana.current)
    return () => observador.disconnect()
  }, [])

  return (
    <div ref={ventana} className={estilos.ventana}>
      <div className={estilos.lienzo} style={{ transform: `scale(${escala})` }}>
        {children}
        <div className={estilos.barrido} aria-hidden="true" />
      </div>
    </div>
  )
}

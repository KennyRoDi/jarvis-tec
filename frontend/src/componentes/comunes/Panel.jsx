// Marco de panel del HUD: borde de 1 px con dos esquinas cortadas y cabecera opcional (SPEC §7, esquinas).

import estilos from './Panel.module.css'

/**
 * @param {'a'|'b'|'c'} corte  a: arriba-izq + abajo-der · b: arriba-der + abajo-izq · c: arriba-izq + arriba-der
 */
export function Panel({ corte = 'a', titulo, meta, className = '', interiorClassName = '', children, ...resto }) {
  return (
    <section className={`${estilos.borde} ${estilos[`corte_${corte}`]} ${className}`} {...resto}>
      <div className={`${estilos.interior} ${interiorClassName}`}>
        {titulo && <CabeceraPanel titulo={titulo} meta={meta} />}
        {children}
      </div>
    </section>
  )
}

export function CabeceraPanel({ titulo, meta }) {
  return (
    <header className={estilos.cabecera}>
      <h2 className={estilos.titulo}>
        <span className={estilos.marcador} aria-hidden="true" />
        {titulo}
      </h2>
      {meta != null && (
        <span className={estilos.meta} title={typeof meta === 'string' ? meta : undefined}>
          {meta}
        </span>
      )}
    </header>
  )
}

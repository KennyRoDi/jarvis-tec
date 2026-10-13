// Un campo del formulario generado: etiqueta (description o nombre), nombre técnico, control según el esquema
// y el error de validación si lo hay.

import ESTILOS from './CampoFormulario.module.css'

const etiquetaOpcion = (opcion) => (opcion === true ? 'Sí' : opcion === false ? 'No' : String(opcion))

export function CampoFormulario({ campo, valor, error, alCambiar }) {
  const id = `campo-${campo.nombre}`

  return (
    <div className={ESTILOS.campo} data-ancho-doble={campo.anchoDoble} data-error={Boolean(error)}>
      <label className={ESTILOS.cabecera} htmlFor={campo.control === 'botones' ? undefined : id}>
        <span className={ESTILOS.etiqueta} title={campo.etiqueta}>
          {campo.etiqueta}
          {campo.obligatorio && <span className={ESTILOS.obligatorio}> *</span>}
        </span>
        <span className={ESTILOS.nombre} title={campo.nombre}>
          {campo.nombre}
        </span>
      </label>
      <Control campo={campo} id={id} valor={valor} alCambiar={alCambiar} />
      {error && <span className={ESTILOS.error}>{error}</span>}
    </div>
  )
}

function Control({ campo, id, valor, alCambiar }) {
  switch (campo.control) {
    case 'botones':
      return (
        <div className={ESTILOS.botones} role="radiogroup" aria-label={campo.etiqueta}>
          {campo.opciones.map((opcion) => (
            <button
              key={String(opcion)}
              type="button"
              role="radio"
              aria-checked={valor === opcion}
              className={ESTILOS.opcion}
              title={etiquetaOpcion(opcion)}
              onClick={() => alCambiar(opcion)}
            >
              {etiquetaOpcion(opcion)}
            </button>
          ))}
        </div>
      )
    case 'selector':
      return (
        <select
          id={id}
          className={ESTILOS.entrada}
          value={campo.opciones.indexOf(valor)}
          onChange={(evento) => alCambiar(campo.opciones[Number(evento.target.value)])}
        >
          {campo.opciones.map((opcion, indice) => (
            <option key={String(opcion)} value={indice}>
              {etiquetaOpcion(opcion)}
            </option>
          ))}
        </select>
      )
    case 'numero':
      return (
        <input
          id={id}
          className={ESTILOS.entrada}
          type="number"
          inputMode="decimal"
          step={campo.tipo === 'entero' ? 1 : 'any'}
          min={campo.minimo}
          max={campo.maximo}
          value={valor ?? ''}
          onChange={(evento) => alCambiar(evento.target.value)}
        />
      )
    case 'fecha':
      return (
        <input id={id} className={ESTILOS.entrada} type="date" value={valor ?? ''} onChange={(evento) => alCambiar(evento.target.value)} />
      )
    default:
      return (
        <input
          id={id}
          className={ESTILOS.entrada}
          type="text"
          minLength={campo.longitudMinima}
          maxLength={campo.longitudMaxima}
          value={valor ?? ''}
          onChange={(evento) => alCambiar(evento.target.value)}
        />
      )
  }
}

// Un campo del formulario generado: etiqueta (description o nombre), nombre técnico, control según el esquema
// y el error de validación si lo hay.

import estilos from './CampoFormulario.module.css'

const etiquetaOpcion = (opcion) => (opcion === true ? 'Sí' : opcion === false ? 'No' : String(opcion))

export function CampoFormulario({ campo, valor, error, alCambiar }) {
  const id = `campo-${campo.nombre}`

  return (
    <div className={estilos.campo} data-ancho-doble={campo.anchoDoble} data-error={Boolean(error)}>
      <label className={estilos.cabecera} htmlFor={campo.control === 'botones' ? undefined : id}>
        <span className={estilos.etiqueta} title={campo.etiqueta}>
          {campo.etiqueta}
          {campo.obligatorio && <span className={estilos.obligatorio}> *</span>}
        </span>
        <span className={estilos.nombre} title={campo.nombre}>
          {campo.nombre}
        </span>
      </label>
      <Control campo={campo} id={id} valor={valor} alCambiar={alCambiar} />
      {error && <span className={estilos.error}>{error}</span>}
    </div>
  )
}

function Control({ campo, id, valor, alCambiar }) {
  switch (campo.control) {
    case 'botones':
      return (
        <div className={estilos.botones} role="radiogroup" aria-label={campo.etiqueta}>
          {campo.opciones.map((opcion) => (
            <button
              key={String(opcion)}
              type="button"
              role="radio"
              aria-checked={valor === opcion}
              className={estilos.opcion}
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
          className={estilos.entrada}
          value={campo.opciones.indexOf(valor)}
          onChange={(e) => alCambiar(campo.opciones[Number(e.target.value)])}
        >
          {campo.opciones.map((opcion, i) => (
            <option key={String(opcion)} value={i}>
              {etiquetaOpcion(opcion)}
            </option>
          ))}
        </select>
      )
    case 'numero':
      return (
        <input
          id={id}
          className={estilos.entrada}
          type="number"
          inputMode="decimal"
          step={campo.tipo === 'entero' ? 1 : 'any'}
          min={campo.minimo}
          max={campo.maximo}
          value={valor ?? ''}
          onChange={(e) => alCambiar(e.target.value)}
        />
      )
    case 'fecha':
      return (
        <input id={id} className={estilos.entrada} type="date" value={valor ?? ''} onChange={(e) => alCambiar(e.target.value)} />
      )
    default:
      return (
        <input
          id={id}
          className={estilos.entrada}
          type="text"
          minLength={campo.longitudMinima}
          maxLength={campo.longitudMaxima}
          value={valor ?? ''}
          onChange={(e) => alCambiar(e.target.value)}
        />
      )
  }
}

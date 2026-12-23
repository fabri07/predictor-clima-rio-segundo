"""Datos del ejercicio: la consulta y las oraciones contra las que se compara."""

# La pregunta del usuario en la búsqueda semántica.
CONSULTA = "¿Cómo publico en producción una aplicación dividida en servicios independientes?"

# Pares (texto, es_trampa). Las trampas comparten palabras pero no el significado.
ORACIONES = [
    ("Cada módulo del sistema se empaqueta en su propio contenedor y se libera por separado.", False),
    ("Kubernetes reemplaza las instancias viejas por las nuevas sin cortar la atención a los usuarios.", False),
    ("El pipeline de CI/CD envía a la nube solo la pieza de software que cambió.", False),
    ("Partimos el monolito en componentes autónomos que se actualizan cada uno a su ritmo.", False),
    ("Lanzamos la versión nueva de la API de pagos a un 5 % del tráfico antes de dársela a todos.", False),
    # Trampa sutil: casi las mismas palabras que la consulta, pero describe lo contrario.
    (
        "Retiramos de producción los servicios independientes y volvimos a publicar "
        "la aplicación como un solo bloque.",
        True,
    ),
    ("El despliegue de las tropas dejó sin servicios a la microrregión.", True),
]

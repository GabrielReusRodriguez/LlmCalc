# 001 - Calculo de configuración óptima en llm hosteada en local.

## Contexto
Cuando hosteamos una llm en local con llama.cpp sobre ubuntu, vemos que hay que configurar parámetros como por ejemplo el tamaño de contexto mínimo, el número de capas en la gpu. Esta aplicación debe sugerir la configuración óptima para la configuración del usuario.

## Alcance
### Qué SÍ incluye
- Consultar en internet los datos del modelo que quiere hostear el usuario. Esto incluye datos como : el número de capas,  el contexto máximo, si es arquitectura mix of experts.
- Calcula el contexto mínimo para la configuración informada por el usuario y la información obtenida del modelo.
- Calcula el número de capas óptimo a cargar en la gpu y la información obtenida del modelo.
- Calcula la estimación de VRAM libre que quedaría dada la VRAM disponible informada por el usuario y la información obtenida del modelo.

### Qué NO incluye



## Requisitos Funcionales
- El usuario ejecuta el programa por consola indicandole por parámetro la cantidad de VRAM  disponible y el modelo llm a utilizar . Espera a que se procese la información y recibe por consola una tabla con la configuración óptima para los parámetros informados. Esto incluye el contexto óptimo  y el número de capas a cargar en la gpu.
- El usuario ejecuta el programa por consola indicando el parámetro --help o -h para obtener la ayuda y como usar la aplicación.
- El usuario ejecuta el programa por consola indicando el parámetro --version o -v para obtener la versión del programa.
- El usuario ejecuta el programa por consola indicando el parámetro --model o -m para indicar el modelo de llm que usará.
- El usuario ejecuta el programa por consola indicando el parámetro --vram  para indicar la cantidad de VRAM ( en Gigabytes ) disponibles
- El usuario ejecuta el programa por consola indicando el parámetro --cache-clean para limpiar la cache.
- El usuario ejecuta el programa por consola indicando el parámetro --no-cache para forzar la búsqueda en internet SIN usar la caché.

## Requisitos Técnicos
- Cuando el programa consulte los datos de un modelo , ha de consultar la api de huggingface para obtener los datos. Puedes  guardar en cache consultas.
- Sólo buscará información sobre las versiones que ofrezcan formato gguf del modelo.
- Se programará en Python 3.
- Se ejecutará desde bash.
- NO habrá interfaz gráfica.
- Tendrá las siguientes carpetas:
    - /src para el código fuente
- Puedes usar librerias que tengan licencia de código libre.
- La api key de huggingface.co para poder conectar estará en la variable de entorno HUGGING_API_KEY

## Criterios de aceptación
- Ninguno por ahora

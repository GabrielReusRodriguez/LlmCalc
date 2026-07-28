# 001 - Calculo de configuración óptima en llm hosteada en local.

## Contexto
Cuando hosteamos una llm en local con llama.cpp sobre ubuntu, vemos que hay que configurar parámetros como por ejemplo el tamaño de contexto mínimo, el número de capas en la gpu. Esta aplicación debe sugerir la configuración óptima para la configuración del usuario.

## Alcance
### Qué SÍ incluye
- Consultar en internet los datos del modelo que quiere hostear el usuario. Esto incluye datos como : el número de capas,  el contexto máximo, si es arquitectura mix of experts.
- Calcula el contexto mínimo para la configuración informada por el usuario y la información obtenida del modelo.
- Calcula el número de capas óptimo a cargar en la gpu y la información obtenida del modelo.
- Calcula la estimación de VRAM libre que quedaría dada la VRAM disponible informada por el usuario y la información obtenida del modelo.
- Genera la documentación del proyecto en formato md en el fichero README.md 

### Qué NO incluye
- NO debes descargar el modelo llm.
- NO debes borrar ningun fichero .env ya existente ya que están incluidos en el .gitignore.
- Interfaz gráfica de usuario.

## Requisitos Funcionales
- El usuario ejecuta el programa por consola indicandole por parámetro la configuración de su máquina y su modelo y calculará la configuración óptima del servidor, capas a cargar a la gpu, tamaño mínimo de contexto. Una vez calculada, mostrará por consola una tabla con la cofiguración para los parámetro informados.
- Los parámetros que podrá recibir el programa serán los siguientes:
    - --help o -h para obtener la ayuda y como usar la aplicación.
    - --version o -v para obtener la versión del programa.
    - --model o -m para indicar el modelo de llm que usará. Obligatorio
    - --vram  para indicar la cantidad de VRAM ( en Gigabytes ) disponibles. Obligatorio
    - --cache-clean para limpiar la cache. Opcional
    - --no-cache para forzar la búsqueda en internet SIN usar la caché. Opcional
    - --q-context para indicarle la quantización del contexto. Opcional
    - --q-model para indicarle la quantización del modelo. Opcional
    - --margin-vram para indicarle el % de vram que debe dejar libre para permitir al contexto crecer. Opcional, por defecto es un 5%.
- Para el cálculo , deja siempre un margen  de VRAM libre.

## Requisitos Técnicos
- Cuando el programa consulte los datos de un modelo , ha de consultar la api de huggingface para obtener los datos. Puedes  guardar en cache consultas.
- Sólo buscará información sobre las versiones que ofrezcan formato gguf del modelo.
- Se programará en Python 3.
- Se ejecutará desde bash.
- NO habrá interfaz gráfica.
- Puedes usar librerias que tengan licencia de código libre.
- Puedes usar la url: https://huggingface.co/api/models/<usuario>/<modelo> para obtener los metadatos del modelo.
    - Este endpoint utiliza autenticación con Bearer  al que hay que pasar la api key de huggingface
- La api key de huggingface.co para poder conectar estará en la variable de entorno HUGGING_API_KEY


## Estructura de carpetas
- Tendrá las siguientes carpetas:
    - /src para el código fuente
    - /.llmcalc-cache para guardar los ficheros de cache.


## Definicion de datos
- El endpoint https://huggingface.co/api/models/<usuario>/<modelo>:  responde con el siguiente ejemplo de json:
```json
{
    "_id": "65778ac662d3ac1817cc9201",
    "id": "TheBloke/Mistral-7B-Instruct-v0.2-GGUF",
    "private": false,
    "pipeline_tag": "text-generation",
    "library_name": "transformers",
    "tags": [
        "transformers",
        "gguf",
        "mistral",
        "finetuned",
        "text-generation",
        "arxiv:2310.06825",
        "base_model:mistralai/Mistral-7B-Instruct-v0.2",
        "base_model:quantized:mistralai/Mistral-7B-Instruct-v0.2",
        "license:apache-2.0",
        "region:us",
        "conversational"
    ],
    "downloads": 163257,
    "likes": 504,
    "modelId": "TheBloke/Mistral-7B-Instruct-v0.2-GGUF",
    "author": "TheBloke",
    "sha": "3a6fbf4a41a1d52e415a4958cde6856d34b2db93",
    "lastModified": "2023-12-11T22:23:10.000Z",
    "gated": false,
    "disabled": false,
    "widgetData": [
        {
            "text": "Hi, what can you help me with?"
        },
        {
            "text": "What is 84 * 3 / 2?"
        },
        {
            "text": "Tell me an interesting fact about the universe!"
        },
        {
            "text": "Explain quantum computing in simple terms."
        }
    ],
    "model-index": null,
    "config": {
        "model_type": "mistral"
    },
    "cardData": {
        "base_model": "mistralai/Mistral-7B-Instruct-v0.2",
        "inference": false,
        "license": "apache-2.0",
        "model_creator": "Mistral AI_",
        "model_name": "Mistral 7B Instruct v0.2",
        "model_type": "mistral",
        "pipeline_tag": "text-generation",
        "prompt_template": "<s>[INST] {prompt} [/INST]\n",
        "quantized_by": "TheBloke",
        "tags": [
            "finetuned"
        ]
    },
    "transformersInfo": {
        "auto_model": "AutoModel"
    },
    "gguf": {
        "total": 7241732096,
        "architecture": "llama",
        "context_length": 32768,
        "chat_template": "{{ bos_token }}{% for message in messages %}{% if (message['role'] == 'user') != (loop.index0 % 2 == 0) %}{{ raise_exception('Conversation roles must alternate user/assistant/user/assistant/...') }}{% endif %}{% if message['role'] == 'user' %}{{ '[INST] ' + message['content'] + ' [/INST]' }}{% elif message['role'] == 'assistant' %}{{ message['content'] + eos_token}}{% else %}{{ raise_exception('Only user and assistant roles are supported!') }}{% endif %}{% endfor %}",
        "bos_token": "<s>",
        "eos_token": "</s>",
        "totalFileSize": 3083098400
    },
    "siblings": [
        {
            "rfilename": ".gitattributes"
        },
        {
            "rfilename": "README.md"
        },
        {
            "rfilename": "config.json"
        },
        {
            "rfilename": "mistral-7b-instruct-v0.2.Q2_K.gguf"
        },
        {
            "rfilename": "mistral-7b-instruct-v0.2.Q3_K_L.gguf"
        },
        {
            "rfilename": "mistral-7b-instruct-v0.2.Q3_K_M.gguf"
        },
        {
            "rfilename": "mistral-7b-instruct-v0.2.Q3_K_S.gguf"
        },
        {
            "rfilename": "mistral-7b-instruct-v0.2.Q4_0.gguf"
        },
        {
            "rfilename": "mistral-7b-instruct-v0.2.Q4_K_M.gguf"
        },
        {
            "rfilename": "mistral-7b-instruct-v0.2.Q4_K_S.gguf"
        },
        {
            "rfilename": "mistral-7b-instruct-v0.2.Q5_0.gguf"
        },
        {
            "rfilename": "mistral-7b-instruct-v0.2.Q5_K_M.gguf"
        },
        {
            "rfilename": "mistral-7b-instruct-v0.2.Q5_K_S.gguf"
        },
        {
            "rfilename": "mistral-7b-instruct-v0.2.Q6_K.gguf"
        },
        {
            "rfilename": "mistral-7b-instruct-v0.2.Q8_0.gguf"
        }
    ],
    "spaces": [
        "captain-awesome/Chat_with_any_website",
        "Zenne/chatbot_for_files_langchain",
        "elexoriaaa/truethinktest2",
        "yashar0079/yashar-fitness-coach",
        "fdbw/fzd9"
    ],
    "createdAt": "2023-12-11T22:18:46.000Z",
    "usedStorage": 54971174272
}
```

## Criterios de aceptación
[✅] El programa descarga los datos del modelo y hace un cálculo dela configuración.

# LlmCalc - Calculadora de Configuración Óptima para LLM

## Descripción

LlmCalc es una herramienta de línea de comandos que calcula la configuración óptima para hostear modelos de lenguaje grande (LLM) localmente, basada en la VRAM disponible y las características del modelo.

## Características

- Obtiene información del modelo desde Hugging Face API
- Calcula el contexto óptimo para el modelo
- Determina el número óptimo de capas a cargar en GPU
- Estima la VRAM libre después de cargar el modelo
- Soporte para diferentes arquitecturas incluyendo Mix of Experts

## Requisitos

- Python 3.7+
- Conexión a Internet para consultar la API de Hugging Face
- Variable de entorno `HUGGING_API_KEY` con tu API key de Hugging Face

## Instalación

```bash
# Clona el repositorio
git clone https://github.com/tu-usuario/LlmCalc.git
cd LlmCalc

# Crea un entorno virtual (recomendado)
python3 -m venv venv
source venv/bin/activate  # Linux/Mac
# venv\Scripts\activate  # Windows

# Instala dependencias
pip install -r requirements.txt
```

## Uso

```bash
# Ejemplo básico
python src/main.py --model mistral-7b --vram 16

# Con opciones cortas
python src/main.py -m llama-2-7b -v 8

# Para ver ayuda
python src/main.py --help

# Para ver versión
python src/main.py --version
```

## Configuración

Crea un archivo `.env` en el directorio raíz con tu API key:

```
HUGGING_API_KEY=tu_api_key_aqui
```

## Ejemplo de salida

```
============================================================
CONFIGURACIÓN ÓPTIMA PARA MODELO LLM
============================================================
Modelo:                 mistral-7b
Arquitectura:           mistralai/Mistral-7B-v0.1
Mix of Experts:         No
Contexto óptimo:        4096 tokens
Capas totales:          32
Capas en GPU:           16
VRAM libre estimada:    8.0 GB
============================================================
```

## Limitaciones

- Actualmente solo soporta Hugging Face como fuente de información del modelo
- Los cálculos de VRAM son estimaciones y pueden variar según la implementación específica
- Se requiere conexión a Internet para obtener información del modelo

## Licencia

MIT License - ver archivo LICENSE para detalles.
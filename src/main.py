#!/usr/bin/env python3
"""
LlmCalc - Calculadora de Configuración Óptima para LLM

Este script calcula la configuración óptima para hostear modelos de lenguaje 
grande (LLM) localmente, basada en la VRAM disponible y las características 
del modelo.
"""

import argparse
import os
import sys
import json
import requests
from pathlib import Path
from typing import Dict, Any, Optional

# Constantes
CACHE_DIR = Path(".llm-cache")
HUGGINGFACE_API_URL = "https://huggingface.co/api/models/{model}"


def get_huggingface_api_key() -> str:
    """Obtiene la API key de Hugging Face desde las variables de entorno."""
    api_key = os.getenv("HUGGING_API_KEY")
    if not api_key:
        raise ValueError(
            "La variable de entorno HUGGING_API_KEY no está configurada. "
            "Por favor, configúrela con tu API key de Hugging Face."
        )
    return api_key


def get_cache_path(model: str) -> Path:
    """Obtiene la ruta del archivo de caché para un modelo específico."""
    # Normalizar el nombre del modelo para el nombre del archivo
    safe_model_name = "".join(c if c.isalnum() or c in ("-", "_") else "_" for c in model)
    return CACHE_DIR / f"{safe_model_name}.json"


def load_from_cache(model: str) -> Optional[Dict[str, Any]]:
    """Carga los datos del modelo desde la caché si existen."""
    cache_path = get_cache_path(model)
    
    if not cache_path.exists():
        return None
    
    try:
        with open(cache_path, "r", encoding="utf-8") as f:
            return json.load(f)
    except (json.JSONDecodeError, IOError):
        return None


def save_to_cache(model: str, data: Dict[str, Any]) -> None:
    """Guarda los datos del modelo en la caché."""
    cache_path = get_cache_path(model)
    
    # Crear directorio de caché si no existe
    CACHE_DIR.mkdir(exist_ok=True)
    
    try:
        with open(cache_path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
    except IOError as e:
        print(f"Advertencia: No se pudo guardar en caché: {e}")


def fetch_model_data(model: str, use_cache: bool = True) -> Dict[str, Any]:
    """Obtiene los datos del modelo desde la API de Hugging Face o desde caché."""
    # Intentar cargar desde caché si está habilitado
    if use_cache:
        cached_data = load_from_cache(model)
        if cached_data:
            return cached_data
    
    # Si no está en caché o no se debe usar caché, consultar la API
    try:
        api_key = get_huggingface_api_key()
        headers = {
            "Authorization": f"Bearer {api_key}"
        }
        
        # Construir URL - buscar modelos que contengan "GGUF" en el nombre
        # La API de Hugging Face no tiene un filtro directo para GGUF, 
        # por lo que buscaremos modelos que probablemente tengan GGUF
        url = HUGGINGFACE_API_URL.format(model=model)
        
        response = requests.get(url, headers=headers, timeout=30)
        response.raise_for_status()
        
        model_data = response.json()
        
        # Guardar en caché para uso futuro
        if use_cache:
            save_to_cache(model, model_data)
        
        return model_data
        
    except requests.exceptions.RequestException as e:
        raise Exception(f"Error al consultar la API de Hugging Face: {e}")


def clean_cache() -> None:
    """Limpia todos los archivos de caché."""
    try:
        if CACHE_DIR.exists():
            for cache_file in CACHE_DIR.glob("*.json"):
                cache_file.unlink()
            print(f"Caché limpiada. Se eliminaron {len(list(CACHE_DIR.glob('*.json')))} archivos.")
        else:
            print("No hay archivos de caché para limpiar.")
    except Exception as e:
        print(f"Error al limpiar la caché: {e}")


def calculate_optimal_configuration(model_data: Dict[str, Any], vram_gb: float, q_context: Optional[str] = None, q_model: Optional[str] = None, margin_vram: float = 15.0) -> Dict[str, Any]:
    """Calcula la configuración óptima basada en los datos del modelo y la VRAM disponible."""
    # Extraer información relevante del modelo
    gguf_info = model_data.get("gguf", {})
    config = model_data.get("config", {})
    
    # Obtener valores con valores por defecto
    context_length = gguf_info.get("context_length", 4096)  # Valor por defecto común
    total_layers = config.get("num_hidden_layers", 32)  # Valor por defecto común
    model_type = config.get("model_type", "unknown")
    total_file_size = gguf_info.get("totalFileSize", 0)  # Tamaño total del modelo en bytes
    
    # Convertir VRAM de GB a bytes
    vram_bytes = vram_gb * 1024 * 1024 * 1024
    
    # Aplicar margen de VRAM (15% por defecto)
    margin_factor = 1 - (margin_vram / 100)
    available_vram_bytes = vram_bytes * margin_factor
    
    # Calcular contexto óptimo (50% del contexto máximo)
    optimal_context = min(int(context_length * 0.5), context_length)
    
    # Calcular capas óptimas en GPU basado en VRAM disponible y tamaño del modelo
    # Estimación más precisa: considerar el tamaño total del modelo
    if total_file_size > 0:
        # Si tenemos información del tamaño del modelo, usar eso para el cálculo
        bytes_per_layer = total_file_size / total_layers if total_layers > 0 else 1
        max_layers_by_vram = int(available_vram_bytes / bytes_per_layer)
        optimal_layers = min(max_layers_by_vram, total_layers)
    else:
        # Si no tenemos información del tamaño, usar regla empírica
        layers_per_gb = 2  # Regla empírica: aproximadamente 2 capas por GB de VRAM
        optimal_layers = min(int((available_vram_bytes / (1024 * 1024 * 1024)) * layers_per_gb), total_layers)
    
    # Estimar VRAM libre
    if total_file_size > 0 and optimal_layers > 0:
        bytes_per_layer = total_file_size / total_layers
        used_vram_bytes = optimal_layers * bytes_per_layer
        free_vram_gb = (vram_bytes - used_vram_bytes) / (1024 * 1024 * 1024)
    else:
        # Estimación simplificada si no tenemos datos precisos
        used_vram_gb = optimal_layers * 1.0  # 1GB por capa (estimación)
        free_vram_gb = vram_gb - used_vram_gb
    
    # Determinar si es Mix of Experts
    is_moe = "mixtral" in model_type.lower() or any(
        "expert" in tag.lower() for tag in model_data.get("tags", [])
    )
    
    return {
        "model": model_data.get("id", "desconocido"),
        "architecture": model_type,
        "is_mix_of_experts": is_moe,
        "optimal_context": optimal_context,
        "total_layers": total_layers,
        "optimal_layers": optimal_layers,
        "free_vram_gb": max(0, free_vram_gb),  # No puede ser negativo
        "margin_vram_percent": margin_vram,
        "quantization_context": q_context or "N/A",
        "quantization_model": q_model or "N/A"
    }


def print_configuration(config: Dict[str, Any]) -> None:
    """Muestra la configuración óptima en un formato legible."""
    print("=" * 60)
    print("CONFIGURACIÓN ÓPTIMA PARA MODELO LLM")
    print("=" * 60)
    print(f"Modelo:                 {config['model']}")
    print(f"Arquitectura:           {config['architecture']}")
    print(f"Mix of Experts:         {'Sí' if config['is_mix_of_experts'] else 'No'}")
    print(f"Contexto óptimo:        {config['optimal_context']} tokens")
    print(f"Capas totales:          {config['total_layers']}")
    print(f"Capas en GPU:           {config['optimal_layers']}")
    print(f"VRAM libre estimada:    {config['free_vram_gb']:.1f} GB")
    print(f"Margen VRAM:           {config['margin_vram_percent']}%")
    print(f"Quant. contexto:       {config['quantization_context']}")
    print(f"Quant. modelo:         {config['quantization_model']}")
    print("=" * 60)


def main() -> None:
    """Función principal que maneja la lógica del programa."""
    parser = argparse.ArgumentParser(
        description="LlmCalc - Calculadora de Configuración Óptima para LLM",
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    
    parser.add_argument(
        "--model", "-m",
        help="Nombre del modelo LLM a utilizar (ej: mistral-7b)"
    )
    
    parser.add_argument(
        "--vram", "-v",
        type=float,
        help="Cantidad de VRAM disponible en GB"
    )
    
    parser.add_argument(
        "--no-cache",
        action="store_true",
        help="Forzar búsqueda en internet sin usar caché"
    )
    
    parser.add_argument(
        "--cache-clean",
        action="store_true",
        help="Limpiar la caché de modelos"
    )
    
    parser.add_argument(
        "--q-context",
        help="Quantización del contexto (ej: Q4_K_M)"
    )
    
    parser.add_argument(
        "--q-model",
        help="Quantización del modelo (ej: Q4_0)"
    )
    
    parser.add_argument(
        "--margin-vram",
        type=float,
        default=15.0,
        help="Porcentaje de VRAM a dejar libre (default: 15%%)"
    )
    
    parser.add_argument(
        "--version",
        action="version",
        version="%(prog)s 1.0.0",
        help="Mostrar versión del programa"
    )
    
    args = parser.parse_args()
    
    # Si se solicita limpiar caché, no requerimos los otros argumentos
    if args.cache_clean:
        clean_cache()
        return
    
    # Validar que se proporcionaron modelo y VRAM cuando no es cache-clean
    if not args.model or args.vram is None:
        parser.print_help()
        sys.exit(1)
    
    # Validar VRAM
    if args.vram <= 0:
        print("Error: La VRAM debe ser un valor positivo.")
        sys.exit(1)
    
    try:
        # Obtener datos del modelo
        use_cache = not args.no_cache
        model_data = fetch_model_data(args.model, use_cache)
        
        # Calcular configuración óptima
        config = calculate_optimal_configuration(
            model_data, 
            args.vram,
            args.q_context,
            args.q_model,
            args.margin_vram
        )
        
        # Mostrar resultados
        print_configuration(config)
        
    except Exception as e:
        print(f"Error: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
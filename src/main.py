#!/usr/bin/env python3
"""
LlmCalc - Calculadora de configuración óptima para modelos LLM locales

Este script calcula la configuración óptima para hostear un modelo LLM localmente
basado en la VRAM disponible y la información del modelo.
"""

import argparse
import os
import sys
import requests
import json
import hashlib
from typing import Optional, Dict, Any


class ModelInfo:
    """Clase para almacenar información del modelo"""
    def __init__(self):
        self.name: str = ""
        self.max_context: int = 0
        self.layers: int = 0
        self.architecture: str = ""
        self.is_moe: bool = False
        self.vram_per_layer: float = 0.0
        self.base_vram: float = 0.0


class LlmCalculator:
    """Clase principal para cálculos de configuración LLM"""
    
    def __init__(self):
        self.api_key: Optional[str] = os.getenv("HUGGING_API_KEY")
        self.base_url: str = "https://huggingface.co/api/models/"
        self.cache_dir: str = ".llmcalc_cache"
        self._ensure_cache_dir()
    
    def _ensure_cache_dir(self):
        """Asegura que el directorio de caché exista"""
        if not os.path.exists(self.cache_dir):
            os.makedirs(self.cache_dir, exist_ok=True)
        
    def get_model_info(self, model_name: str, use_cache: bool = True) -> Optional[ModelInfo]:
        """Obtiene información del modelo desde Hugging Face API o caché"""
        # Primero verificamos si tenemos información en caché
        if use_cache:
            cache_result = self._get_cached_model_info(model_name)
            if cache_result:
                return cache_result
        
        model_info = ModelInfo()
        model_info.name = model_name
        
        # Intentamos obtener información de la API o usamos valores por defecto inteligentes
        try:
            # Primero intentamos con algunos modelos populares conocidos
            popular_models = self._try_popular_models(model_name)
            if popular_models:
                model_info = popular_models
                if use_cache:
                    self._cache_model_info(model_info)
                return model_info
            
            # Si no es un modelo popular, intentamos con la API
            api_result = self._try_huggingface_api(model_name)
            if api_result:
                if use_cache:
                    self._cache_model_info(api_result)
                return api_result
            
            # Si todo falla, usamos valores por defecto
            default_info = self._get_default_model_info(model_info)
            if use_cache:
                self._cache_model_info(default_info)
            return default_info
            
        except Exception as e:
            print(f"Advertencia: Error al obtener información del modelo: {e}")
            default_info = self._get_default_model_info(model_info)
            if use_cache:
                self._cache_model_info(default_info)
            return default_info
    
    def _get_cached_model_info(self, model_name: str) -> Optional[ModelInfo]:
        """Obtiene información del modelo desde la caché local"""
        cache_file = self._get_cache_file_path(model_name)
        if os.path.exists(cache_file):
            try:
                with open(cache_file, 'r') as f:
                    cached_data = json.load(f)
                    model_info = ModelInfo()
                    model_info.__dict__.update(cached_data)
                    return model_info
            except (json.JSONDecodeError, IOError):
                pass
        return None
    
    def _cache_model_info(self, model_info: ModelInfo):
        """Guarda información del modelo en caché"""
        cache_file = self._get_cache_file_path(model_info.name)
        try:
            with open(cache_file, 'w') as f:
                json.dump(model_info.__dict__, f, indent=2)
        except IOError:
            pass  # Silenciamos errores de caché
    
    def _get_cache_file_path(self, model_name: str) -> str:
        """Obtiene la ruta del archivo de caché para un modelo"""
        # Crear un hash del nombre del modelo para el nombre del archivo
        model_hash = hashlib.md5(model_name.encode('utf-8')).hexdigest()
        return os.path.join(self.cache_dir, f"{model_hash}.json")
    
    def _try_popular_models(self, model_name: str) -> Optional[ModelInfo]:
        """Intenta identificar modelos populares y devolver información conocida"""
        model_info = ModelInfo()
        model_info.name = model_name
        model_lower = model_name.lower()
        
        # Base de datos de modelos populares con información conocida
        popular_models_db = {
            # Mistral models
            "mistral-7b": {
                "architecture": "mistralai/Mistral-7B-v0.1",
                "layers": 32,
                "max_context": 32768,
                "vram_per_layer": 0.15,
                "base_vram": 1.5,
                "is_moe": False
            },
            "mistral-7b-instruct": {
                "architecture": "mistralai/Mistral-7B-Instruct-v0.1",
                "layers": 32,
                "max_context": 32768,
                "vram_per_layer": 0.15,
                "base_vram": 1.5,
                "is_moe": False
            },
            # Mixtral models
            "mixtral-8x7b": {
                "architecture": "mistralai/Mixtral-8x7B-v0.1",
                "layers": 32,
                "max_context": 32768,
                "vram_per_layer": 0.2,
                "base_vram": 2.0,
                "is_moe": True
            },
            "mixtral-8x22b": {
                "architecture": "mistralai/Mixtral-8x22B-v0.1",
                "layers": 48,
                "max_context": 65536,
                "vram_per_layer": 0.3,
                "base_vram": 3.0,
                "is_moe": True
            },
            # Llama models
            "llama-2-7b": {
                "architecture": "meta-llama/Llama-2-7b-hf",
                "layers": 32,
                "max_context": 4096,
                "vram_per_layer": 0.14,
                "base_vram": 1.4,
                "is_moe": False
            },
            "llama-2-13b": {
                "architecture": "meta-llama/Llama-2-13b-hf",
                "layers": 40,
                "max_context": 4096,
                "vram_per_layer": 0.24,
                "base_vram": 2.4,
                "is_moe": False
            },
            "llama-2-70b": {
                "architecture": "meta-llama/Llama-2-70b-hf",
                "layers": 80,
                "max_context": 4096,
                "vram_per_layer": 0.55,
                "base_vram": 5.5,
                "is_moe": False
            },
            # Otros modelos comunes
            "gemma-7b": {
                "architecture": "google/gemma-7b",
                "layers": 28,
                "max_context": 8192,
                "vram_per_layer": 0.13,
                "base_vram": 1.3,
                "is_moe": False
            }
        }
        
        # Buscamos coincidencias
        for known_model, info in popular_models_db.items():
            if known_model in model_lower:
                model_info.architecture = info["architecture"]
                model_info.layers = info["layers"]
                model_info.max_context = info["max_context"]
                model_info.vram_per_layer = info["vram_per_layer"]
                model_info.base_vram = info["base_vram"]
                model_info.is_moe = info["is_moe"]
                return model_info
        
        return None
    
    def _try_huggingface_api(self, model_name: str) -> Optional[ModelInfo]:
        """Intenta obtener información de la API de Hugging Face"""
        model_info = ModelInfo()
        model_info.name = model_name
        
        try:
            # Intentamos con algunos namespaces comunes si no hay "/" en el nombre
            models_to_try = [model_name]
            if "/" not in model_name:
                namespaces = ["mistralai", "meta-llama", "google", "facebook", "microsoft", "tiiuae"]
                models_to_try.extend([f"{namespace}/{model_name}" for namespace in namespaces])
            
            for try_model in models_to_try:
                api_url = f"https://huggingface.co/api/models/{try_model}"
                
                # Primero intentamos sin autenticación
                response = requests.get(api_url, timeout=5)
                
                if response.status_code == 200:
                    model_data = response.json()
                    return self._parse_model_data(model_info, model_data, try_model)
                elif response.status_code == 401 and self.api_key:
                    # Si requiere autenticación y tenemos API key, intentamos con autenticación
                    headers = {"Authorization": f"Bearer {self.api_key}"}
                    response = requests.get(api_url, headers=headers, timeout=5)
                    if response.status_code == 200:
                        model_data = response.json()
                        return self._parse_model_data(model_info, model_data, try_model)
                elif response.status_code == 404:
                    continue  # Intentamos con el siguiente modelo
                else:
                    break  # Otros errores, salimos del loop
        
        except requests.RequestException:
            pass  # Silenciamos errores de red
        
        return None
    
    def _parse_model_data(self, model_info: ModelInfo, model_data: Dict[str, Any], full_model_name: str) -> ModelInfo:
        """Analiza los datos del modelo de la API de Hugging Face"""
        model_info.name = full_model_name
        model_info.architecture = model_data.get("id", full_model_name)
        
        # Detectamos si es Mix of Experts
        model_info.is_moe = any(keyword in model_info.architecture.lower() 
                              for keyword in ["mixtral", "mixofexperts", "moe"])
        
        # Intentamos obtener información de configuración
        try:
            config_url = f"https://huggingface.co/{model_info.architecture}/resolve/main/config.json"
            config_response = requests.get(config_url, timeout=5)
            
            if config_response.status_code == 200:
                config_data = config_response.json()
                model_info.max_context = config_data.get("max_position_embeddings", 4096)
                model_info.layers = config_data.get("num_hidden_layers", 
                                                  config_data.get("n_layer", 32))
                
                # Estimamos VRAM basada en parámetros del modelo
                hidden_size = config_data.get("hidden_size", 
                                          config_data.get("d_model", 4096))
                param_size_per_layer = (hidden_size * hidden_size * 4) / (1024 ** 3)
                model_info.vram_per_layer = max(0.05, param_size_per_layer * 1.5)
                model_info.base_vram = max(1.0, model_info.vram_per_layer * 5)
        
        except (requests.RequestException, json.JSONDecodeError, KeyError):
            # Si no podemos obtener la configuración, usamos valores por defecto
            self._set_default_values(model_info)
        
        return model_info
    
    def _get_default_model_info(self, model_info: ModelInfo) -> ModelInfo:
        """Establece valores por defecto cuando no se puede obtener información de la API"""
        self._set_default_values(model_info)
        return model_info
    
    def _set_default_values(self, model_info: ModelInfo):
        """Establece valores por defecto basados en el nombre del modelo"""
        # Valores por defecto basados en patrones comunes en nombres de modelos
        if "7b" in model_info.name.lower():
            model_info.layers = 32
            model_info.vram_per_layer = 0.15
            model_info.base_vram = 1.5
        elif "13b" in model_info.name.lower():
            model_info.layers = 40
            model_info.vram_per_layer = 0.25
            model_info.base_vram = 2.5
        elif "30b" in model_info.name.lower() or "34b" in model_info.name.lower():
            model_info.layers = 60
            model_info.vram_per_layer = 0.4
            model_info.base_vram = 4.0
        elif "70b" in model_info.name.lower():
            model_info.layers = 80
            model_info.vram_per_layer = 0.6
            model_info.base_vram = 6.0
        else:
            # Valores genéricos
            model_info.layers = 32
            model_info.vram_per_layer = 0.1
            model_info.base_vram = 1.0
        
        # Contexto máximo típico
        model_info.max_context = 4096
        
        # Detectamos MoE en el nombre
        model_info.is_moe = any(keyword in model_info.name.lower() 
                              for keyword in ["mixtral", "mixofexperts", "moe"])
    
    def calculate_optimal_config(self, model_info: ModelInfo, available_vram_gb: float) -> Dict[str, Any]:
        """Calcula la configuración óptima basada en la VRAM disponible"""
        if available_vram_gb <= 0:
            return {"error": "VRAM disponible debe ser mayor que 0"}
        
        # Convertimos VRAM disponible a MB para cálculos más precisos
        available_vram_mb = available_vram_gb * 1024
        
        # VRAM base requerida por el modelo
        base_vram_mb = model_info.base_vram * 1024
        
        if available_vram_mb < base_vram_mb:
            return {
                "error": f"VRAM insuficiente. Se requieren al menos {model_info.base_vram}GB"
            }
        
        # VRAM disponible para capas después de la base
        vram_for_layers_mb = available_vram_mb - base_vram_mb
        
        # Calculamos el número óptimo de capas que podemos cargar en GPU
        max_layers_on_gpu = min(
            model_info.layers,
            int(vram_for_layers_mb // (model_info.vram_per_layer * 1024))
        )
        
        # Aseguramos que al menos algunas capas se carguen en GPU
        max_layers_on_gpu = max(1, max_layers_on_gpu)
        
        # Calculamos contexto óptimo (relacionado con VRAM disponible)
        # Esto es una estimación - el contexto real depende de muchos factores
        optimal_context = min(
            model_info.max_context,
            int((available_vram_mb / 1024) * 1000)  # Aprox 1000 tokens por GB
        )
        
        # VRAM estimada después de cargar el modelo
        used_vram_mb = base_vram_mb + (max_layers_on_gpu * model_info.vram_per_layer * 1024)
        free_vram_mb = available_vram_mb - used_vram_mb
        free_vram_gb = free_vram_mb / 1024
        
        return {
            "model": model_info.name,
            "optimal_context": optimal_context,
            "layers_on_gpu": max_layers_on_gpu,
            "total_layers": model_info.layers,
            "estimated_free_vram_gb": round(free_vram_gb, 2),
            "architecture": model_info.architecture,
            "is_moe": model_info.is_moe
        }
    
    def print_results(self, results: Dict[str, Any]):
        """Imprime los resultados en formato de tabla"""
        if "error" in results:
            print(f"Error: {results['error']}")
            return
        
        print("\n" + "="*60)
        print("CONFIGURACIÓN ÓPTIMA PARA MODELO LLM")
        print("="*60)
        print(f"Modelo:                 {results['model']}")
        print(f"Arquitectura:           {results['architecture']}")
        print(f"Mix of Experts:         {'Sí' if results['is_moe'] else 'No'}")
        print(f"Contexto óptimo:        {results['optimal_context']} tokens")
        print(f"Capas totales:          {results['total_layers']}")
        print(f"Capas en GPU:           {results['layers_on_gpu']}")
        print(f"VRAM libre estimada:    {results['estimated_free_vram_gb']} GB")
        print("="*60 + "\n")
    
    def clear_cache(self):
        """Limpia la caché de modelos"""
        try:
            if os.path.exists(self.cache_dir):
                for cache_file in os.listdir(self.cache_dir):
                    if cache_file.endswith('.json'):
                        os.remove(os.path.join(self.cache_dir, cache_file))
                print("Caché limpiada correctamente")
        except Exception as e:
            print(f"Error al limpiar caché: {e}")


def main():
    """Función principal"""
    parser = argparse.ArgumentParser(
        description="LlmCalc - Calculadora de configuración óptima para modelos LLM locales",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Ejemplos:
  llmcalc --model mistral-7b --vram 16
  llmcalc -m llama-2-7b -v 8
        """
    )
    
    parser.add_argument(
        "--model", "-m",
        help="Nombre del modelo LLM (ej: mistral-7b, llama-2-7b)"
    )
    
    parser.add_argument(
        "--vram", "-v",
        type=float,
        help="Cantidad de VRAM disponible en GB (ej: 8, 16, 24)"
    )
    
    parser.add_argument(
        "--version",
        action="version",
        version="LlmCalc 1.0.0",
        help="Muestra la versión del programa"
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
    
    # Hacer --model y --vram opcionales para permitir --cache-clean sin ellos
    parser.set_defaults(model=None, vram=None)
    
    args = parser.parse_args()
    
    # Si se solicita limpiar caché
    if args.cache_clean:
        calculator = LlmCalculator()
        calculator.clear_cache()
        sys.exit(0)
    
    # Validamos VRAM (solo si no estamos limpiando caché)
    if hasattr(args, 'vram') and args.vram is not None and args.vram <= 0:
        print("Error: La VRAM debe ser un valor positivo")
        sys.exit(1)
    
    # Si no se solicita limpiar caché, procesamos el cálculo
    if not args.cache_clean:
        # Validamos que se proporcionaron los argumentos requeridos
        if args.model is None or args.vram is None:
            parser.print_help()
            sys.exit(1)
        
        # Creamos calculadora y obtenemos información del modelo
        calculator = LlmCalculator()
        model_info = calculator.get_model_info(args.model, not args.no_cache)
        
        if not model_info:
            print("Error: No se pudo obtener información del modelo")
            sys.exit(1)
        
        # Calculamos configuración óptima
        results = calculator.calculate_optimal_config(model_info, args.vram)
        
        # Mostramos resultados
        calculator.print_results(results)


if __name__ == "__main__":
    main()
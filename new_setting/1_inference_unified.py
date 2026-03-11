#!/usr/bin/env python3
import os
import sys
import argparse
import json
import time
import re
from pathlib import Path
from datetime import datetime
from openai import OpenAI

# ============================================================================
# CONFIGURATION
# ============================================================================

client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=os.environ.get("OPENROUTER_API_KEY")
)

# ============================================================================
# HELPER FUNCTIONS
# ============================================================================

def get_empty_full_structure(sentence, lang):
    """Devuelve la estructura vacía."""
    return {
        "sentence": sentence,
        "language": lang,
        "figure": "",
        "ground": "",
        "spatial_predicate": {
            "text": "",
            "type": ""
        },
        "spatial_markers": [],
        "dynamicity": "",
        "stasis": {
            "configuration": "",
            "projective": {
                "type": "",
                "value": ""
            }
        }
    }

def extract_json_from_output(text):
    """Intenta extraer JSON válido limpiando markdown y tags."""
    if not text: return None
    
    # 1. Limpiar tags de razonamiento
    if "</think>" in text:
        text = text.split("</think>")[-1]
    
    # 2. Extraer bloque markdown
    match = re.search(r"```(?:json)?\s*(.*?)\s*```", text, re.DOTALL)
    if match:
        text = match.group(1)
    
    text = text.strip()
    
    # 3. Intentar parseo directo
    try:
        return json.loads(text)
    except:
        pass

    # 4. Intentos de reparación
    if text.startswith("{") and not text.endswith("}"):
        try: return json.loads(text + "}")
        except: pass
            
    try:
        text_fixed = re.sub(r",\s*([}\]])", r"\1", text)
        return json.loads(text_fixed)
    except:
        pass

    return None

def validate_full_structure(data):
    """Verifica keys principales."""
    required_keys = [
        "sentence", "language", "figure", "ground", 
        "spatial_predicate", "spatial_markers", "dynamicity", "stasis"
    ]
    if not isinstance(data, dict): return False
    for k in required_keys:
        if k not in data: return False
    return True

def call_openrouter(model, system_prompt, user_prompt):
    """Llamada simple a la API."""
    try:
        response = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            temperature=0.1,
            max_tokens=8192,
            top_p=0.95
        )
        if response.choices:
            return response.choices[0].message.content
    except Exception as e:
        print(f"\n      ⚠️ API Error: {e}")
        time.sleep(2) # Espera breve si hay error de conexión
    return ""

# ============================================================================
# CORE LOGIC
# ============================================================================

def process_sentence(sentence, lang, instruction_text, model, infinite_retries=False):
    """
    Procesa una oración. 
    Si infinite_retries=True, se queda en bucle hasta conseguir JSON válido.
    """
    
    surface_instruction = ""
    if lang == "zh":
        surface_instruction = "\nIMPORTANT: Use the exact surface form from the input sentence (pinyin) for extraction."

    user_prompt = f"{instruction_text}\n{surface_instruction}\n\nAnalyze this sentence:\n{sentence}\n\nOutput ONLY the JSON object."
    
    attempt = 0
    max_attempts = 2 if not infinite_retries else 999999999

    while attempt < max_attempts:
        attempt += 1
        
        # Feedback visual para el modo infinito
        if infinite_retries and attempt > 1:
             print(f"      ⟳ Retry #{attempt} (Ctrl+C to stop)...", end="\r")

        raw_output = call_openrouter(model, system_prompt="You are a linguistic spatial analyzer.", user_prompt=user_prompt)
        
        parsed_json = extract_json_from_output(raw_output)
        
        if parsed_json and validate_full_structure(parsed_json):
            parsed_json["sentence"] = sentence
            parsed_json["language"] = lang
            return parsed_json
        
        # Si fallamos y NO es modo infinito, hacemos lo de siempre (revisar 1 vez más y salir)
        if not infinite_retries:
            if attempt == 1:
                print(f"      ⚠️ Invalid format. Retrying once...", end="\r")
                time.sleep(1)
            else:
                # Fallo final en modo normal
                print(f"\n      ❌ FAILED JSON (Standard Mode). Using fallback.")
                return get_empty_full_structure(sentence, lang)
        
        # Si fallamos y SÍ es modo infinito, seguimos el bucle
        else:
            # Opcional: imprimir error en consola para ver qué pasa
            # print(f"\n      [DEBUG] Fail raw: {raw_output[:50]}...") 
            time.sleep(1) # Esperar un poco para no saturar

    return get_empty_full_structure(sentence, lang)

# ============================================================================
# MAIN
# ============================================================================
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, required=True, help="OpenRouter Model ID")
    parser.add_argument("--lang", type=str, required=True, help="Language code")
    parser.add_argument("--run", type=int, required=True, help="Run number")
    # Nuevo argumento opcional
    parser.add_argument("--sentence", type=int, default=None, help="Specific sentence index (1-based) to retry infinitely")
    args = parser.parse_args()

    # Rutas
    SCRIPT_DIR = Path(__file__).resolve().parent
    INSTRUCTIONS_FILE = SCRIPT_DIR / 'instructions' / 'unified.json'
    DATA_DIR = SCRIPT_DIR / 'data'
    OUTPUT_DIR = SCRIPT_DIR / '1_outputs/1.2.unified'
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    if not os.environ.get("OPENROUTER_API_KEY"):
        sys.exit("❌ Error: OPENROUTER_API_KEY missing.")

    # Cargar Instrucciones
    with open(INSTRUCTIONS_FILE, 'r') as f:
        instruction_text = json.dumps(json.load(f), indent=2)

    # Cargar Frases (Source)
    sentences_file = DATA_DIR / f'sentences_{args.lang}.txt'
    with open(sentences_file, 'r') as f:
        source_sentences = [line.strip() for line in f if line.strip()]

    # Definir Archivo de Salida
    model_safe_name = args.model.split('/')[-1].replace("-", "_")
    output_file = OUTPUT_DIR / f'{model_safe_name}_{args.lang}_unified_run{args.run}.json'

    # --- LÓGICA DE CARGA INTELIGENTE ---
    # Inicializamos una lista del tamaño correcto con fallbacks
    # Esto asegura que el índice X siempre corresponda a la oración X
    results = [get_empty_full_structure(s, args.lang) for s in source_sentences]

    # Si el archivo ya existe, cargamos lo que tenga
    if output_file.exists():
        try:
            with open(output_file, 'r') as f:
                existing_data = json.load(f)
                # Superponemos los datos existentes sobre nuestra plantilla
                for i, item in enumerate(existing_data):
                    if i < len(results):
                        results[i] = item
            print(f"📂 Loaded existing output file with {len(existing_data)} entries.")
        except Exception as e:
            print(f"⚠️ Warning: Could not read existing file ({e}). Starting fresh.")
    
    # --- MODO SINGLE SENTENCE vs MODO BATCH ---
    
    if args.sentence is not None:
        # Validación de índice
        idx = args.sentence - 1 # Convertir 1-based a 0-based
        if idx < 0 or idx >= len(source_sentences):
            print(f"❌ Error: Sentence index {args.sentence} is out of bounds (1-{len(source_sentences)}).")
            sys.exit(1)

        target_sentence = source_sentences[idx]
        print(f"\n🎯 REPAIR MODE: Processing Sentence #{args.sentence} ONLY")
        print(f"   \"{target_sentence}\"")
        print(f"   Using INFINITE RETRIES until success or Ctrl+C.\n")
        
        start_t = time.time()
        # Llamada con infinite_retries=True
        new_result = process_sentence(target_sentence, args.lang, instruction_text, args.model, infinite_retries=True)
        end_t = time.time()
        
        # Actualizar SOLO esa posición en la lista maestra
        results[idx] = new_result
        
        print(f"   ✅ Success! ({end_t - start_t:.2f}s)")

    else:
        # Modo Normal (Batch completo)
        print(f"\n🚀 STARTING BATCH JOB: {len(source_sentences)} sentences")
        
        for i, sentence in enumerate(source_sentences):
            # Si ya tenemos un resultado válido (no vacío) en el archivo, ¿queremos saltarlo?
            # Por ahora el script reescribe. Si quisieras "resume", podrías añadir un check aquí.
            
            print(f"  [{i+1}/{len(source_sentences)}] Processing...", end="", flush=True)
            start_t = time.time()
            res = process_sentence(sentence, args.lang, instruction_text, args.model, infinite_retries=False)
            end_t = time.time()
            
            results[i] = res
            
            is_empty = (res["figure"] == "" and res["ground"] == "")
            if is_empty: print(f" ⚠️ Used fallback ({end_t - start_t:.2f}s)")
            else: print(f" ✓ Done ({end_t - start_t:.2f}s)")
            
            # Guardado incremental en cada paso
            with open(output_file, 'w', encoding='utf-8') as f:
                json.dump(results, f, indent=2, ensure_ascii=False)

    # Guardado final (Para el modo single sentence)
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    
    print(f"\n💾 Saved to: {output_file}")

if __name__ == "__main__":
    main()



# nohup python3 1_inference_unified.py --model "openai/gpt-4o" --lang zh --run 1 > output_gpt4o.log 2>&1 &



#python ./1_inference_unified.py --model "openai/gpt-4o" --lang zh --run 1  
#python ./1_inference_unified.py --model "qwen/qwen2.5-vl-72b-instruct" --lang zh --run 1 
#python ./1_inference_unified.py --model "anthropic/claude-3.5-sonnet" --lang zh --run 1 


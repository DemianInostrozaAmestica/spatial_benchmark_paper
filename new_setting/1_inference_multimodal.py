#!/usr/bin/env python3
import os
import sys
import argparse
import json
import time
import base64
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

FIELD_ORDER = [
    "figure", "ground", "spatial_predicate", 
    "spatial_markers", "dynamicity", "stasis"
]

# ============================================================================
# HELPER FUNCTIONS
# ============================================================================

def encode_image(image_path):
    with open(image_path, "rb") as f:
        return base64.b64encode(f.read()).decode('utf-8')

def get_empty_value(field_name):
    if field_name == "stasis":
        return {"configuration": "", "projective": {"type": "", "value": ""}}
    elif field_name == "spatial_predicate":
        return {"text": "", "type": ""}
    elif field_name == "spatial_markers":
        return []
    else:
        return ""

def extract_json_from_output(text):
    if "</think>" in text:
        text = text.split("</think>")[-1]
    
    if "```" in text:
        start = text.find("```")
        offset = 7 if text[start:start+7] == "```json" else 3
        end = text.find("```", start + offset)
        if end != -1:
            text = text[start + offset : end]

    text = text.strip()
    
    if not text:
        return ""
    
    while text.endswith('.'):
        text = text[:-1]
    text = text.strip()

    try:
        obj = json.loads(text)
        return json.dumps(obj)
    except:
        pass

    start_idx = text.find('{')
    end_idx = text.rfind('}')
    if start_idx != -1 and end_idx != -1 and start_idx < end_idx:
        try:
            obj = json.loads(text[start_idx : end_idx + 1])
            return json.dumps(obj)
        except:
            pass
    
    if not text.startswith('{') and text.endswith('}'):
        try:
            obj = json.loads('{' + text)
            return json.dumps(obj)
        except:
            pass
    
    return text

def validate_field_structure(field_name, field_value):
    if field_name == "figure": return isinstance(field_value, str)
    elif field_name == "ground": return isinstance(field_value, str)
    elif field_name == "spatial_predicate": return isinstance(field_value, dict) and 'text' in field_value and 'type' in field_value
    elif field_name == "spatial_markers": return isinstance(field_value, list)
    elif field_name == "dynamicity": return isinstance(field_value, str)
    elif field_name == "stasis": return isinstance(field_value, dict) and 'configuration' in field_value
    return False


def call_openrouter(model, prompt, image_path, max_retries=3):
    """Llama a OpenRouter con imagen en modo LOW DETAIL para ahorrar tokens."""
    image_b64 = encode_image(image_path)
    
    for attempt in range(max_retries):
        try:
            response = client.chat.completions.create(
                model=model,
                messages=[{
                    "role": "user",
                    "content": [
                        {
                            "type": "image_url", 
                            "image_url": {
                                "url": f"data:image/png;base64,{image_b64}",
                                "detail": "low"  # <--- Ahorro masivo de tokens
                            }
                        },
                        {"type": "text", "text": prompt}
                    ]
                }],
                temperature=0.2,
                max_tokens=8192
            )
            if response.choices:
                msg = response.choices[0].message
                content = msg.content or getattr(msg, 'reasoning', '') or ''
                if content:
                    return content
            
            print(f"      ⚠️ Respuesta vacía, reintento {attempt + 1}/{max_retries}")
        except Exception as e:
            print(f"      ⚠️ Error de API (reintento {attempt + 1}/{max_retries}): {e}")
        
        time.sleep(2)
    
    return ""

def process_sentence(sentence, lang, sentence_idx, instructions_dir, images_dir, model):
    """Procesa una oración campo por campo con imagen."""
    
    image_filename = f"{sentence_idx}.png"
    image_path = images_dir / image_filename
    
    if not image_path.exists():
        print(f"      ❌ Image not found: {image_path}")
        return None
    
    result = {"sentence": sentence, "language": lang, "image": image_filename}
    
    surface_form_instruction = ""
    if lang == "zh":
        surface_form_instruction = "\n\nIMPORTANT: Use the exact surface form from the input sentence (pinyin). Do not convert to Chinese characters."
    
    for field_name in FIELD_ORDER:
        inst_file = instructions_dir / f"{field_name}.json"
        with open(inst_file, 'r') as f:
            instructions = f.read()
        
        prompt = f"{instructions}{surface_form_instruction}\n\nAnalyze this sentence:\n{sentence}"
        
        for attempt in range(2):
            output_text = call_openrouter(model, prompt, image_path)
            success = False
            
            if output_text.strip():
                try:
                    cleaned_json = extract_json_from_output(output_text)
                    val = json.loads(cleaned_json)[field_name]
                    if validate_field_structure(field_name, val):
                        result[field_name] = val
                        success = True
                except:
                    pass
            
            if success:
                break
            
            if attempt == 0:
                print(f"      ⚠️ [{field_name}] Invalid format. Retrying once...")
            else:
                print(f"      ❌ [{field_name}] Invalid after retry. Using empty default.")
                result[field_name] = get_empty_value(field_name)

    return result

# ============================================================================
# MAIN
# ============================================================================
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, required=True, help="OpenRouter Model ID")
    parser.add_argument("--lang", type=str, required=True, help="Language code (eu, es, zh)")
    parser.add_argument("--run", type=int, required=True, help="Run number")
    # Funcionalidad añadida: Procesar una frase específica
    parser.add_argument("--sentence", type=int, default=None, help="Specific sentence index (1-based) to process")
    args = parser.parse_args()

    SCRIPT_DIR = Path(__file__).resolve().parent
    INSTRUCTIONS_DIR = SCRIPT_DIR / 'instructions'
    DATA_DIR = SCRIPT_DIR / 'data'
    IMAGES_DIR = DATA_DIR / 'images'
    OUTPUT_DIR = SCRIPT_DIR / '1_outputs' / '1.3.multimodal'
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print(f"\n🚀 STARTING MULTIMODAL JOB: Model={args.model} | Lang={args.lang} | Run={args.run}")

    model_safe_name = args.model.split('/')[-1].replace("-", "_")
    output_file = OUTPUT_DIR / f'{model_safe_name}_{args.lang}_run{args.run}.json'

    sentences_file = DATA_DIR / f'sentences_{args.lang}.txt'
    if not sentences_file.exists():
        print(f"❌ Data file not found: {sentences_file}")
        sys.exit(1)
    
    with open(sentences_file, 'r') as f:
        sentences = [line.strip() for line in f if line.strip()]

    # Cargar datos existentes si el archivo ya existe
    results = []
    if output_file.exists():
        try:
            with open(output_file, 'r', encoding='utf-8') as f:
                results = json.load(f)
            print(f"📂 Loaded existing output file with {len(results)} entries.")
        except Exception as e:
            print(f"⚠️ Could not read existing file. Starting fresh.")

    # Asegurar que la lista results tenga el tamaño de sentences
    while len(results) < len(sentences):
        results.append(None)

    # Lógica de procesamiento
    if args.sentence is not None:
        # MODO SINGLE SENTENCE
        idx = args.sentence - 1
        if idx < 0 or idx >= len(sentences):
            print(f"❌ Error: Sentence index {args.sentence} is out of bounds (1-{len(sentences)}).")
            sys.exit(1)
            
        print(f"🎯 REPAIR MODE: Processing Sentence #{args.sentence} ONLY...")
        res = process_sentence(sentences[idx], args.lang, args.sentence, INSTRUCTIONS_DIR, IMAGES_DIR, args.model)
        if res:
            results[idx] = res
            with open(output_file, 'w', encoding='utf-8') as f:
                json.dump(results, f, indent=2, ensure_ascii=False)
            print(f"✅ Sentence #{args.sentence} updated.")
    else:
        # MODO BATCH COMPLETO
        print(f"Processing {len(sentences)} sentences with images...")
        for i, sentence in enumerate(sentences, 1):
            print(f"  [{i}/{len(sentences)}] Processing with {i}.png...")
            res = process_sentence(sentence, args.lang, i, INSTRUCTIONS_DIR, IMAGES_DIR, args.model)
            
            if res:
                results[i-1] = res
                with open(output_file, 'w', encoding='utf-8') as f:
                    json.dump(results, f, indent=2, ensure_ascii=False)
                print("  ✓ Done")

    print(f"\n✅ Job for {args.lang} completed at {datetime.now()}.")

if __name__ == "__main__":
    main()


# Uso de script multimodal: 

# python 1_inference_multimodal.py --model "openai/gpt-4o-mini" --lang es --run 1

# python 1_inference_multimodal.py --model "openai/gpt-4o" --lang es --run 1

# python 1_inference_multimodal.py --model "qwen/qwen-2.5-vl-7b-instruct" --lang es --run 1
# python 1_inference_multimodal.py --model "qwen/qwen2.5-vl-72b-instruct" --lang es --run 1

# python 1_inference_multimodal.py --model "anthropic/claude-3.5-haiku" --lang es --run 1
# python 1_inference_multimodal.py --model "anthropic/claude-3.5-sonnet" --lang es --run 1




# Ejemplo de comando para procesar una sola frase (ej. la número 5) / usar cuando json este listo
# python 1_inference_multimodal.py --model "openai/gpt-4o-mini" --lang es --run 1 --sentence 5






# Para correr ofline: 
# nohup python3 1_inference_multimodal.py --model "openai/gpt-4o-mini" --lang zh --run 1 > output_gpt4o_mini.log 2>&1 &
# nohup python3 1_inference_multimodal.py --model "openai/gpt-4o" --lang zh --run 1 > output_gpt4o.log 2>&1 &
# nohup python3 1_inference_multimodal.py --model "qwen/qwen-2.5-vl-7b-instruct" --lang zh --run 1 > output_qwen_7b.log 2>&1 &
# nohup python3 1_inference_multimodal.py --model "qwen/qwen2.5-vl-72b-instruct" --lang zh --run 1 > output_qwen_72b.log 2>&1 &
# nohup python3 1_inference_multimodal.py --model "anthropic/claude-3.5-haiku" --lang zh --run 1 > output_claude_haiku.log 2>&1 &
# nohup python3 1_inference_multimodal.py --model "anthropic/claude-3.5-sonnet" --lang zh --run 1 > output_claude_sonnet.log 2>&1 &



# nohup python3 1_inference_multimodal.py --model "openai/gpt-4o-mini" --lang eu --run 1 > output_gpt4o_mini.log 2>&1 &
# nohup python3 1_inference_multimodal.py --model "openai/gpt-4o" --lang eu --run 1 > output_gpt4o.log 2>&1 &
# nohup python3 1_inference_multimodal.py --model "qwen/qwen-2.5-vl-7b-instruct" --lang eu --run 1 > output_qwen_7b.log 2>&1 &
# nohup python3 1_inference_multimodal.py --model "qwen/qwen2.5-vl-72b-instruct" --lang eu --run 1 > output_qwen_72b.log 2>&1 &
# nohup python3 1_inference_multimodal.py --model "anthropic/claude-3.5-haiku" --lang eu --run 1 > output_claude_haiku.log 2>&1 &
# nohup python3 1_inference_multimodal.py --model "anthropic/claude-3.5-sonnet" --lang eu --run 1 > output_claude_sonnet.log 2>&1 &
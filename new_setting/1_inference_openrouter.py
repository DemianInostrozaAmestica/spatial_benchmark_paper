#!/usr/bin/env python3
import os
import sys
import argparse
import json
import time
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
    
    # Quitar ... del final
    while text.endswith('.'):
        text = text[:-1]
    text = text.strip()

    # Si ya es JSON válido, devolverlo
    try:
        obj = json.loads(text)
        return json.dumps(obj)
    except:
        pass

    # Buscar { y } para extraer JSON
    start_idx = text.find('{')
    end_idx = text.rfind('}')
    if start_idx != -1 and end_idx != -1 and start_idx < end_idx:
        try:
            obj = json.loads(text[start_idx : end_idx + 1])
            return json.dumps(obj)
        except:
            pass
    
    # Fallback: agregar { al inicio si falta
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

def call_openrouter(model, prompt, max_retries=3):
    """Llama a OpenRouter con reintentos."""
    for attempt in range(max_retries):
        try:
            response = client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.2,
                max_tokens=8192  # Aumentado para reasoning models
            )
            if response.choices:
                msg = response.choices[0].message
                # Intentar content primero, luego reasoning
                content = msg.content or getattr(msg, 'reasoning', '') or ''
                if content:
                    return content
            
            print(f"      ⚠️ Empty response, retry {attempt + 1}/{max_retries}")
        except Exception as e:
            print(f"      ⚠️ API Error (retry {attempt + 1}/{max_retries}): {e}")
        
        time.sleep(2)
    
    return ""

def process_sentence(sentence, lang, instructions_dir, model):
    """Procesa una oración campo por campo con 1 reintento por campo si falla el formato."""
    result = {"sentence": sentence, "language": lang}
    
    # Instrucción extra para chino
    surface_form_instruction = ""
    if lang == "zh":
        surface_form_instruction = "\n\nIMPORTANT: Use the exact surface form from the input sentence (pinyin). Do not convert to Chinese characters."
    
    for field_name in FIELD_ORDER:
        inst_file = instructions_dir / f"{field_name}.json"
        with open(inst_file, 'r') as f:
            instructions = f.read()
        
        prompt = f"{instructions}{surface_form_instruction}\n\nAnalyze this sentence:\n{sentence}"
        
        # --- BUCLE DE REINTENTO (1 intento original + 1 retry) ---
        for attempt in range(2):
            output_text = call_openrouter(model, prompt)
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
                break # Éxito, salir del loop de retry
            
            # Si fallamos en el intento 0, imprimimos aviso y continuamos al intento 1
            if attempt == 0:
                print(f"      ⚠️ [{field_name}] Invalid format. Retrying once...")
            else:
                # Si fallamos en el intento 1 (último), nos rendimos
                print(f"      ❌ [{field_name}] Invalid after retry. Using empty default.")
                print(f"         Raw output: {output_text[:200]}...")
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
    args = parser.parse_args()

    SCRIPT_DIR = Path(__file__).resolve().parent
    INSTRUCTIONS_DIR = SCRIPT_DIR / 'instructions'
    DATA_DIR = SCRIPT_DIR / 'data'
    OUTPUT_DIR = SCRIPT_DIR / '1_outputs'
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print(f"\n🚀 STARTING JOB (OpenRouter): Model={args.model} | Lang={args.lang} | Run={args.run}")

    model_safe_name = args.model.split('/')[-1].replace("-", "_")
    output_file = OUTPUT_DIR / f'{model_safe_name}_{args.lang}_run{args.run}.json'

    sentences_file = DATA_DIR / f'sentences_{args.lang}.txt'
    if not sentences_file.exists():
        print(f"❌ Data file not found: {sentences_file}")
        sys.exit(1)
    
    with open(sentences_file, 'r') as f:
        sentences = [line.strip() for line in f if line.strip()]

    print(f"Processing {len(sentences)} sentences...")
    results = []

    for i, sentence in enumerate(sentences, 1):
        print(f"  [{i}/{len(sentences)}] Processing...")
        res = process_sentence(sentence, args.lang, INSTRUCTIONS_DIR, args.model)
        results.append(res)
        
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        print("  ✓ Done")

    print(f"\n✅ Run {args.run} for {args.lang} completed at {datetime.now()}.")

if __name__ == "__main__":
    main()

# Reasoning models grandes
# python 1_inference_openrouter.py --model "qwen/qwen3-235b-a22b" --lang eu --run 3
# python 1_inference_openrouter.py --model "openai/gpt-oss-120b" --lang eu --run 3
# python 1_inference_openrouter.py --model "deepseek/deepseek-r1" --lang eu --run 3


#  python -c "
# from openai import OpenAI
# import os

# client = OpenAI(
#     base_url='https://openrouter.ai/api/v1',
#     api_key=os.environ.get('OPENROUTER_API_KEY')
# )

# models = client.models.list()
# for m in models.data:
#     if 'qwen3' in m.id.lower():
#         print(m.id)
# "


# python 1_inference_openrouter.py --model "openai/gpt-4o-mini" --lang es --run 3
# python 1_inference_openrouter.py --model "openai/gpt-4o" --lang es --run 3


# nohup python3 1_inference_openrouter.py --model "openai/gpt-4o-mini" --lang es --run 3 > output_gpt4o_mini.log 2>&1 &
# nohup python3 1_inference_openrouter.py --model "openai/gpt-4o" --lang es --run 3 > output_gpt4o.log 2>&1 &
# nohup python3 1_inference_openrouter.py --model "qwen/qwen-2.5-vl-7b-instruct" --lang es --run 3 > output_qwen_7b.log 2>&1 &
# nohup python3 1_inference_openrouter.py --model "qwen/qwen2.5-vl-72b-instruct" --lang es --run 3 > output_qwen_72b.log 2>&1 &
# nohup python3 1_inference_openrouter.py --model "anthropic/claude-3.5-haiku" --lang es --run 3 > output_claude_haiku.log 2>&1 &
# nohup python3 1_inference_openrouter.py --model "anthropic/claude-3.5-sonnet" --lang es --run 3 > output_claude_sonnet.log 2>&1 &


# nohup python3 1_inference_openrouter.py --model "openai/gpt-4o-mini" --lang eu --run 3 > output_gpt4o_mini.log 2>&1 &
# nohup python3 1_inference_openrouter.py --model "openai/gpt-4o" --lang eu --run 3 > output_gpt4o.log 2>&1 &
# nohup python3 1_inference_openrouter.py --model "qwen/qwen-2.5-vl-7b-instruct" --lang eu --run 3 > output_qwen_7b.log 2>&1 &
# nohup python3 1_inference_openrouter.py --model "qwen/qwen2.5-vl-72b-instruct" --lang eu --run 3 > output_qwen_72b.log 2>&1 &
# nohup python3 1_inference_openrouter.py --model "anthropic/claude-3.5-haiku" --lang eu --run 3 > output_claude_haiku.log 2>&1 &
# nohup python3 1_inference_openrouter.py --model "anthropic/claude-3.5-sonnet" --lang eu --run 3 > output_claude_sonnet.log 2>&1 &


# nohup python3 1_inference_openrouter.py --model "openai/gpt-4o-mini" --lang zh --run 3 > output_gpt4o_mini.log 2>&1 &
# nohup python3 1_inference_openrouter.py --model "openai/gpt-4o" --lang zh --run 3 > output_gpt4o.log 2>&1 &
# nohup python3 1_inference_openrouter.py --model "qwen/qwen-2.5-vl-7b-instruct" --lang zh --run 3 > output_qwen_7b.log 2>&1 &
# nohup python3 1_inference_openrouter.py --model "qwen/qwen2.5-vl-72b-instruct" --lang zh --run 3 > output_qwen_72b.log 2>&1 &
# nohup python3 1_inference_openrouter.py --model "anthropic/claude-3.5-haiku" --lang zh --run 3 > output_claude_haiku.log 2>&1 &
# nohup python3 1_inference_openrouter.py --model "anthropic/claude-3.5-sonnet" --lang zh --run 3 > output_claude_sonnet.log 2>&1 &



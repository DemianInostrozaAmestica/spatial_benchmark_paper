#!/usr/bin/env python3
import os
import sys
import argparse
import json
from pathlib import Path
from datetime import datetime
import re 


# --- CRITICAL FIX FOR MULTI-GPU ON HPC ---
# Must be set before importing vllm or torch
os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
# -----------------------------------------

import torch
from vllm import LLM, SamplingParams
from transformers import AutoTokenizer
from huggingface_hub import login

# ============================================================================
# CONFIGURATION
# ============================================================================

login(token=os.environ.get("HF_TOKEN"))

MAX_MODEL_LEN = 32768
GPU_MEMORY_UTILIZATION = 0.95

# Sampling Parameters (Robust but Single Attempt)
BASE_SAMPLING_PARAMS = SamplingParams(
    temperature=0.2,
    max_tokens=8192,
    stop=[
        "</s>", "<eos>", 
        "<end_of_turn>",  # Gemma
        "<|im_end|>", "<|endoftext|>", # Qwen/DeepSeek
        "User:", "Human:"
    ],
    include_stop_str_in_output=True, 
    repetition_penalty=1.1, # Evita bucles infinitos
    skip_special_tokens=False
)

FIELD_ORDER = [
    "figure", "ground", "spatial_predicate", 
    "spatial_markers", "dynamicity", "stasis"
]

# ============================================================================
# HELPER FUNCTIONS
# ============================================================================

def get_empty_value(field_name):
    """
    Returns the EXACT empty structure required by the JSON schema.
    Used immediately upon failure.
    """
    if field_name == "stasis":
        return {
            "configuration": "",
            "projective": { "type": "", "value": "" }
        }
    elif field_name == "spatial_predicate":
        return { "text": "", "type": "" }
    elif field_name == "spatial_markers":
        return []
    else:
        # figure, ground, dynamicity are strings
        return "" 

def extract_json_from_output(text):
    if not text: return ""

    # 1. Limpiar basura de "Thinking" y Markdown
    if "</think>" in text: text = text.split("</think>")[-1]
    
    match = re.search(r"```(?:json)?\s*(.*?)\s*```", text, re.DOTALL)
    if match: text = match.group(1)
    
    text = text.strip()

    # 2. Recortar hasta la última llave para quitar basura final
    last_brace = text.rfind("}")
    if last_brace != -1:
        text = text[:last_brace+1]

    # 3. REPARACIÓN: Si parece "clave": "valor" pero faltan llaves
    # Caso A: Empieza con comilla y tiene dos puntos
    if text.strip().startswith('"') and ":" in text:
        text = "{" + text

    # Caso B: Si abrimos llave pero nunca cerramos
    if text.strip().startswith("{") and not text.strip().endswith("}"):
        text += "}"

    # 4. Intentar parsear (con limpieza de comas extra si falla el primer intento)
    try:
        return json.dumps(json.loads(text))
    except:
        try:
            # Regex para quitar comas antes de } o ]
            text = re.sub(r",\s*([}\]])", r"\1", text)
            return json.dumps(json.loads(text))
        except:
            return ""
        
def validate_field_structure(field_name, field_value):
    """Validates that the output matches the expected schema."""
    if field_name == "figure": return isinstance(field_value, str)
    elif field_name == "ground": return isinstance(field_value, str)
    elif field_name == "spatial_predicate": return (isinstance(field_value, dict) and 'text' in field_value and 'type' in field_value)
    elif field_name == "spatial_markers": return isinstance(field_value, list)
    elif field_name == "dynamicity": return isinstance(field_value, str)
    elif field_name == "stasis": return (isinstance(field_value, dict) and 'configuration' in field_value)
    return False


def process_sentence_parallel(sentence, lang, instructions_dir, model, tokenizer):
    """
    NO RETRY STRATEGY:
    1. Run Batch Inference.
    2. If valid JSON -> Save.
    3. If invalid/pad -> Save EMPTY value immediately.
    """
    result = {"sentence": sentence, "language": lang}
    prompts_batch = []
    
    # Instrucción extra para chino
    surface_form_instruction = ""
    if lang == "zh":
        surface_form_instruction = "\n\nIMPORTANT: Use the exact surface form from the input sentence (pinyin). Do not convert to Chinese characters."
    
    # 1. Prepare Prompts
    for field_name in FIELD_ORDER:
        inst_file = instructions_dir / f"{field_name}.json"
        with open(inst_file, 'r') as f: instructions = f.read()
        
        raw_prompt = f"{instructions}{surface_form_instruction}\n\nAnalyze this sentence:\n{sentence}"
        messages = [{"role": "user", "content": raw_prompt}]
        prompts_batch.append(tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True))

    # 2. Batch Inference (The ONLY attempt)
    outputs = model.generate(prompts_batch, sampling_params=BASE_SAMPLING_PARAMS)
    
    # 3. Process Results
    for i, output_obj in enumerate(outputs):
        field_name = FIELD_ORDER[i]
        output_text = output_obj.outputs[0].text
        
        success = False
        
        # Check for immediate obvious failures
        if "<pad>" in output_text or not output_text.strip():
             print(f"      ⏩ [{field_name}] Pad/Empty detected. Using empty default.")
             result[field_name] = get_empty_value(field_name)
             continue

        # Try to parse
        try:
            cleaned_json = extract_json_from_output(output_text)
            val = json.loads(cleaned_json)[field_name]
            
            if validate_field_structure(field_name, val):
                result[field_name] = val
                success = True
        except: 
            pass
        
        # 4. Immediate Fallback (No Retries)
            if not success:
                        print(f"      ❌ [{field_name}] Invalid JSON or Structure. Using empty default.")
                        # AGREGA ESTA LÍNEA DE ABAJO:
                        print(f"         Raw output: {output_text[:200]}...") 
                        
                        result[field_name] = get_empty_value(field_name)
                        
    return result

# ============================================================================
# MAIN
# ============================================================================
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, required=True, help="HuggingFace Model ID")
    parser.add_argument("--lang", type=str, required=True, help="Language code (eu, es, zh)")
    parser.add_argument("--run", type=int, required=True, help="Run number")
    args = parser.parse_args()

    # Setup Paths
    SCRIPT_DIR = Path(__file__).resolve().parent
    INSTRUCTIONS_DIR = SCRIPT_DIR / 'instructions'
    DATA_DIR = SCRIPT_DIR / 'data'
    OUTPUT_DIR = SCRIPT_DIR / '1_outputs'
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Hardware Detection
    gpus = torch.cuda.device_count()
    tp_size = gpus if gpus > 0 else 1

    print(f"\n🚀 STARTING JOB: Model={args.model} | Lang={args.lang} | Run={args.run}")
    print(f"⚡ GPUs Detected: {gpus} (Tensor Parallelism={tp_size})")
    
    # Load Model
    print(f"🔄 Loading model...")
    try:
        model = LLM(
            model=args.model,
            max_model_len=MAX_MODEL_LEN,
            gpu_memory_utilization=GPU_MEMORY_UTILIZATION,
            tensor_parallel_size=tp_size,
            trust_remote_code=True
        )
        tokenizer = AutoTokenizer.from_pretrained(args.model)
        print("✅ Model loaded successfully.")
    except Exception as e:
        print(f"❌ Error loading model: {e}")
        sys.exit(1)

    # Output File
    model_safe_name = args.model.split('/')[-1].replace("-", "_")
    output_file = OUTPUT_DIR / f'{model_safe_name}_{args.lang}_run{args.run}.json'

    # Load Data
    sentences_file = DATA_DIR / f'sentences_{args.lang}.txt'
    if not sentences_file.exists():
        print(f"❌ Data file not found: {sentences_file}")
        sys.exit(1)
        
    with open(sentences_file, 'r') as f:
        sentences = [line.strip() for line in f if line.strip()]

    print(f"Processing {len(sentences)} sentences...")
    results = []

    # Process Loop
    for i, sentence in enumerate(sentences, 1):
        print(f"  [{i}/{len(sentences)}] Processing...")
        
        # Run Inference
        res = process_sentence_parallel(sentence, args.lang, INSTRUCTIONS_DIR, model, tokenizer)
        
        if res:
            results.append(res)
            # Save incrementally
            with open(output_file, 'w', encoding='utf-8') as f:
                json.dump(results, f, indent=2, ensure_ascii=False)
            print("  ✓ Done")
        else:
            print("  ✗ Critical Failure (Should not happen with fallback)")

    print(f"\n✅ Run {args.run} for {args.lang} completed at {datetime.now()}.")

if __name__ == "__main__":
    main()
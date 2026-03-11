#!/usr/bin/env python3
"""Analyze stasis errors - UNA fila por oración del gold standard, reading from evaluation files."""

import json
import re
import sys
import unicodedata
import pandas as pd
import dataframe_image as dfi
from pathlib import Path
from collections import defaultdict

# ============================================================================
# UTILITIES
# ============================================================================

def normalize_string(s):
    """Normalize string for comparison (remove accents, lower)."""
    if not isinstance(s, str):
        return s
    s = s.lower()
    s = unicodedata.normalize('NFD', s)
    s = ''.join(char for char in s if unicodedata.category(char) != 'Mn')
    return ' '.join(s.split()).rstrip('.,;:!?')

def parse_configuration_features(config_str, keep_original=False):
    """Parse configuration string into set of features."""
    if not config_str or not isinstance(config_str, str):
        return set() if not keep_original else {}
    raw_features = re.findall(r'\[([^\]]+)\]', config_str)
    if keep_original:
        return {normalize_string(f): f for f in raw_features}
    else:
        return {normalize_string(f) for f in raw_features}

def parse_projective_features(proj_dict, keep_original=False):
    """Parse projective dict into set of type and value features."""
    if not isinstance(proj_dict, dict):
        return set() if not keep_original else {}
    
    p_type = proj_dict.get('type', '')
    p_val = proj_dict.get('value', '')
    
    if not p_type and not p_val:
        return set() if not keep_original else {}
    
    if keep_original:
        mapping = {}
        if p_type:
            mapping[f"type:{normalize_string(p_type)}"] = f"type:{p_type}"
        if p_val:
            mapping[f"value:{normalize_string(p_val)}"] = f"value:{p_val}"
        return mapping
    else:
        features = set()
        if p_type:
            features.add(f"type:{normalize_string(p_type)}")
        if p_val:
            features.add(f"value:{normalize_string(p_val)}")
        return features

def format_set_display(norm_set, mapping):
    """Format feature set for display using original accents if available."""
    if not norm_set:
        return "—"
    display_list = []
    for n in sorted(norm_set):
        original = mapping.get(n, n)
        if original.startswith("type:"):
            display_list.append(f"[{original[5:]}]")
        elif original.startswith("value:"):
            display_list.append(f"[{original[6:]}]")
        else:
            display_list.append(f"[{original}]")
    return ', '.join(display_list)

def compress_run_list(runs):
    """Compress ['R1', 'R2'] into string."""
    return ", ".join(sorted(runs, key=lambda x: int(x[1:]) if x[1:].isdigit() else 0))

def format_cell(error_dict):
    """Format error dictionary for display."""
    if not error_dict:
        return "—"
    lines = []
    for content, runs in error_dict.items():
        run_str = compress_run_list(runs)
        lines.append(f"<b>{run_str}</b>: {content}")
    return "<br>".join(lines)

# ============================================================================
# ANALYSIS
# ============================================================================

def analyze_model(model_name, lang, eval_dir, data_dir, error_table_dir):
    """Analyze errors - one row per sentence in gold standard, reading from evaluation files."""
    
    gold_file = data_dir / f'gold_standard_{lang}.json'
    if not gold_file.exists():
        print(f"  ⚠️  Gold standard not found: {gold_file}")
        return
    
    with open(gold_file, 'r', encoding='utf-8') as f:
        gold_data = json.load(f)
    
    # Find evaluation files for this model
    eval_files = sorted(eval_dir.glob(f'{model_name}_{lang}_run*_evaluation.json'))
    
    if not eval_files:
        return
    
    print(f"  📊 Model: {model_name} ({len(eval_files)} runs)")
    
    # One entry per sentence
    num_sentences = len(gold_data)
    aggregated = {i+1: {
        'gold': "—",
        'tp': defaultdict(list),
        'fp': defaultdict(list),
        'fn': defaultdict(list)
    } for i in range(num_sentences)}
    
    # Build gold standard display for each sentence
    for i, gold_item in enumerate(gold_data):
        sent_num = i + 1
        gold_config_raw = gold_item.get('stasis', {}).get('configuration', '')
        gold_proj_raw = gold_item.get('stasis', {}).get('projective', {})
        
        gold_config_map = parse_configuration_features(gold_config_raw, keep_original=True)
        gold_proj_map = parse_projective_features(gold_proj_raw, keep_original=True)
        
        # Combine for display
        all_gold_map = {**gold_config_map, **gold_proj_map}
        all_gold_set = set(all_gold_map.keys())
        aggregated[sent_num]['gold'] = format_set_display(all_gold_set, all_gold_map)
    
    # Process each evaluation file
    for eval_file in eval_files:
        with open(eval_file, 'r', encoding='utf-8') as f:
            eval_data = json.load(f)
        
        run_match = re.search(r'_run(\d+)', eval_file.stem)
        run_id = f"R{run_match.group(1)}" if run_match else "R?"
        
        detailed_results = eval_data.get('detailed_results', [])
        
        if len(detailed_results) != num_sentences:
            print(f"    ⚠️  Length mismatch in {eval_file.name}")
            continue
        
        for i, result in enumerate(detailed_results):
            sent_num = i + 1
            
            # Extract configuration details
            config_details = result.get('stasis_configuration_details', {})
            config_tp = config_details.get('tp', [])
            config_fp = config_details.get('fp', [])
            config_fn = config_details.get('fn', [])
            
            # Extract projective details
            proj_details = result.get('stasis_projective_details', {})
            proj_tp = proj_details.get('tp', [])
            proj_fp = proj_details.get('fp', [])
            proj_fn = proj_details.get('fn', [])
            
            # Combine config and projective
            all_tp = config_tp + proj_tp
            all_fp = config_fp + proj_fp
            all_fn = config_fn + proj_fn
            
            # Format for display (wrap in brackets)
            def format_features(features):
                return ', '.join([f"[{f}]" for f in features])
            
            if all_tp:
                tp_str = format_features(all_tp)
                aggregated[sent_num]['tp'][tp_str].append(run_id)
            if all_fp:
                fp_str = format_features(all_fp)
                aggregated[sent_num]['fp'][fp_str].append(run_id)
            if all_fn:
                fn_str = format_features(all_fn)
                aggregated[sent_num]['fn'][fn_str].append(run_id)
    
    # Save table
    if aggregated:
        save_table(aggregated, error_table_dir, model_name, lang)
    else:
        print(f"    ✨ No errors found for {model_name}.")

def save_table(aggregated, output_dir, model_name, lang):
    """Save table - one row per sentence with errors."""
    
    headers = ["Sent#", "Gold Standard", "Correct (TP)", "Incorrect (FP)", "Missing (FN)"]
    
    data = []
    for sent_num in sorted(aggregated.keys()):
        d = aggregated[sent_num]
        data.append([
            sent_num,
            d['gold'],
            format_cell(d['tp']),
            format_cell(d['fp']),
            format_cell(d['fn'])
        ])
    
    if not data:
        return
    
    df = pd.DataFrame(data, columns=headers)
    output_dir.mkdir(parents=True, exist_ok=True)
    base_filename = output_dir / f"{model_name}_{lang}_stasis_errors"
    
    # HTML
    html_style = [
        dict(selector="th", props=[("text-align", "left"), ("background-color", "#f2f2f2"), ("padding", "8px")]),
        dict(selector="td", props=[("text-align", "left"), ("vertical-align", "top"), ("padding", "8px"), ("border-bottom", "1px solid #ddd")]),
        dict(selector="tr:hover", props=[("background-color", "#f5f5f5")])
    ]
    styler = df.style.hide(axis='index').set_table_styles(html_style)
    html_output = styler.to_html(escape=False)
    
    with open(f"{base_filename}.html", "w", encoding='utf-8') as f:
        f.write(f"<h2>{model_name} ({lang.upper()}) Stasis Errors - F1 Analysis</h2>")
        f.write(html_output)
    print(f"    ✓ Saved HTML: {base_filename.name}.html")
    
    # PNG
    try:
        df_clean = df.copy()
        for col in ["Correct (TP)", "Incorrect (FP)", "Missing (FN)"]:
            df_clean[col] = df_clean[col].astype(str).str.replace("<br>", "\n").str.replace("<b>", "").str.replace("</b>", "")
        
        styler_png = df_clean.style.hide(axis='index').set_properties(**{
            'text-align': 'left', 'white-space': 'pre-wrap', 'border': '1px solid black'
        })
        dfi.export(styler_png, str(f"{base_filename}.png"), max_rows=-1, max_cols=-1)
        print(f"    ✓ Saved PNG: {base_filename.name}.png")
    except Exception as e:
        print(f"    ⚠️  PNG export failed: {e}")

# ============================================================================
# MAIN
# ============================================================================

def main():
    SCRIPT_DIR = Path(__file__).resolve().parent
    EVAL_DIR = SCRIPT_DIR / '2_evaluation'
    DATA_DIR = SCRIPT_DIR / 'data'
    ERROR_TABLE_DIR = SCRIPT_DIR / '5_stasis_error_tables'
    
    args = sys.argv[1:]
    
    # --- LÓGICA DE SELECCIÓN DE MODO ---

    # 1. Check for baseline flag
    if '--baseline' in args or '-baseline' in args:
        if '--baseline' in args: args.remove('--baseline')
        if '-baseline' in args: args.remove('-baseline')
        EVAL_DIR = EVAL_DIR / 'baseline'
        ERROR_TABLE_DIR = ERROR_TABLE_DIR / 'baseline'
        print(f"[BASELINE MODE] Reading from: {EVAL_DIR}")
    
    # 2. Check for unified flag
    elif '--unified' in args or '-unified' in args:
        if '--unified' in args: args.remove('--unified')
        if '-unified' in args: args.remove('-unified')
        EVAL_DIR = EVAL_DIR / 'unified'
        ERROR_TABLE_DIR = ERROR_TABLE_DIR / 'unified'
        print(f"[UNIFIED MODE] Reading from: {EVAL_DIR}")

    # 3. Check for multimodal flag (REPLICADO)
    elif '--multimodal' in args or '-multimodal' in args:
        if '--multimodal' in args: args.remove('--multimodal')
        if '-multimodal' in args: args.remove('-multimodal')
        EVAL_DIR = EVAL_DIR / 'multimodal'
        ERROR_TABLE_DIR = ERROR_TABLE_DIR / 'multimodal'
        print(f"[MULTIMODAL MODE] Reading from: {EVAL_DIR}")
    
    # Modo por defecto
    else:
        print(f"[DEFAULT MODE] Reading from: {EVAL_DIR}")

    # --- PROCESAMIENTO ---

    if not EVAL_DIR.exists():
        print(f"Error: Evaluation directory not found: {EVAL_DIR}")
        print("Asegúrate de que existan los archivos de evaluación individuales en esa carpeta.")
        return

    # Determinación de idiomas (si queda un argumento, se usa como filtro de idioma)
    if args:
        languages = [args[0]]
    else:
        languages = ['es', 'zh', 'eu', 'en'] # Añadido 'en' por si acaso
        print(f"No language specified. Processing all: {languages}")

    for lang in languages:
        print(f"\n{'='*60}")
        print(f"Processing Language: {lang.upper()}")
        print(f"{'='*60}")
        
        # Buscar modelos disponibles en la carpeta de evaluación seleccionada
        models = set()
        for f in EVAL_DIR.glob(f'*_{lang}_run*_evaluation.json'):
            # Extraer el nombre del modelo quitando el idioma y el run
            model_name = f.stem.split(f'_{lang}_run')[0]
            if model_name:
                models.add(model_name)
        
        models = sorted(models)
        
        if not models:
            print(f"⚠️  No models found for {lang} in {EVAL_DIR.name}")
            continue
        
        for model in models:
            analyze_model(model, lang, EVAL_DIR, DATA_DIR, ERROR_TABLE_DIR)

    print(f"\n✅ Done! Check results in: {ERROR_TABLE_DIR}")
    
if __name__ == "__main__":
    main()
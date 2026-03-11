#!/usr/bin/env python3
"""Analyze stasis performance by primitive combination (configuration + projective) using evaluation files."""

import json
import re
import sys
import unicodedata
import statistics
import pandas as pd
import dataframe_image as dfi
from pathlib import Path
from collections import defaultdict

# ============================================================================
# CONFIGURATION
# ============================================================================

CONFIG_COMBINATIONS = [
    "[+contact][containment][open]",
    "[-contact][containment][open]",
    "[+contact][containment][closed]",
    "[-contact][containment][closed]",
    "[+contact][attachment]",
    "[+contact][superposition]",
    "[-contact][superposition]",
    "[+contact][superposition][top]",
    "[-contact][superposition][top]",
    "[+contact][subposition]",
    "[-contact][subposition]"
]

FEATURE_ORDER = {
    '+contact': 0, '-contact': 1, 'contact': 2,
    'containment': 10, 'attachment': 11, 'superposition': 12, 'subposition': 13,
    'open': 20, 'closed': 21, 'top': 22
}

# ============================================================================
# UTILITIES
# ============================================================================

def normalize_string(s):
    if not isinstance(s, str): return s
    s = s.lower()
    s = unicodedata.normalize('NFD', s)
    s = ''.join(c for c in s if unicodedata.category(c) != 'Mn')
    return ' '.join(s.split()).rstrip('.,;:!?')

def parse_configuration_features(config_str):
    if not config_str or not isinstance(config_str, str): return set()
    features = re.findall(r'\[([^\]]+)\]', config_str)
    return {normalize_string(f) for f in features}

def normalize_configuration(config_str):
    if not config_str or not isinstance(config_str, str): return ""
    features = parse_configuration_features(config_str)
    if not features: return ""
    sorted_features = sorted(features, key=lambda f: FEATURE_ORDER.get(f, 999))
    return ''.join(f'[{feat}]' for feat in sorted_features)

def normalize_projective(proj_dict):
    """Normalize projective to '[type][value]' format."""
    if not isinstance(proj_dict, dict): return ""
    p_type = normalize_string(proj_dict.get('type', ''))
    p_val = normalize_string(proj_dict.get('value', ''))
    if not p_type and not p_val: return ""
    return f"[{p_type}][{p_val}]"

def sanitize_model_name(model_name):
    """
    Mapeo hardcodeado de nombres de modelos a nombres para mostrar.
    """
    # Diccionario de mapeo - con puntos en los nombres originales
    model_mapping = {
        'claude_3.5_sonnet': 'Claude-3.5-Sonnet',
        'claude_3.5_haiku': 'Claude-3.5-Haiku',
        'gpt_4o': 'GPT-4o',
        'gpt_4o_mini': 'GPT-4o-mini',
        'qwen2.5_vl_72b_instruct': 'Qwen2.5-72B',
        'qwen2.5_vl_7b_instruct': 'Qwen2.5-7B',
        # Variantes con guión bajo en 2_5
        'qwen_2.5_vl_72b_instruct': 'Qwen2.5-72B',
        'qwen_2.5_vl_7b_instruct': 'Qwen2.5-7B',
    }
    
    # Normalizar: lowercase solamente
    normalized = model_name.lower()
    
    # Buscar en el mapeo
    if normalized in model_mapping:
        return model_mapping[normalized]
    
    # Fallback: retornar el nombre original con guiones bajos escapados
    print(f"WARNING: Model name not found in mapping: {model_name}")
    return model_name.replace('_', r'\_')

def escape_latex(text):
    """Escape special LaTeX characters in text."""
    if not isinstance(text, str):
        return text
    # Replace em-dash with --
    text = text.replace("—", "--")
    # Protect brackets using curly braces (not backslash, as \[ and \] are math delimiters)
    text = text.replace("[", r"{[}")
    text = text.replace("]", r"{]}")
    return text

# ============================================================================
# ANALYSIS
# ============================================================================

def get_gold_standard_data(gold_file):
    """Load gold standard and extract configuration/projective per sentence."""
    with open(gold_file, 'r', encoding='utf-8') as f:
        gold_data = json.load(f)
    
    sentence_data = []
    
    for item in gold_data:
        gold_config = item.get('stasis', {}).get('configuration', '')
        gold_proj = item.get('stasis', {}).get('projective', {})
        
        normalized_config = normalize_configuration(gold_config)
        normalized_proj = normalize_projective(gold_proj)
        
        sentence_data.append({
            'config': normalized_config,
            'projective': normalized_proj
        })
    
    return sentence_data

def analyze_breakdown_from_evaluations(gold_file, eval_files, mode='configuration'):
    """Analyze configuration or projective breakdown using evaluation files."""
    
    # Load gold standard structure
    gold_sentence_data = get_gold_standard_data(gold_file)
    
    # Store scores by combination across runs
    run_scores = defaultdict(lambda: defaultdict(list))
    
    for eval_file in eval_files:
        run_match = re.search(r'_run(\d+)', eval_file.stem)
        run_id = f"R{run_match.group(1)}" if run_match else eval_file.stem
        
        with open(eval_file, 'r', encoding='utf-8') as f:
            eval_data = json.load(f)
        
        detailed_results = eval_data.get('detailed_results', [])
        
        if len(detailed_results) != len(gold_sentence_data):
            print(f"  ⚠️  Skipping {eval_file.name}: length mismatch")
            continue
        
        # Extract scores per sentence
        for sent_idx, result in enumerate(detailed_results):
            gold_sent = gold_sentence_data[sent_idx]
            
            if mode == 'configuration':
                score = result.get('stasis_configuration')
                combination = gold_sent['config']
            elif mode == 'projective':
                score = result.get('stasis_projective')
                combination = gold_sent['projective']
            
            # Only include if score exists and combination is not empty
            if score is not None and combination:
                run_scores[run_id][combination].append(score)
    
    # Aggregate across runs
    results = {}
    all_combinations = set()
    for run_data in run_scores.values():
        all_combinations.update(run_data.keys())
    
    # Count occurrences in gold standard
    gold_counts = defaultdict(int)
    for sent in gold_sentence_data:
        combo = sent['config'] if mode == 'configuration' else sent['projective']
        if combo:
            gold_counts[combo] += 1
    
    for combination in all_combinations:
        if not combination:
            continue
        
        # Average within each run, then across runs
        run_accuracies = []
        for run_data in run_scores.values():
            if combination in run_data:
                run_accuracies.append(statistics.mean(run_data[combination]))
        
        if run_accuracies:
            results[combination] = {
                'mean': statistics.mean(run_accuracies),
                'std': statistics.stdev(run_accuracies) if len(run_accuracies) > 1 else 0.0,
                'n': gold_counts[combination]
            }
    
    return results

def process_all_models_and_languages(data_dir, eval_dir, lang_filter=None, mode='default'):
    """Process both configuration and projective for all models using evaluation files."""
    config_results = {}
    projective_results = {}
    eval_files_by_model_lang = defaultdict(list)
    model_sizes = {}  # Track whether each model is 'small' or 'big'
    
    # Find evaluation files
    for filepath in eval_dir.glob('*_run*_evaluation.json'):
        parts = filepath.stem.split('_')
        
        # Extract language (look for 2-letter code before '_run')
        lang = None
        for i in range(len(parts) - 1, -1, -1):
            if parts[i] == 'run':
                break
            if len(parts[i]) == 2 and parts[i].isalpha():
                lang = parts[i]
                break
        
        if not lang:
            continue
        
        if lang_filter and lang != lang_filter:
            continue
        
        # Extract model name (everything before language and run)
        if mode == 'unified':
            # For unified mode: remove '_unified_XX' suffix before extracting model name
            # Format: claude_3.5_sonnet_zh_unified_zh_run1_evaluation.json
            # We want: claude_3.5_sonnet
            model_name = filepath.stem.split(f'_{lang}_unified')[0]
        else:
            model_name = filepath.stem.split(f'_{lang}_run')[0]
        
        model_key = f"{model_name}_{lang}"
        eval_files_by_model_lang[model_key].append(filepath)
        
        # For multimodal mode, detect model size from filename
        # Small models have format: model_lang_multimodal_lang_run
        # Big models have format: model_lang_multimodal_lang_run (but from baseline folder originally)
        # We'll check the parent directory structure
        if mode == 'multimodal':
            # Check if this is a small or big model by checking if a corresponding
            # file exists in the non-multimodal evaluation directories
            base_name = model_name.replace('_multimodal', '')
            
            # Small models: should have files in 2_evaluation/
            small_check = eval_dir.parent / f"{base_name}_{lang}_run1_evaluation.json"
            # Big models: should have files in 2_evaluation/baseline/
            big_check = eval_dir.parent / 'baseline' / f"{base_name}_{lang}_run1_evaluation.json"
            
            if small_check.exists():
                model_sizes[model_key] = 'small'
            elif big_check.exists():
                model_sizes[model_key] = 'big'
            else:
                # Default heuristic: check model name
                model_lower = base_name.lower()
                if 'haiku' in model_lower or 'mini' in model_lower or '7b' in model_lower:
                    model_sizes[model_key] = 'small'
                else:
                    model_sizes[model_key] = 'big'
    
    # Process each model
    for model_key, eval_files in sorted(eval_files_by_model_lang.items()):
        lang = model_key.split('_')[-1]
        gold_file = data_dir / f'gold_standard_{lang}.json'
        
        if not gold_file.exists():
            print(f"⚠️  Gold standard not found for {lang}")
            continue
        
        size_label = f" ({model_sizes.get(model_key, 'unknown')})" if mode == 'multimodal' else ""
        print(f"Processing: {model_key}{size_label} ({len(eval_files)} runs)")
        
        config_res = analyze_breakdown_from_evaluations(gold_file, eval_files, mode='configuration')
        if config_res:
            config_results[model_key] = config_res
        
        proj_res = analyze_breakdown_from_evaluations(gold_file, eval_files, mode='projective')
        if proj_res:
            projective_results[model_key] = proj_res
    
    return config_results, projective_results, model_sizes if mode == 'multimodal' else {}

# ============================================================================
# OUTPUT
# ============================================================================

def print_summary_stats(results, title, combinations):
    print("\n" + "="*70)
    print(title)
    print("="*70)
    
    for model_key in sorted(results.keys()):
        print(f"\n{model_key}:")
        print("-" * 70)
        model_results = results[model_key]
        
        for item in combinations:
            if not item:
                continue
            if item in model_results:
                stats = model_results[item]
                mean, std, n = stats['mean'] * 100, stats['std'] * 100, stats['n']
                print(f"  {item:40s}: {mean:6.2f}% ± {std:5.2f}% (n={n})")
            else:
                print(f"  {item:40s}: —")
        
        extra = set(model_results.keys()) - set(combinations)
        extra = {x for x in extra if x}
        if extra:
            print(f"\n  Additional combinations found:")
            for item in sorted(extra):
                stats = model_results[item]
                mean, std, n = stats['mean'] * 100, stats['std'] * 100, stats['n']
                print(f"  {item:40s}: {mean:6.2f}% ± {std:5.2f}% (n={n})")

def get_table_styles():
    return [
        dict(selector="th", props=[("text-align", "center"), ("background-color", "#FFFFFF"), 
                                    ("color", "#000000"), ("font-weight", "bold"),
                                    ("font-family", "Latin Modern Roman, serif"), ("font-size", "11pt"),
                                    ("border-top", "1.5px solid black"), ("border-bottom", "1px solid black"), 
                                    ("padding", "4px 8px")]),
        dict(selector="td", props=[("text-align", "center"), ("padding", "3px 8px"),
                                    ("font-family", "Latin Modern Roman, serif"), ("font-size", "10pt"),
                                    ("border", "none"), ("background-color", "#FFFFFF")]),
        dict(selector="table", props=[("border-collapse", "collapse"), ("margin", "10px auto"),
                                       ("border-top", "1.5px solid black"), ("border-bottom", "1.5px solid black"),
                                       ("background-color", "#FFFFFF")]),
        dict(selector="th.row_heading", props=[("text-align", "center"), ("font-weight", "normal"),
                                                ("font-family", "Latin Modern Roman, serif"), ("font-size", "10pt"),
                                                ("padding-left", "8px"), ("border-top", "1.5px solid black"),
                                                ("border-bottom", "1px solid black")]),
        dict(selector="td.row_heading", props=[("text-align", "left"), ("padding-left", "8px")])
    ]

def create_breakdown_tables(results, output_dir, prefix, predefined_items, mode='default', size_suffix=''):
    """Create tables for configuration or projective."""
    size_label = f" ({size_suffix})" if size_suffix else ""
    print(f"\n{'='*70}")
    print(f"GENERATING {prefix.upper()} TABLES{size_label}")
    print(f"{'='*70}")
    
    for include_std in [True, False]:
        records = []
        
        for model_key, items in results.items():
            parts = model_key.rsplit('_', 1)
            model_name, lang = (parts[0], parts[1]) if len(parts) == 2 else (model_key, "Unknown")
            model_name = sanitize_model_name(model_name)  # Sanitizar INMEDIATAMENTE
            
            all_items = [x for x in predefined_items if x]
            extra_items = sorted(set(items.keys()) - set(predefined_items))
            extra_items = [x for x in extra_items if x]
            all_items = all_items + extra_items
            
            for item in all_items:
                if item in items:
                    stats = items[item]
                    mean, std = stats['mean'] * 100, stats['std'] * 100
                    val_str = f"{mean:.1f} ± {std:.1f}" if include_std else f"{mean:.1f}"
                else:
                    val_str = "—"
                
                records.append({"Item": item, "Model": model_name, 
                               "Lang": lang.upper(), "Value": val_str})
        
        if not records: return
        
        df = pd.DataFrame(records)
        df_pivot = df.pivot(index="Item", columns=["Model", "Lang"], values="Value")
        
        ordered_items = [item for item in predefined_items if item]
        extra_items = sorted(set(df_pivot.index) - set(ordered_items))
        all_ordered = ordered_items + extra_items
        df_pivot = df_pivot.reindex([i for i in all_ordered if i in df_pivot.index]).fillna("—")
        
        suffix = "WITH_STD" if include_std else "NO_STD"
        filename_suffix = f"_{size_suffix}" if size_suffix else ""
        base_path = output_dir / f"{prefix}_breakdown_{suffix}{filename_suffix}"
        
        print(f"\n  Generating {suffix} version{size_label}...")
        
        # PNG
        styler = df_pivot.style.set_table_styles(get_table_styles()).format(na_rep="—").set_caption("")
        try:
            dfi.export(styler, f"{base_path}.png", dpi=400, table_conversion='chrome')
            print(f"    ✓ PNG: {base_path.name}.png")
        except:
            try:
                dfi.export(styler, f"{base_path}.png", dpi=400)
                print(f"    ✓ PNG: {base_path.name}.png (fallback)")
            except Exception as e:
                print(f"    ✗ PNG Error: {e}")
        
        # LaTeX
        try:
            df_latex = df_pivot.copy()
            
            # Replace em-dash with double hyphen for LaTeX
            df_latex = df_latex.replace("—", "--")
            
            # Escape row index (Item column with brackets)
            df_latex.index = [escape_latex(str(idx)) for idx in df_latex.index]
            
            # Caption y label según el modo
            if mode == 'baseline':
                caption = f"{prefix.capitalize()} Breakdown by Primitive Combination baseline"
                label = f"tab:{prefix}_breakdown_baseline"
            elif mode == 'default':
                caption = f"{prefix.capitalize()} Breakdown by Primitive Combination small"
                label = f"tab:{prefix}_breakdown_small"
            elif mode == 'unified':
                caption = f"{prefix.capitalize()} Breakdown by Primitive Combination (unified)"
                label = f"tab:{prefix}_breakdown_unified"
            elif mode == 'multimodal':
                caption = f"{prefix.capitalize()} Breakdown by Primitive Combination (multimodal)"
                label = f"tab:{prefix}_breakdown_multimodal"
            else:
                caption = f"{prefix.capitalize()} Breakdown by Primitive Combination"
                label = f"tab:{prefix}_breakdown"
            
            # Add size label to caption and label if present
            if size_suffix:
                caption += f" {size_label}"
                label += f"_{size_suffix}"
            
            if include_std:
                caption += " (with standard deviation)"
                label += "_std"
            
            latex_str = df_latex.to_latex(
                caption=caption, 
                label=label,
                column_format="l" + "c" * len(df_latex.columns), 
                multirow=True,
                multicolumn=True, 
                escape=False, 
                position='htbp'
            )
            
            # Convert to two-column format (table*)
            latex_str = latex_str.replace(r'\begin{table}', r'\begin{table*}')
            latex_str = latex_str.replace(r'\end{table}', r'\end{table*}')
            latex_str = latex_str.replace(
                r'\begin{table*}[htbp]',
                r'\begin{table*}[htbp]' + '\n' + r'\centering' + '\n' + 
                r'\small' + '\n' + r'\setlength{\tabcolsep}{3pt}'
            )
            
            # Mejorar el formato LaTeX
            latex_str = latex_str.replace(r'\toprule', r'\hline\hline')
            latex_str = latex_str.replace(r'\midrule', r'\hline')
            latex_str = latex_str.replace(r'\bottomrule', r'\hline\hline')
            
            # Cambiar {r} a {c} para centrar nombres de modelos
            latex_str = latex_str.replace(r'\multicolumn{3}{r}', r'\multicolumn{3}{c}')
            
            # Quitar "Model &" y "Lang &" pero mantener el resto de las líneas
            latex_str = latex_str.replace('Model & ', ' & ')
            latex_str = latex_str.replace('Lang & ', ' & ')
            
            # Quitar la línea vacía de "Item &  &  &  ..."
            lines = latex_str.split('\n')
            filtered_lines = []
            for line in lines:
                # Saltar solo la línea que es "Item &  &  &  ..." (sin contenido real)
                if line.strip().startswith('Item &') and line.count('&') > 2:
                    # Verificar que solo tiene espacios vacíos
                    parts = line.split('&')[1:]  # Todo después de "Item &"
                    if all(p.strip() == '' or p.strip() == '\\\\' for p in parts):
                        continue
                filtered_lines.append(line)
            
            latex_str = '\n'.join(filtered_lines)
            
            with open(f"{base_path}.tex", 'w', encoding='utf-8') as f:
                f.write(latex_str)
            print(f"    ✓ LaTeX: {base_path.name}.tex")
        except Exception as e:
            print(f"    ✗ LaTeX Error: {e}")

# ============================================================================
# MAIN
# ============================================================================

def main():
    SCRIPT_DIR = Path(__file__).resolve().parent
    DATA_DIR = SCRIPT_DIR / 'data'
    EVAL_DIR = SCRIPT_DIR / '2_evaluation'
    BREAKDOWN_DIR = SCRIPT_DIR / '7_stasis_breakdown'
    
    args = sys.argv[1:]
    mode = 'default'
    
    # --- LÓGICA DE SELECCIÓN DE MODO ---

    # 1. Modo Baseline
    if '--baseline' in args or '-baseline' in args:
        if '--baseline' in args: args.remove('--baseline')
        if '-baseline' in args: args.remove('-baseline')
        EVAL_DIR = EVAL_DIR / 'baseline'
        BREAKDOWN_DIR = BREAKDOWN_DIR / 'baseline'
        mode = 'baseline'
        print(f"[BASELINE MODE] Reading from: {EVAL_DIR}")
    
    # 2. Modo Unified
    elif '--unified' in args or '-unified' in args:
        if '--unified' in args: args.remove('--unified')
        if '-unified' in args: args.remove('-unified')
        EVAL_DIR = EVAL_DIR / 'unified'
        BREAKDOWN_DIR = BREAKDOWN_DIR / 'unified'
        mode = 'unified'
        print(f"[UNIFIED MODE] Reading from: {EVAL_DIR}")

    # 3. Modo Multimodal (REPLICADO)
    elif '--multimodal' in args or '-multimodal' in args:
        if '--multimodal' in args: args.remove('--multimodal')
        if '-multimodal' in args: args.remove('-multimodal')
        EVAL_DIR = EVAL_DIR / 'multimodal'
        BREAKDOWN_DIR = BREAKDOWN_DIR / 'multimodal'
        mode = 'multimodal'
        print(f"[MULTIMODAL MODE] Reading from: {EVAL_DIR}")
    
    # Modo por defecto
    else:
        print(f"[DEFAULT MODE] Reading from: {EVAL_DIR}")

    # --- PROCESAMIENTO ---

    if not EVAL_DIR.exists() or not DATA_DIR.exists():
        print(f"Error: Required directories not found")
        print(f"  EVAL_DIR: {EVAL_DIR} (exists: {EVAL_DIR.exists()})")
        print(f"  DATA_DIR: {DATA_DIR} (exists: {DATA_DIR.exists()})")
        return
    
    # Manejo de filtro de idioma (si queda algún argumento después de los flags)
    lang_filter = None
    view_only = False
    
    if args:
        lang_filter = args[0].lower()
        view_only = True
        print(f"Language filter: {lang_filter.upper()}")
        print("View-only mode: No files will be generated\n")
    
    print("="*70)
    print("STASIS BREAKDOWN ANALYSIS (Configuration + Projective) - F1 BASED")
    print("="*70)
    if not view_only:
        print(f"Output directory: {BREAKDOWN_DIR}\n")
    
    # Procesar archivos de evaluación en la carpeta seleccionada
    config_results, proj_results, model_sizes = process_all_models_and_languages(DATA_DIR, EVAL_DIR, lang_filter, mode)
    
    if not config_results and not proj_results:
        print("\n⚠️  No results generated")
        if lang_filter:
            print(f"    No data found for language: {lang_filter}")
        return
    
    # For multimodal mode, separate results by model size
    if mode == 'multimodal' and model_sizes:
        config_results_small = {k: v for k, v in config_results.items() if model_sizes.get(k) == 'small'}
        config_results_big = {k: v for k, v in config_results.items() if model_sizes.get(k) == 'big'}
        proj_results_small = {k: v for k, v in proj_results.items() if model_sizes.get(k) == 'small'}
        proj_results_big = {k: v for k, v in proj_results.items() if model_sizes.get(k) == 'big'}
        
        print(f"\nModel size distribution:")
        print(f"  Small models: {len(config_results_small)}")
        print(f"  Big models: {len(config_results_big)}")
    
    # Preparar combinaciones para la visualización
    all_proj_combinations = set()
    for model_results in proj_results.values():
        all_proj_combinations.update(model_results.keys())
    all_proj_combinations = {x for x in all_proj_combinations if x}
    all_proj_combinations = sorted(all_proj_combinations)
    
    # Mostrar estadísticas en consola
    if config_results:
        print_summary_stats(config_results, "CONFIGURATION BREAKDOWN (F1)", CONFIG_COMBINATIONS)
    if proj_results:
        print_summary_stats(proj_results, "PROJECTIVE BREAKDOWN (F1)", all_proj_combinations)
    
    # Generar archivos y tablas si no es modo view-only
    if not view_only:
        BREAKDOWN_DIR.mkdir(exist_ok=True, parents=True)
        
        if config_results:
            with open(BREAKDOWN_DIR / 'configuration_breakdown_summary.json', 'w', encoding='utf-8') as f:
                json.dump(config_results, f, indent=2, ensure_ascii=False, default=float)
            print(f"\n✅ Configuration summary saved")
        
        if proj_results:
            with open(BREAKDOWN_DIR / 'projective_breakdown_summary.json', 'w', encoding='utf-8') as f:
                json.dump(proj_results, f, indent=2, ensure_ascii=False, default=float)
            print(f"✅ Projective summary saved")
        
        # Generate tables - separate by size for multimodal mode
        if mode == 'multimodal' and model_sizes:
            # Small models
            if config_results_small:
                create_breakdown_tables(config_results_small, BREAKDOWN_DIR, "configuration", 
                                      CONFIG_COMBINATIONS, mode=mode, size_suffix='small')
            if proj_results_small:
                create_breakdown_tables(proj_results_small, BREAKDOWN_DIR, "projective", 
                                      all_proj_combinations, mode=mode, size_suffix='small')
            
            # Big models
            if config_results_big:
                create_breakdown_tables(config_results_big, BREAKDOWN_DIR, "configuration", 
                                      CONFIG_COMBINATIONS, mode=mode, size_suffix='big')
            if proj_results_big:
                create_breakdown_tables(proj_results_big, BREAKDOWN_DIR, "projective", 
                                      all_proj_combinations, mode=mode, size_suffix='big')
        else:
            # Other modes: generate single table as before
            if config_results:
                create_breakdown_tables(config_results, BREAKDOWN_DIR, "configuration", 
                                      CONFIG_COMBINATIONS, mode=mode)
            if proj_results:
                create_breakdown_tables(proj_results, BREAKDOWN_DIR, "projective", 
                                      all_proj_combinations, mode=mode)
        
        print(f"\n{'='*70}")
        print("✅ Analysis complete!")
        print(f"{'='*70}")
        print("Generated files:")
        if config_results:
            print(f"  Configuration breakdown in: {BREAKDOWN_DIR}")
        if proj_results:
            print(f"  Projective breakdown in: {BREAKDOWN_DIR}")
        
        if mode == 'multimodal' and model_sizes:
            print(f"\n  Multimodal tables generated separately for small and big models:")
            if config_results_small:
                print(f"    - configuration_breakdown_*_small.png/tex")
            if config_results_big:
                print(f"    - configuration_breakdown_*_big.png/tex")
            if proj_results_small:
                print(f"    - projective_breakdown_*_small.png/tex")
            if proj_results_big:
                print(f"    - projective_breakdown_*_big.png/tex")
        
        print(f"{'='*70}")
    else:
        print(f"\n{'='*70}")
        print("✅ View-only mode complete!")
        print("No files were generated. Run without language argument to generate files.")
        print(f"{'='*70}")

if __name__ == "__main__":
    main()
#!/usr/bin/env python3
"""
Generate comparison plots and LaTeX tables from evaluation results.
FIXED: Handles double suffixes (e.g., _es_es) by stripping recursively.
"""

import json
import sys
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

# --- VISUALIZATION CONFIG ---
PRETTY_NAMES = {
    'deepseek_r1_distill_qwen_14b': 'DeepSeek-R1-Distill-Qwen-14B',
    'qwen2.5_14b_instruct': 'Qwen2.5-14B-Instruct',
    'gemma_3_12b_it': 'Gemma-3-12B-IT'
}

LANG_DISPLAY = {
    'ES': 'Spanish',
    'EU': 'Basque',
    'ZH': 'Chinese'
}

def load_summary(summary_file):
    if not summary_file.exists():
        print(f"Error: {summary_file} not found.")
        return {}
    with open(summary_file, 'r') as f:
        return json.load(f)

def get_safe_score(metrics, component):
    if component not in metrics: return None
    comp_data = metrics[component]
    has_data = comp_data.get('n_contributing', 0) > 0 or comp_data.get('total', 0) > 0
    if has_data: return comp_data['mean'] * 100
    return 0.0

# --- LÓGICA DE DETECCIÓN (CORREGIDA PARA _es_es) ---

def parse_model_key_dynamic(key):
    """
    Elimina sufijos de idioma recursivamente.
    Maneja claves como 'model_es_es' eliminando ambos 'es'.
    """
    # 1. Normalizar
    clean_key = key.lower().strip().replace('-', '_')
    parts = clean_key.split('_')
    
    lang = 'UNK'
    
    # Lista de sufijos conocidos
    suffixes = ['es', 'spa', 'eu', 'eus', 'zh', 'chi', 'zh-cn']
    
    # BUCLE WHILE: Mientras la última parte sea un idioma, quítala.
    # Esto convierte 'model_es_es' -> 'model_es' -> 'model'
    while parts and parts[-1] in suffixes:
        last_part = parts.pop() # Elimina el ultimo elemento
        
        # Detectamos idioma basado en lo que acabamos de quitar
        if last_part in ['es', 'spa']: lang = 'ES'
        elif last_part in ['eu', 'eus']: lang = 'EU'
        elif last_part in ['zh', 'chi', 'zh-cn']: lang = 'ZH'
    
    # Reconstruir el nombre base con lo que quedó
    base_name = "_".join(parts)
                
    return base_name, lang

def format_model_name(base_name):
    if base_name in PRETTY_NAMES:
        return PRETTY_NAMES[base_name]
    return base_name.replace('_', '-').title()

# --- PROCESAMIENTO ---

def calculate_surface_sem_scores(metrics):
    surface_comps = ['figure', 'ground', 'spatial_predicate', 'spatial_markers']
    sem_comps = ['dynamicity', 'stasis_configuration', 'stasis_projective']

    surface_vals = [get_safe_score(metrics, c) for c in surface_comps]
    surface_vals = [v for v in surface_vals if v is not None]

    sem_vals = [get_safe_score(metrics, c) for c in sem_comps]
    sem_vals = [v for v in sem_vals if v is not None]
    
    return {
        'surface': np.mean(surface_vals) if surface_vals else None,
        'sem': np.mean(sem_vals) if sem_vals else None
    }

def consolidate_data_robust(data):
    consolidated = {}
    print("\n--- INICIO DEPURACIÓN DE NOMBRES ---")
    for key, metrics in data.items():
        base_model, lang = parse_model_key_dynamic(key)
        
        # DEBUG: Verás que ahora el Base ya no tiene '_es' al final
        print(f"Original: '{key}' \t-> Base: '{base_model}' \t| Lang: {lang}")
        
        if base_model not in consolidated:
            consolidated[base_model] = {}
        
        consolidated[base_model][lang] = calculate_surface_sem_scores(metrics)
    
    print("--- FIN DEPURACIÓN ---\n")
    print(f"Total familias de modelos detectadas: {len(consolidated)}")
    return consolidated

# --- PLOTS & TABLAS ---

def plot_semantic_vs_surface_simple(data, output_dir):
    consolidated = consolidate_data_robust(data) 
    n_models = len(consolidated)
    if n_models == 0: return

    n_cols = 3
    n_rows = (n_models + n_cols - 1) // n_cols
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 5*n_rows), sharey=True)
    if n_rows == 1 and n_cols == 1: axes = np.array([axes])
    axes_flat = np.array(axes).flatten()
    
    sorted_models = sorted(consolidated.keys())

    for idx, base_model in enumerate(sorted_models):
        if idx >= len(axes_flat): break
        ax = axes_flat[idx]
        model_data = consolidated[base_model]
        languages = sorted(model_data.keys())
        
        x = np.arange(len(languages))
        width = 0.35
        
        surface = [model_data[l]['surface'] if model_data[l]['surface'] is not None else 0 for l in languages]
        sem = [model_data[l]['sem'] if model_data[l]['sem'] is not None else 0 for l in languages]
        
        ax.bar(x - width/2, surface, width, label='Surface', color='#2E86AB')
        ax.bar(x + width/2, sem, width, label='Semantic', color='#F18F01')
        
        display_name = format_model_name(base_model)
        ax.set_title(display_name, fontsize=11, fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels([LANG_DISPLAY.get(l, l) for l in languages])
        ax.set_ylim(0, 105)
        ax.grid(axis='y', alpha=0.3)
        if idx == 0: ax.legend(loc='lower right')
    
    for idx in range(n_models, len(axes_flat)): axes_flat[idx].set_visible(False)
    plt.tight_layout()
    plt.savefig(output_dir / 'semantic_vs_surface.png', dpi=150)
    plt.close()

def plot_per_model_detailed(data, output_dir):
    components = ['figure', 'ground', 'spatial_predicate', 'spatial_markers', 
                  'dynamicity', 'stasis_configuration', 'stasis_projective']
    labels = ['Fig', 'Gnd', 'Pred', 'Mark', 'Dyn', 'Conf', 'Proj']
    
    for key, metrics in data.items():
        scores = []
        for comp in components:
            val = get_safe_score(metrics, comp)
            scores.append(val if val is not None else 0.0)
            
        fig, ax = plt.subplots(figsize=(8, 5))
        colors = ['#2E86AB'] * 4 + ['#F18F01'] * 3 
        bars = ax.bar(labels, scores, color=colors, alpha=0.85)
        ax.bar_label(bars, fmt='%.1f', padding=3)
        ax.set_ylim(0, 115)
        ax.set_ylabel('Accuracy (%)')
        
        base, lang = parse_model_key_dynamic(key)
        pretty_base = format_model_name(base)
        ax.set_title(f'{pretty_base} ({LANG_DISPLAY.get(lang, lang)})', fontweight='bold')
        ax.axvline(x=3.5, color='gray', linestyle=':', alpha=0.5)
        plt.tight_layout()
        safe_name = key.replace('.', '').replace(' ', '_')
        plt.savefig(output_dir / f'analysis_{safe_name}.png', dpi=100)
        plt.close()

def generate_consolidated_table(data, output_dir):
    consolidated = {}
    for key, metrics in data.items():
        base_model, lang = parse_model_key_dynamic(key)
        if base_model not in consolidated: consolidated[base_model] = {}
        consolidated[base_model][lang] = calculate_surface_sem_scores(metrics)

    models = sorted(consolidated.keys())
    languages = ['ES', 'EU', 'ZH']
    
    # Detectar el modo basado en el output_dir
    mode_suffix = ""
    if "baseline" in str(output_dir):
        mode_suffix = "_baseline"
    elif "small" in str(output_dir) or "unified" in str(output_dir):
        mode_suffix = "_small"
    elif "multimodal" in str(output_dir):
        mode_suffix = "_multimodal"
    
    # Determinar el título del caption
    caption_suffix = ""
    if mode_suffix == "_baseline":
        caption_suffix = " baseline"
    elif mode_suffix == "_small":
        caption_suffix = " small models"
    elif mode_suffix == "_multimodal":
        caption_suffix = " multimodal"
    
    lines = [
        r"\begin{table}[t]", 
        r"\centering", 
        r"\resizebox{\linewidth}{!}{", 
        r"\setlength{\tabcolsep}{3pt}",
        f"\\begin{{tabular}}{{l{'cc' * len(languages)}}}", 
        r"\toprule"
    ]
    
    header = r"\multirow{2}{*}{\textbf{Model}}"
    for lang in languages: 
        header += f" & \\multicolumn{{2}}{{c}}{{\\textbf{{{LANG_DISPLAY.get(lang, lang)}}}}}"
    lines.append(header + r" \\")
    
    cmid = []
    for i in range(len(languages)):
        s, e = 2 + (i * 2), 3 + (i * 2)
        cmid.append(f"\\cmidrule(lr){{{s}-{e}}}")
    lines.append(" ".join(cmid))
    
    lines.append("".join([r" & \textit{Surface} & \textit{Sem}" for _ in languages]) + r" \\ \midrule")
    
    for base_model in models:
        display_name = format_model_name(base_model).replace('_', r'\_')
        row = f"\\textbf{{{display_name}}}"
        
        for lang in languages:
            metrics = consolidated[base_model].get(lang)
            if metrics:
                s_val = f"{metrics['surface']:.1f}" if metrics['surface'] is not None else "-"
                sem_val = f"{metrics['sem']:.1f}" if metrics['sem'] is not None else "-"
                row += f" & {s_val} & {sem_val}"
            else:
                row += " & - & -"
        lines.append(row + r" \\")
        
    lines.extend([
        r"\bottomrule", r"\end{tabular}", r"}", 
        f"\\caption{{Surface vs Semantic accuracy{caption_suffix} (\\%).}}", 
        f"\\label{{tab:sem_gram{mode_suffix}}}", r"\end{table}"
    ])
    
    with open(output_dir / 'semantic_vs_surface.tex', 'w') as f:
        f.write('\n'.join(lines))
    print(f"Table saved to {output_dir / 'semantic_vs_surface.tex'}")

def main():
    # Configuración de rutas base
    SCRIPT_DIR = Path(__file__).resolve().parent
    EVAL_DIR = SCRIPT_DIR / '2_evaluation'
    OUTPUT_DIR = SCRIPT_DIR / '6_grammar_vs_semantic'
    
    args = sys.argv[1:]
    
    # --- LÓGICA DE SELECCIÓN DE MODO ---

    # 1. Modo Baseline
    if '--baseline' in args or '-baseline' in args:
        if '--baseline' in args: args.remove('--baseline')
        if '-baseline' in args: args.remove('-baseline')
        EVAL_DIR = EVAL_DIR / 'baseline'
        OUTPUT_DIR = OUTPUT_DIR / 'baseline'
        print(f"[BASELINE MODE] Reading from: {EVAL_DIR}")
    
    # 2. Modo Unified
    elif '--unified' in args or '-unified' in args:
        if '--unified' in args: args.remove('--unified')
        if '-unified' in args: args.remove('-unified')
        EVAL_DIR = EVAL_DIR / 'unified'
        OUTPUT_DIR = OUTPUT_DIR / 'unified'
        print(f"[UNIFIED MODE] Reading from: {EVAL_DIR}")

    # 3. Modo Multimodal (REPLICADO)
    elif '--multimodal' in args or '-multimodal' in args:
        if '--multimodal' in args: args.remove('--multimodal')
        if '-multimodal' in args: args.remove('-multimodal')
        EVAL_DIR = EVAL_DIR / 'multimodal'
        OUTPUT_DIR = OUTPUT_DIR / 'multimodal'
        print(f"[MULTIMODAL MODE] Reading from: {EVAL_DIR}")
    
    # Modo por defecto
    else:
        print(f"[DEFAULT MODE] Reading from: {EVAL_DIR}")

    # --- PROCESAMIENTO ---

    SUMMARY_FILE = EVAL_DIR / 'evaluation_summary.json'
    
    # Crear carpeta de salida (incluyendo subcarpetas de modo)
    OUTPUT_DIR.mkdir(exist_ok=True, parents=True)
    
    if not SUMMARY_FILE.exists():
        print(f"Error: {SUMMARY_FILE} no encontrado.")
        print("Corre primero el script de evaluación con el flag correspondiente.")
        return

    data = load_summary(SUMMARY_FILE)
    if data:
        print(f"Generando visualizaciones en: {OUTPUT_DIR}...")
        
        # 1. Gráfico comparativo general (Surface vs Semántico)
        plot_semantic_vs_surface_simple(data, OUTPUT_DIR)
        
        # 2. Gráficos detallados por cada modelo/idioma
        plot_per_model_detailed(data, OUTPUT_DIR)
        
        # 3. Tabla LaTeX consolidada
        generate_consolidated_table(data, OUTPUT_DIR)
        
        print(f"\n✅ Done! Check results in: {OUTPUT_DIR}")
    else:
        print("No se encontraron datos para procesar en el archivo summary.")
        
if __name__ == "__main__":
    main()
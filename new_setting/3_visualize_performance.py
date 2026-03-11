#!/usr/bin/env python3
"""
Generate evaluation tables (LaTeX & PNG).
- Baseline/Small: Groups by Language (Top) and Model (Bottom).
- Multimodal: Groups by Model (Top) and Language (Bottom) to save space.
- Names: Haiku, GPT-mini, Qwen-7B.
- Position: [htbp].
"""

import json
import re
import sys
import pandas as pd
import dataframe_image as dfi
from pathlib import Path

# ============================================================================
# CONFIGURATION
# ============================================================================

COMPONENTS = [
    ('figure', 'Figure'),
    ('ground', 'Ground'),
    ('spatial_predicate', 'Predicate'),
    ('spatial_markers', 'Markers'),
    ('dynamicity', 'Dynamicity'),
    ('stasis_configuration', 'Configuration'),
    ('stasis_projective', 'Projective')
]

LANG_DISPLAY = {'ES': 'Spanish', 'EU': 'Basque', 'ZH': 'Chinese'}
LANG_ORDER = ['ES', 'EU', 'ZH']

# Orden de preferencia para modelos
MODEL_ORDER_PREFERENCE = ['Claude', 'Haiku', 'GPT-4o', 'GPT-mini', 'Qwen', 'Qwen-7B']

# ============================================================================
# UTILS
# ============================================================================

def load_evaluation_summary(summary_file):
    with open(summary_file, 'r', encoding='utf-8') as f:
        return json.load(f)

def parse_model_key(model_key):
    valid_langs = ['es', 'eu', 'zh', 'en']
    valid_suffixes = ['unified', 'multimodal', 'baseline']
    parts = model_key.split('_')
    detected_lang = None
    while parts and (parts[-1] in valid_langs or parts[-1] in valid_suffixes):
        if parts[-1] in valid_langs:
            detected_lang = parts[-1]
        parts.pop()
    if detected_lang:
        return "_".join(parts), detected_lang
    return model_key, "Unknown"

def sanitize_model_name(model_name):
    model_mapping = {
        'claude_3.5_sonnet': 'Claude',
        'claude_3.5_haiku': 'Haiku',
        'gpt_4o': 'GPT-4o',
        'gpt_4o_mini': 'GPT-mini',
        'qwen2.5_vl_72b_instruct': 'Qwen',
        'qwen2.5_vl_7b_instruct': 'Qwen-7B',
        'qwen_2.5_vl_72b_instruct': 'Qwen',
        'qwen_2.5_vl_7b_instruct': 'Qwen-7B',
    }
    normalized = model_name.lower()
    return model_mapping.get(normalized, model_name.replace('_', r'\_'))

def get_styles():
    return [
        dict(selector="th", props=[("text-align", "center"), ("background-color", "#FFFFFF"), 
                                  ("font-family", "serif"), ("font-size", "11pt"), 
                                  ("border-top", "1.5px solid black"), ("border-bottom", "1px solid black"), ("padding", "4px 8px")]),
        dict(selector="td", props=[("text-align", "center"), ("padding", "3px 8px"), ("font-family", "serif"), 
                                  ("font-size", "10pt"), ("background-color", "#FFFFFF")]),
        dict(selector="table", props=[("border-collapse", "collapse"), ("border-top", "1.5px solid black"), ("border-bottom", "1.5px solid black")])
    ]

# ============================================================================
# TABLE GENERATOR
# ============================================================================

def create_overall_grouped_tables(summary_data, output_dir, mode='default'):
    print(f"\nGenerating Tables for Mode: {mode}...")
    
    for include_std in [True, False]:
        records = []
        for model_key, metrics in summary_data.items():
            model_name, lang = parse_model_key(model_key)
            model_display = sanitize_model_name(model_name)
            if not lang: continue
            
            for comp_key, comp_name in COMPONENTS:
                if comp_key in metrics:
                    mean = metrics[comp_key]['mean']
                    std = metrics[comp_key]['std']
                    val_str = f"{mean*100:.1f} ± {std*100:.1f}" if include_std else f"{mean*100:.1f}"
                else:
                    val_str = "—"
                records.append({"Model": model_display, "Lang": lang.upper(), "Component": comp_name, "Value": val_str})

        if not records: continue
        df = pd.DataFrame(records)

        # --- LÓGICA DE PIVOT SEGÚN EL MODO ---
        if mode == 'multimodal':
            # Estructura anterior compacta: Modelo (Top) -> Idioma (Bottom)
            df_pivot = df.pivot_table(index="Component", columns=["Model", "Lang"], values="Value", aggfunc='first')
            existing_models = [m for m in MODEL_ORDER_PREFERENCE if m in df_pivot.columns.levels[0]]
            df_pivot = df_pivot.reindex(columns=existing_models, level=0)
            df_pivot = df_pivot.reindex(columns=LANG_ORDER, level=1)
        else:
            # Estructura estándar: Idioma (Top) -> Modelo (Bottom)
            df_pivot = df.pivot_table(index="Component", columns=["Lang", "Model"], values="Value", aggfunc='first')
            existing_langs = [l for l in LANG_ORDER if l in df_pivot.columns.levels[0]]
            df_pivot = df_pivot.reindex(columns=existing_langs, level=0)
            existing_models = [m for m in MODEL_ORDER_PREFERENCE if m in df_pivot.columns.levels[1]]
            df_pivot = df_pivot.reindex(columns=existing_models, level=1)

        df_pivot = df_pivot.reindex([c[1] for c in COMPONENTS])

        suffix = "WITH_STD" if include_std else "NO_STD"

        # --- PNG ---
        png_path = output_dir / f"OVERALL_GROUPED_{suffix}.png"
        try:
            styler = df_pivot.style.set_table_styles(get_styles()).format(na_rep="—")
            dfi.export(styler, str(png_path), dpi=300)
        except: pass

        # --- LATEX ---
        tex_path = output_dir / f"OVERALL_GROUPED_{suffix}.tex"
        metrics_desc = "Figure/Ground: Levenshtein similarity; Predicate/Markers: avg. Levenshtein/type match; Dynamicity: accuracy; Configuration/Projective: F1-score."
        
        if mode == 'baseline': caption = f"Overall baseline (\\%). {metrics_desc}"; label = "tab:overall_baseline"
        elif mode == 'multimodal': caption = f"Evaluation Performance by Component (multimodal) (\\%). {metrics_desc}"; label = "tab:multimodal_overall"
        else: caption = f"Overall small (\\%). {metrics_desc}"; label = "tab:overall_small"
        
        if include_std: caption += " (with standard deviation)"; label += "_std"

        # Calcular estructura de columnas
        if mode == 'multimodal':
            top_level_items = [m for m in MODEL_ORDER_PREFERENCE if m in df_pivot.columns.levels[0]]
            sub_level_items = {m: df_pivot[m].columns.tolist() for m in top_level_items}
        else:
            top_level_items = [l for l in LANG_ORDER if l in df_pivot.columns.levels[0]]
            sub_level_items = {l: df_pivot[l].columns.tolist() for l in top_level_items}
        
        total_cols = sum(len(items) for items in sub_level_items.values())
        
        latex_lines = [
            r"\begin{table*}[htbp]", r"\centering", r"\small", r"\setlength{\tabcolsep}{3pt}",
            f"\\caption{{{caption}}}", f"\\label{{{label}}}",
            f"\\begin{{tabular}}{{l" + "c" * total_cols + "}", r"\hline\hline"
        ]

        # Fila Superior
        top_row = " & "
        lang_headers = []
        for item in top_level_items:
            n = len(sub_level_items[item])
            display_name = LANG_DISPLAY.get(item, item) if mode != 'multimodal' else item
            lang_headers.append(f"\\multicolumn{{{n}}}{{c}}{{\\textbf{{{display_name}}}}}")
        top_row += " & ".join(lang_headers) + r" \\"
        latex_lines.append(top_row)

        # Cmidrules
        cmidrules = []
        curr = 2
        for item in top_level_items:
            n = len(sub_level_items[item])
            cmidrules.append(f"\\cmidrule(lr){{{curr}-{curr + n - 1}}}")
            curr += n
        latex_lines.append(" ".join(cmidrules))

        # Fila Inferior
        sub_row = " & "
        sub_headers = []
        for item in top_level_items:
            for sub in sub_level_items[item]:
                sub_headers.append(sub)
        sub_row += " & ".join(sub_headers) + r" \\"
        latex_lines.append(sub_row)
        latex_lines.append(r"\hline")

        # Datos
        for comp in df_pivot.index:
            row_vals = [comp]
            for item in top_level_items:
                for sub in sub_level_items[item]:
                    row_vals.append(df_pivot[item].loc[comp, sub])
            latex_lines.append(" & ".join(map(str, row_vals)) + r" \\")

        latex_lines.extend([r"\hline\hline", r"\end{tabular}", r"\end{table*}"])
        
        with open(tex_path, 'w', encoding='utf-8') as f:
            f.write("\n".join(latex_lines))
        print(f"  ✓ LaTeX: {tex_path.name}")

# ============================================================================
# MAIN
# ============================================================================

def main():
    SCRIPT_DIR = Path(__file__).resolve().parent
    EVAL_DIR = SCRIPT_DIR / '2_evaluation'
    TABLE_DIR = SCRIPT_DIR / '3_performance_tables'
    
    args = sys.argv[1:]
    mode = 'default'
    if '--baseline' in args or '-baseline' in args:
        EVAL_DIR /= 'baseline'; TABLE_DIR /= 'baseline'; mode = 'baseline'
    elif '--multimodal' in args or '-multimodal' in args:
        EVAL_DIR /= 'multimodal'; TABLE_DIR /= 'multimodal'; mode = 'multimodal'
    elif '--unified' in args or '-unified' in args:
        EVAL_DIR /= 'unified'; TABLE_DIR /= 'unified'; mode = 'unified'

    summary_file = EVAL_DIR / 'evaluation_summary.json'
    if summary_file.exists():
        TABLE_DIR.mkdir(parents=True, exist_ok=True)
        create_overall_grouped_tables(load_evaluation_summary(summary_file), TABLE_DIR, mode=mode)
    else:
        print(f"Error: No se encontró {summary_file}")

if __name__ == "__main__":
    main()
#!/usr/bin/env python3
"""
Compare multimodal vs text-only evaluation results and generate difference tables.
Uses the same structure as the table generation script.
Modified to look in different locations for small vs big models.
Now includes DETAILED breakdown comparison tables for stasis components.
"""

import json
import re
import sys
import pandas as pd
import dataframe_image as dfi
from pathlib import Path
import statistics

# ============================================================================
# CONFIGURATION
# ============================================================================

# All components for comparison (summary table)
COMPONENTS = [
    # ('figure', 'Figure'),
    # ('ground', 'Ground'),
    # ('spatial_predicate', 'Predicate'),
    # ('spatial_markers', 'Markers'),
    # ('dynamicity', 'Dynamicity'),
    ('stasis_configuration', 'Configuration'),
    ('stasis_projective', 'Projective')
]

# Predefined combinations for detailed breakdown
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

# ============================================================================
# UTILS
# ============================================================================

def load_evaluation_summary(summary_file):
    with open(summary_file, 'r', encoding='utf-8') as f:
        return json.load(f)

def load_breakdown_summary(breakdown_file):
    """Load breakdown summary JSON (configuration or projective)."""
    with open(breakdown_file, 'r', encoding='utf-8') as f:
        return json.load(f)

def parse_model_key(model_key):
    """
    Limpia el nombre del modelo y detecta el idioma, manejando sufijos repetidos.
    Ej: 'Qwen_es_es' -> ('Qwen', 'es')
    Ej: 'claude_3.5_sonnet_zh_unified_zh' -> ('claude_3.5_sonnet', 'zh')
    """
    valid_langs = ['es', 'eu', 'zh', 'en']
    valid_suffixes = ['unified', 'multimodal', 'baseline']
    parts = model_key.split('_')
    detected_lang = None
    
    # PRIMERO: consumir idiomas y sufijos mezclados desde el final
    # Seguir eliminando mientras sean idiomas O sufijos válidos
    while parts and (parts[-1] in valid_langs or parts[-1] in valid_suffixes):
        if parts[-1] in valid_langs:
            detected_lang = parts[-1]  # Guardar el último idioma encontrado
        parts.pop()
    
    if detected_lang:
        clean_name = "_".join(parts)
        return clean_name, detected_lang
        
    return model_key, "Unknown"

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
    # Protect brackets using curly braces
    text = text.replace("[", r"{[}")
    text = text.replace("]", r"{]}")
    return text

# ============================================================================
# STYLES
# ============================================================================

def get_styles():
    """Estilos CSS para dataframe_image - estilo limpio tipo LaTeX."""
    styles = [
        # Cabeceras generales
        dict(selector="th", props=[
            ("text-align", "center"), 
            ("background-color", "#FFFFFF"),
            ("color", "#000000"), 
            ("font-weight", "bold"),
            ("font-family", "Latin Modern Roman, Computer Modern, Times New Roman, serif"),
            ("font-size", "11pt"),
            ("border-top", "1.5px solid black"),
            ("border-bottom", "1px solid black"),
            ("padding", "4px 8px")
        ]),
        # Celdas de datos
        dict(selector="td", props=[
            ("text-align", "center"), 
            ("padding", "3px 8px"),
            ("font-family", "Latin Modern Roman, Computer Modern, Times New Roman, serif"),
            ("font-size", "10pt"),
            ("border", "none"),
            ("background-color", "#FFFFFF")
        ]),
        # Borde superior e inferior de la tabla completa
        dict(selector="table", props=[
            ("border-collapse", "collapse"),
            ("margin", "10px auto"),
            ("border-top", "1.5px solid black"),
            ("border-bottom", "1.5px solid black"),
            ("background-color", "#FFFFFF")
        ]),
        # Primera columna (nombres de componentes) centrada
        dict(selector="th.row_heading", props=[
            ("text-align", "center"),
            ("font-weight", "normal"),
            ("font-family", "Latin Modern Roman, Computer Modern, Times New Roman, serif"),
            ("font-size", "10pt"),
            ("padding-left", "8px"),
            ("border-top", "1.5px solid black"),
            ("border-bottom", "1px solid black")
        ]),
        dict(selector="td.row_heading", props=[
            ("text-align", "left"),
            ("padding-left", "8px")
        ])
    ]
    return styles

def color_differences(val):
    """Color code differences: green for positive, red for negative."""
    try:
        # Extract numeric value from string like "+5.2" or "-3.1"
        if isinstance(val, str):
            val = val.replace('+', '').replace('—', '')
        numeric_val = float(val)
        
        if numeric_val > 5:
            return 'color: #006400; font-weight: bold'  # Dark green for significant improvement
        elif numeric_val > 0:
            return 'color: #228B22'  # Green for improvement
        elif numeric_val < -5:
            return 'color: #8B0000; font-weight: bold'  # Dark red for significant degradation
        elif numeric_val < 0:
            return 'color: #DC143C'  # Red for degradation
        else:
            return 'color: #000000'  # Black for no change
    except:
        return 'color: #000000'

# ============================================================================
# TABLE GENERATION - SUMMARY
# ============================================================================

def create_comparison_table(multimodal_data, textonly_data, output_dir, size_suffix=""):
    """
    Crea tabla de comparación usando la misma estructura que el script original.
    size_suffix: "" (all), "small", or "big"
    """
    size_label = f" ({size_suffix})" if size_suffix else ""
    print(f"\nGenerating Summary Comparison Table{size_label}...")
    
    records = []

    # 1. Extraer todos los datos y calcular diferencias
    for model_key in multimodal_data.keys():
        if model_key not in textonly_data:
            print(f"  ⚠ Skipping {model_key}: not found in text-only data")
            continue
        
        model_name, lang = parse_model_key(model_key)
        model_name = sanitize_model_name(model_name)  # Sanitizar INMEDIATAMENTE
        if not lang:
            continue
        
        for comp_key, comp_name in COMPONENTS:
            # Get multimodal value
            if comp_key in multimodal_data[model_key]:
                mm_mean = multimodal_data[model_key][comp_key]['mean']
            else:
                mm_mean = None
            
            # Get text-only value
            if comp_key in textonly_data[model_key]:
                to_mean = textonly_data[model_key][comp_key]['mean']
            else:
                to_mean = None
            
            # Calculate difference
            if mm_mean is not None and to_mean is not None:
                diff = (mm_mean - to_mean) * 100  # Convert to percentage points
                val_str = f"{diff:+.1f}"  # Format with sign
            else:
                val_str = "—"
            
            records.append({
                "Model": model_name,
                "Lang": lang.upper(),
                "Component": comp_name,
                "Value": val_str
            })

    if not records:
        print("No data found.")
        return

    # 2. Crear DataFrame
    df = pd.DataFrame(records)

    # 3. Pivotar para crear la jerarquía
    df_pivot = df.pivot(index="Component", columns=["Model", "Lang"], values="Value")

    # 4. Ordenar columnas por Model (nivel 0) primero, luego por Lang (nivel 1)
    df_pivot = df_pivot.sort_index(axis=1, level=[0, 1])

    # 5. Reordenar las filas (Componentes)
    comp_order = [c[1] for c in COMPONENTS]
    df_pivot = df_pivot.reindex(comp_order)
    
    # 6. Reemplazar NaN con guiones
    df_pivot = df_pivot.fillna("—")

    # 7. Guardar PNG con estilos y colores
    styler = df_pivot.style.set_table_styles(get_styles()) \
                           .applymap(color_differences) \
                           .format(na_rep="—") \
                           .set_caption("")
    
    filename_suffix = f"_{size_suffix}" if size_suffix else ""
    png_path = output_dir / f"multimodal_vs_text_difference_SUMMARY{filename_suffix}.png"
    try:
        dfi.export(styler, str(png_path), max_rows=-1, max_cols=-1, dpi=600)
        print(f"  ✓ PNG: {png_path.name}")
    except Exception as e:
        print(f"  ✗ Error saving PNG: {e}")

    # 8. Guardar LaTeX con formato mejorado
    tex_path = output_dir / f"multimodal_vs_text_difference_SUMMARY{filename_suffix}.tex"
    try:
        # Los nombres ya están sanitizados desde records
        df_latex = df_pivot.copy()
        
        # Caption
        caption = f"Performance Difference: Multimodal vs Text-only{size_label} (Multimodal − Text-only, percentage points)"
        label_suffix = f"_{size_suffix}" if size_suffix else ""
        
        # Generar LaTeX con formato profesional
        latex_str = df_latex.to_latex(
            caption=caption,
            label=f"tab:multimodal_vs_text_summary{label_suffix}",
            column_format="l" + "c" * len(df_latex.columns),
            multirow=True,
            multicolumn=True,
            escape=False,
            position='htbp'
        )
        
        # Cambiar a table* para dos columnas
        latex_str = latex_str.replace(r'\begin{table}', r'\begin{table*}')
        latex_str = latex_str.replace(r'\end{table}', r'\end{table*}')
        
        # AGREGAR small y tabcolsep para achicar la tabla
        latex_str = latex_str.replace(
            r'\begin{table*}[htbp]',
            r'\begin{table*}[htbp]' + '\n' + r'\centering' + '\n' + r'\small' + '\n' + r'\setlength{\tabcolsep}{3pt}'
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
        
        # Quitar la línea vacía de "Component &  &  &  ..."
        lines = latex_str.split('\n')
        filtered_lines = []
        for line in lines:
            # Saltar solo la línea que es "Component &  &  &  ..." (sin contenido real)
            if line.strip().startswith('Component &') and line.count('&') > 2:
                # Verificar que solo tiene espacios vacíos
                parts = line.split('&')[1:]  # Todo después de "Component &"
                if all(p.strip() == '' or p.strip() == '\\\\' for p in parts):
                    continue
            filtered_lines.append(line)
        
        latex_str = '\n'.join(filtered_lines)
        
        with open(tex_path, 'w', encoding='utf-8') as f:
            f.write(latex_str)
        print(f"  ✓ LaTeX: {tex_path.name}")
    except Exception as e:
        print(f"  ✗ Error saving LaTeX: {e}")
    
    # 9. Print statistics
    print(f"\n  SUMMARY STATISTICS{size_label}:")
    
    # Extract all numeric differences
    all_diffs = []
    for val in df_pivot.values.flatten():
        if val != "—":
            try:
                all_diffs.append(float(val.replace('+', '')))
            except:
                pass
    
    if all_diffs:
        print(f"    Mean difference:   {statistics.mean(all_diffs):+.2f} points")
        print(f"    Median difference: {statistics.median(all_diffs):+.2f} points")
        print(f"    Std deviation:     {statistics.stdev(all_diffs) if len(all_diffs) > 1 else 0:.2f} points")
        
        improvements = sum(1 for d in all_diffs if d > 0)
        degradations = sum(1 for d in all_diffs if d < 0)
        no_change = sum(1 for d in all_diffs if d == 0)
        
        print(f"    Improvements: {improvements} ({improvements/len(all_diffs)*100:.1f}%)")
        print(f"    Degradations: {degradations} ({degradations/len(all_diffs)*100:.1f}%)")
        print(f"    No change:    {no_change} ({no_change/len(all_diffs)*100:.1f}%)")
        
        # Component-wise
        print(f"    By Component:")
        for component in df_pivot.index:
            comp_vals = []
            for val in df_pivot.loc[component].values:
                if val != "—":
                    try:
                        comp_vals.append(float(val.replace('+', '')))
                    except:
                        pass
            if comp_vals:
                print(f"      {component:15s}: {statistics.mean(comp_vals):+6.2f} ± {statistics.stdev(comp_vals) if len(comp_vals) > 1 else 0:5.2f}")

# ============================================================================
# TABLE GENERATION - DETAILED BREAKDOWN
# ============================================================================

def create_detailed_breakdown_comparison(multimodal_breakdown, textonly_breakdown, 
                                        output_dir, prefix, predefined_items, size_suffix=""):
    """
    Create detailed breakdown comparison table (configuration or projective).
    Same format as multilingual breakdown but showing differences.
    size_suffix: "" (all), "small", or "big"
    """
    size_label = f" ({size_suffix})" if size_suffix else ""
    print(f"\nGenerating Detailed {prefix.upper()} Comparison Table{size_label}...")
    
    records = []
    
    # Calculate differences for each model and combination
    for model_key in multimodal_breakdown.keys():
        if model_key not in textonly_breakdown:
            print(f"  ⚠ Skipping {model_key}: not found in text-only breakdown")
            continue
        
        model_name, lang = parse_model_key(model_key)
        model_name = sanitize_model_name(model_name)
        if not lang:
            continue
        
        mm_items = multimodal_breakdown[model_key]
        to_items = textonly_breakdown[model_key]
        
        # Get all combinations from both datasets
        all_combinations = set(mm_items.keys()) | set(to_items.keys())
        
        for combination in all_combinations:
            if not combination:
                continue
            
            # Get multimodal value
            mm_mean = mm_items[combination]['mean'] if combination in mm_items else None
            
            # Get text-only value
            to_mean = to_items[combination]['mean'] if combination in to_items else None
            
            # Calculate difference
            if mm_mean is not None and to_mean is not None:
                diff = (mm_mean - to_mean) * 100  # Convert to percentage points
                val_str = f"{diff:+.1f}"
            else:
                val_str = "—"
            
            records.append({
                "Item": combination,
                "Model": model_name,
                "Lang": lang.upper(),
                "Value": val_str
            })
    
    if not records:
        print(f"  No data found for {prefix}")
        return
    
    # Create DataFrame
    df = pd.DataFrame(records)
    
    # Pivot
    df_pivot = df.pivot(index="Item", columns=["Model", "Lang"], values="Value")
    
    # Sort columns by Model, then Lang
    df_pivot = df_pivot.sort_index(axis=1, level=[0, 1])
    
    # Order rows (predefined first, then extras)
    ordered_items = [item for item in predefined_items if item]
    extra_items = sorted(set(df_pivot.index) - set(ordered_items))
    all_ordered = ordered_items + extra_items
    df_pivot = df_pivot.reindex([i for i in all_ordered if i in df_pivot.index]).fillna("—")
    
    # Save PNG with colors
    styler = df_pivot.style.set_table_styles(get_styles()) \
                           .applymap(color_differences) \
                           .format(na_rep="—") \
                           .set_caption("")
    
    filename_suffix = f"_{size_suffix}" if size_suffix else ""
    png_path = output_dir / f"multimodal_vs_text_{prefix}_breakdown{filename_suffix}.png"
    try:
        dfi.export(styler, str(png_path), max_rows=-1, max_cols=-1, dpi=600, table_conversion='chrome')
        print(f"  ✓ PNG: {png_path.name}")
    except:
        try:
            dfi.export(styler, str(png_path), max_rows=-1, max_cols=-1, dpi=600)
            print(f"  ✓ PNG: {png_path.name} (fallback)")
        except Exception as e:
            print(f"  ✗ Error saving PNG: {e}")
    
    # Save LaTeX
    tex_path = output_dir / f"multimodal_vs_text_{prefix}_breakdown{filename_suffix}.tex"
    try:
        df_latex = df_pivot.copy()
        
        # Replace em-dash with double hyphen
        df_latex = df_latex.replace("—", "--")
        
        # Escape row index
        df_latex.index = [escape_latex(str(idx)) for idx in df_latex.index]
        
        # Caption
        caption = f"{prefix.capitalize()} Breakdown Difference: Multimodal vs Text-only{size_label} (percentage points)"
        label_suffix = f"_{size_suffix}" if size_suffix else ""
        label = f"tab:multimodal_vs_text_{prefix}_breakdown{label_suffix}"
        
        latex_str = df_latex.to_latex(
            caption=caption,
            label=label,
            column_format="l" + "c" * len(df_latex.columns),
            multirow=True,
            multicolumn=True,
            escape=False,
            position='htbp'
        )
        
        # Convert to table*
        latex_str = latex_str.replace(r'\begin{table}', r'\begin{table*}')
        latex_str = latex_str.replace(r'\end{table}', r'\end{table*}')
        latex_str = latex_str.replace(
            r'\begin{table*}[htbp]',
            r'\begin{table*}[htbp]' + '\n' + r'\centering' + '\n' + 
            r'\small' + '\n' + r'\setlength{\tabcolsep}{3pt}'
        )
        
        # Improve LaTeX format
        latex_str = latex_str.replace(r'\toprule', r'\hline\hline')
        latex_str = latex_str.replace(r'\midrule', r'\hline')
        latex_str = latex_str.replace(r'\bottomrule', r'\hline\hline')
        latex_str = latex_str.replace(r'\multicolumn{3}{r}', r'\multicolumn{3}{c}')
        
        # Remove "Model &" and "Lang &"
        latex_str = latex_str.replace('Model & ', ' & ')
        latex_str = latex_str.replace('Lang & ', ' & ')
        
        # Remove empty "Item &  &  &  ..." line
        lines = latex_str.split('\n')
        filtered_lines = []
        for line in lines:
            if line.strip().startswith('Item &') and line.count('&') > 2:
                parts = line.split('&')[1:]
                if all(p.strip() == '' or p.strip() == '\\\\' for p in parts):
                    continue
            filtered_lines.append(line)
        
        latex_str = '\n'.join(filtered_lines)
        
        with open(tex_path, 'w', encoding='utf-8') as f:
            f.write(latex_str)
        print(f"  ✓ LaTeX: {tex_path.name}")
    except Exception as e:
        print(f"  ✗ Error saving LaTeX: {e}")
    
    # Print statistics for this breakdown
    print(f"\n  {prefix.upper()} Breakdown Statistics{size_label}:")
    all_diffs = []
    for val in df_pivot.values.flatten():
        if val != "—":
            try:
                all_diffs.append(float(val.replace('+', '')))
            except:
                pass
    
    if all_diffs:
        print(f"    Mean difference:   {statistics.mean(all_diffs):+.2f} points")
        print(f"    Median difference: {statistics.median(all_diffs):+.2f} points")
        improvements = sum(1 for d in all_diffs if d > 0)
        degradations = sum(1 for d in all_diffs if d < 0)
        print(f"    Improvements: {improvements}/{len(all_diffs)} ({improvements/len(all_diffs)*100:.1f}%)")
        print(f"    Degradations: {degradations}/{len(all_diffs)} ({degradations/len(all_diffs)*100:.1f}%)")

# ============================================================================
# MAIN
# ============================================================================

def main():
    # Rutas base
    SCRIPT_DIR = Path(__file__).resolve().parent
    EVAL_DIR = SCRIPT_DIR / '2_evaluation'
    BREAKDOWN_DIR = SCRIPT_DIR / '7_stasis_breakdown'
    OUTPUT_DIR = SCRIPT_DIR / '8_comparison'
    
    print("="*60)
    print("COMPARING MULTIMODAL VS TEXT-ONLY EVALUATION")
    print("="*60)
    
    # ========================================================================
    # PART 1: SUMMARY COMPARISON
    # ========================================================================
    
    print("\n" + "="*60)
    print("PART 1: SUMMARY COMPARISON")
    print("="*60)
    
    # Paths for summary
    multimodal_summary = EVAL_DIR / 'multimodal' / 'evaluation_summary.json'
    small_textonly_summary = EVAL_DIR / 'evaluation_summary.json'
    big_textonly_summary = EVAL_DIR / 'baseline' / 'evaluation_summary.json'
    
    print(f"\nFile locations (summary):")
    print(f"  Multimodal (all):    {multimodal_summary.relative_to(SCRIPT_DIR)}")
    print(f"  Text-only (small):   {small_textonly_summary.relative_to(SCRIPT_DIR)}")
    print(f"  Text-only (big):     {big_textonly_summary.relative_to(SCRIPT_DIR)}")
    
    # Check files exist
    if not multimodal_summary.exists():
        print(f"\n❌ Error: Multimodal summary not found!")
        return
    if not small_textonly_summary.exists():
        print(f"\n❌ Error: Small text-only summary not found!")
        return
    if not big_textonly_summary.exists():
        print(f"\n❌ Error: Big text-only summary not found!")
        return
    
    # Load all data
    print("\nLoading summary data...")
    all_mm = load_evaluation_summary(multimodal_summary)
    small_to = load_evaluation_summary(small_textonly_summary)
    big_to = load_evaluation_summary(big_textonly_summary)
    
    print(f"  ✓ Multimodal: {len(all_mm)} models")
    print(f"  ✓ Text-only small: {len(small_to)} models")
    print(f"  ✓ Text-only big: {len(big_to)} models")
    
    # Combine text-only data: determine if model is big or small based on presence
    multimodal_data_small = {}
    multimodal_data_big = {}
    textonly_data_small = {}
    textonly_data_big = {}
    
    small_count = 0
    big_count = 0
    not_found = 0
    
    for model_key in all_mm.keys():
        # Check in small first, then big
        if model_key in small_to:
            multimodal_data_small[model_key] = all_mm[model_key]
            textonly_data_small[model_key] = small_to[model_key]
            small_count += 1
        elif model_key in big_to:
            multimodal_data_big[model_key] = all_mm[model_key]
            textonly_data_big[model_key] = big_to[model_key]
            big_count += 1
        else:
            print(f"  ⚠ {model_key} not found in any text-only file")
            not_found += 1
    
    print(f"\nMatched models (summary):")
    print(f"  ✓ Small: {small_count}")
    print(f"  ✓ Big: {big_count}")
    if not_found > 0:
        print(f"  ⚠ Not found: {not_found}")
    print(f"  Total to compare: {small_count + big_count}")
    
    if not textonly_data_small and not textonly_data_big:
        print("\n❌ Error: No models matched!")
        return
    
    # ========================================================================
    # PART 2: DETAILED BREAKDOWN COMPARISON
    # ========================================================================
    
    print("\n" + "="*60)
    print("PART 2: DETAILED BREAKDOWN COMPARISON")
    print("="*60)
    
    # Paths for breakdown
    mm_config_breakdown = BREAKDOWN_DIR / 'multimodal' / 'configuration_breakdown_summary.json'
    mm_proj_breakdown = BREAKDOWN_DIR / 'multimodal' / 'projective_breakdown_summary.json'
    
    small_config_breakdown = BREAKDOWN_DIR / 'configuration_breakdown_summary.json'
    small_proj_breakdown = BREAKDOWN_DIR / 'projective_breakdown_summary.json'
    
    big_config_breakdown = BREAKDOWN_DIR / 'baseline' / 'configuration_breakdown_summary.json'
    big_proj_breakdown = BREAKDOWN_DIR / 'baseline' / 'projective_breakdown_summary.json'
    
    print(f"\nFile locations (breakdown):")
    print(f"  Multimodal config:   {mm_config_breakdown.relative_to(SCRIPT_DIR)}")
    print(f"  Multimodal proj:     {mm_proj_breakdown.relative_to(SCRIPT_DIR)}")
    print(f"  Text-only (small) config: {small_config_breakdown.relative_to(SCRIPT_DIR)}")
    print(f"  Text-only (small) proj:   {small_proj_breakdown.relative_to(SCRIPT_DIR)}")
    print(f"  Text-only (big) config:   {big_config_breakdown.relative_to(SCRIPT_DIR)}")
    print(f"  Text-only (big) proj:     {big_proj_breakdown.relative_to(SCRIPT_DIR)}")
    
    # Check breakdown files exist
    breakdown_files_exist = (
        mm_config_breakdown.exists() and mm_proj_breakdown.exists() and
        small_config_breakdown.exists() and small_proj_breakdown.exists() and
        big_config_breakdown.exists() and big_proj_breakdown.exists()
    )
    
    if not breakdown_files_exist:
        print("\n⚠️  Warning: Some breakdown files not found. Skipping detailed comparison.")
        print("    Only summary comparison will be generated.")
        breakdown_available = False
    else:
        breakdown_available = True
        
        # Load breakdown data
        print("\nLoading breakdown data...")
        mm_config = load_breakdown_summary(mm_config_breakdown)
        mm_proj = load_breakdown_summary(mm_proj_breakdown)
        small_config = load_breakdown_summary(small_config_breakdown)
        small_proj = load_breakdown_summary(small_proj_breakdown)
        big_config = load_breakdown_summary(big_config_breakdown)
        big_proj = load_breakdown_summary(big_proj_breakdown)
        
        print(f"  ✓ Multimodal config: {len(mm_config)} models")
        print(f"  ✓ Multimodal proj: {len(mm_proj)} models")
        print(f"  ✓ Text-only small config: {len(small_config)} models")
        print(f"  ✓ Text-only small proj: {len(small_proj)} models")
        print(f"  ✓ Text-only big config: {len(big_config)} models")
        print(f"  ✓ Text-only big proj: {len(big_proj)} models")
        
        # Separate breakdown data by model size
        mm_config_small = {}
        mm_config_big = {}
        to_config_small = {}
        to_config_big = {}
        
        mm_proj_small = {}
        mm_proj_big = {}
        to_proj_small = {}
        to_proj_big = {}
        
        # Configuration
        for model_key in mm_config.keys():
            if model_key in small_config:
                mm_config_small[model_key] = mm_config[model_key]
                to_config_small[model_key] = small_config[model_key]
            elif model_key in big_config:
                mm_config_big[model_key] = mm_config[model_key]
                to_config_big[model_key] = big_config[model_key]
        
        # Projective
        for model_key in mm_proj.keys():
            if model_key in small_proj:
                mm_proj_small[model_key] = mm_proj[model_key]
                to_proj_small[model_key] = small_proj[model_key]
            elif model_key in big_proj:
                mm_proj_big[model_key] = mm_proj[model_key]
                to_proj_big[model_key] = big_proj[model_key]
        
        print(f"\nMatched models (breakdown):")
        print(f"  Configuration - Small: {len(to_config_small)}, Big: {len(to_config_big)}")
        print(f"  Projective - Small: {len(to_proj_small)}, Big: {len(to_proj_big)}")
    
    # ========================================================================
    # GENERATE OUTPUT
    # ========================================================================
    
    # Create output directory
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    
    print("\n" + "="*60)
    print("GENERATING COMPARISON TABLES")
    print("="*60)
    
    # Generate summary comparison tables (separate for small and big)
    if multimodal_data_small and textonly_data_small:
        create_comparison_table(multimodal_data_small, textonly_data_small, OUTPUT_DIR, "small")
    
    if multimodal_data_big and textonly_data_big:
        create_comparison_table(multimodal_data_big, textonly_data_big, OUTPUT_DIR, "big")
    
    # Generate detailed breakdown comparison tables (if available)
    if breakdown_available:
        # Get all projective combinations for ordering (from both small and big)
        all_proj_combinations = set()
        if mm_proj_small:
            for model_results in mm_proj_small.values():
                all_proj_combinations.update(model_results.keys())
        if to_proj_small:
            for model_results in to_proj_small.values():
                all_proj_combinations.update(model_results.keys())
        if mm_proj_big:
            for model_results in mm_proj_big.values():
                all_proj_combinations.update(model_results.keys())
        if to_proj_big:
            for model_results in to_proj_big.values():
                all_proj_combinations.update(model_results.keys())
        all_proj_combinations = sorted([x for x in all_proj_combinations if x])
        
        # Create configuration breakdown comparison - SMALL
        if mm_config_small and to_config_small:
            create_detailed_breakdown_comparison(
                mm_config_small, to_config_small, OUTPUT_DIR, 
                "configuration", CONFIG_COMBINATIONS, "small"
            )
        
        # Create configuration breakdown comparison - BIG
        if mm_config_big and to_config_big:
            create_detailed_breakdown_comparison(
                mm_config_big, to_config_big, OUTPUT_DIR, 
                "configuration", CONFIG_COMBINATIONS, "big"
            )
        
        # Create projective breakdown comparison - SMALL
        if mm_proj_small and to_proj_small:
            create_detailed_breakdown_comparison(
                mm_proj_small, to_proj_small, OUTPUT_DIR,
                "projective", all_proj_combinations, "small"
            )
        
        # Create projective breakdown comparison - BIG
        if mm_proj_big and to_proj_big:
            create_detailed_breakdown_comparison(
                mm_proj_big, to_proj_big, OUTPUT_DIR,
                "projective", all_proj_combinations, "big"
            )
    
    print(f"\n{'='*60}")
    print(f"✅ Done! Check results in: {OUTPUT_DIR}")
    print(f"{'='*60}")
    
    generated_files = []
    if multimodal_data_small and textonly_data_small:
        generated_files.append("  - multimodal_vs_text_difference_SUMMARY_small.png/tex")
    if multimodal_data_big and textonly_data_big:
        generated_files.append("  - multimodal_vs_text_difference_SUMMARY_big.png/tex")
    
    if breakdown_available:
        if mm_config_small and to_config_small:
            generated_files.append("  - multimodal_vs_text_configuration_breakdown_small.png/tex")
        if mm_config_big and to_config_big:
            generated_files.append("  - multimodal_vs_text_configuration_breakdown_big.png/tex")
        if mm_proj_small and to_proj_small:
            generated_files.append("  - multimodal_vs_text_projective_breakdown_small.png/tex")
        if mm_proj_big and to_proj_big:
            generated_files.append("  - multimodal_vs_text_projective_breakdown_big.png/tex")
    
    if generated_files:
        print("Generated files:")
        for f in generated_files:
            print(f)
    print(f"{'='*60}")

if __name__ == "__main__":
    main()
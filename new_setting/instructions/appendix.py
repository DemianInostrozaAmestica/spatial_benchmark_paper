#!/usr/bin/env python3
"""
Script to generate LaTeX appendix from JSON definition files.
Usage: python generate_appendix.py
Output: appendix_definitions.tex
"""

import json
import re
from pathlib import Path

# === CONFIGURE HERE ===
JSON_FOLDER = Path(".")  # Current directory
OUTPUT_FILE = Path("./appendix_definitions.tex")
# ======================

# Keys to skip
SKIP_KEYS = {'output', 'output_template', 'template'}

def escape_latex(text):
    """Escape special LaTeX characters."""
    if not isinstance(text, str):
        return str(text)
    
    replacements = {
        '&': r'\&',
        '%': r'\%',
        '$': r'\$',
        '#': r'\#',
        '_': r'\_',
        '{': r'\{',
        '}': r'\}',
        '~': r'\textasciitilde{}',
        '^': r'\textasciicircum{}',
    }
    for old, new in replacements.items():
        text = text.replace(old, new)
    
    # Handle quotes: replace straight quotes with LaTeX curly quotes
    # Opening double quote
    text = re.sub(r'(^|[\s(])"', r"\1``", text)
    # Closing double quote
    text = re.sub(r'"', r"''", text)
    
    # Opening single quote (apostrophes should stay as ')
    text = re.sub(r"(^|[\s(])'", r"\1`", text)
    
    return text

def format_dict_value(value):
    """Format a dictionary value as LaTeX itemize."""
    lines = []
    lines.append("\\begin{itemize}")
    for k, v in value.items():
        if k in SKIP_KEYS:
            continue
        k_formatted = escape_latex(k)
        if isinstance(v, dict):
            lines.append(f"\\item {k_formatted}:")
            lines.append(format_dict_value(v))
        else:
            lines.append(f"\\item {k_formatted}: {escape_latex(v)}")
    lines.append("\\end{itemize}")
    return "\n".join(lines)

def process_json_file(filepath):
    """Process a single JSON file and return LaTeX content."""
    component_name = filepath.stem
    
    with open(filepath, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    lines = []
    for item in data:
        item_keys = set(item.keys())
        if item_keys.issubset(SKIP_KEYS):
            continue
        
        for key, value in item.items():
            if key in SKIP_KEYS:
                continue
            
            if key == component_name:
                if isinstance(value, str):
                    lines.append(escape_latex(value))
                continue
            
            if key.endswith('_values') or key == 'values':
                lines.append(format_dict_value(value))
            elif isinstance(value, dict):
                if set(value.keys()).issubset(SKIP_KEYS):
                    continue
                lines.append(format_dict_value(value))
            elif isinstance(value, str):
                key_formatted = escape_latex(key)
                lines.append(f"{key_formatted}: {escape_latex(value)}")
    
    return "\n\n".join(lines)

def get_component_order():
    """Define the order of components for the appendix."""
    return [
        'figure',
        'ground', 
        'spatial_predicate',
        'spatial_markers',
        'dynamicity',
        'stasis'
    ]

def main():
    """Main function to process all JSON files and generate LaTeX."""
    
    if not JSON_FOLDER.exists():
        print(f"Error: Folder {JSON_FOLDER} does not exist")
        return
    
    json_files = list(JSON_FOLDER.glob('*.json'))
    
    if not json_files:
        print(f"Error: No JSON files found in {JSON_FOLDER}")
        return
    
    file_contents = {}
    for filepath in json_files:
        name = filepath.stem
        content = process_json_file(filepath)
        if content.strip():
            file_contents[name] = content
    
    output_lines = []
    output_lines.append(r"\section{Annotation Guidelines}")
    output_lines.append(r"\label{app:guidelines}")
    output_lines.append("")
    
    order = get_component_order()
    printed = set()
    
    for component in order:
        if component in file_contents:
            title = component.replace('_', ' ').title()
            output_lines.append(f"\\subsection*{{{title}}}")
            output_lines.append(file_contents[component])
            output_lines.append("")
            printed.add(component)
    
    for name, content in file_contents.items():
        if name not in printed:
            title = name.replace('_', ' ').title()
            output_lines.append(f"\\subsection*{{{title}}}")
            output_lines.append(content)
            output_lines.append("")
    
    with open(OUTPUT_FILE, 'w', encoding='utf-8') as f:
        f.write("\n".join(output_lines))
    
    print(f"Generated {OUTPUT_FILE}")

if __name__ == "__main__":
    main()
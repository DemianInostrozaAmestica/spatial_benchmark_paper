#!/usr/bin/env python3
"""Generate error matrices showing failure patterns across runs for multiple languages."""

import json
import sys
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from pathlib import Path
from matplotlib.patches import Rectangle

plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.size'] = 10

# ============================================================================
# CONFIGURATION
# ============================================================================

FIELDS = ['figure', 'ground', 'spatial_predicate', 'dynamicity',
          'stasis_configuration', 'stasis_projective', 'spatial_markers']
ABBREVS = ['F', 'G', 'SP', 'D', 'C', 'P', 'M']
FULL_NAMES = ['Figure', 'Ground', 'Spatial Pred.', 'Dynamicity', 
              'Configuration', 'Projective', 'Markers']

# ============================================================================
# UTILITIES
# ============================================================================

def is_error(value, field):
    """Check if result is an error."""
    if value is None:
        return False
    granular = {'spatial_predicate', 'stasis_configuration', 'stasis_projective', 'spatial_markers'}
    return value < 1.0 if field in granular else value != 1.0


def collect_runs(output_dir, model_name, lang):
    """Collect evaluation files for model+lang."""
    pattern = f"{model_name}_{lang}_run*_evaluation.json"
    files = sorted(output_dir.glob(pattern), 
                   key=lambda x: int(x.stem.split('_run')[1].split('_')[0]))
    return files


def create_error_matrix(run_files):
    """Create error count matrix across runs."""
    if not run_files:
        return None, None
    
    # Get dimensions from first file
    with open(run_files[0], 'r') as f:
        first = json.load(f)
    n_sentences = len(first['detailed_results'])
    
    # Initialize matrices
    error_counts = np.zeros((len(FIELDS), n_sentences), dtype=int)
    total_counts = np.zeros((len(FIELDS), n_sentences), dtype=int)
    
    # Process each run
    for run_file in run_files:
        with open(run_file, 'r') as f:
            data = json.load(f)
        
        for sent_idx, sent_results in enumerate(data['detailed_results']):
            for field_idx, field in enumerate(FIELDS):
                if field in sent_results:
                    value = sent_results[field]
                    if value is not None:
                        total_counts[field_idx, sent_idx] += 1
                        if is_error(value, field):
                            error_counts[field_idx, sent_idx] += 1
    
    return error_counts, total_counts


def create_heatmap(error_counts, total_counts, model_name, output_path, lang):
    """Create three-column heatmap visualization."""
    # Transpose: sentences as rows, components as columns
    error_counts = error_counts.T
    total_counts = total_counts.T
    
    # Calculate error rates
    with np.errstate(divide='ignore', invalid='ignore'):
        error_rates = np.divide(error_counts, total_counts)
        error_rates[np.isnan(error_rates)] = -1
    
    n_sentences = error_counts.shape[0]
    n_components = error_counts.shape[1]
    
    # Split into thirds
    split_1 = n_sentences // 3
    split_2 = 2 * (n_sentences // 3)
    
    parts = [
        (error_counts[:split_1, :], total_counts[:split_1, :], error_rates[:split_1, :], 0, split_1),
        (error_counts[split_1:split_2, :], total_counts[split_1:split_2, :], error_rates[split_1:split_2, :], split_1, split_2),
        (error_counts[split_2:, :], total_counts[split_2:, :], error_rates[split_2:, :], split_2, n_sentences)
    ]
    
    # Figure setup
    cell_size = 0.25
    fig_height = (split_1 * cell_size) + 2.5
    fig_width = (n_components * cell_size * 3) + 4
    
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(fig_width, fig_height))
    
    # Colormap
    colors = ['#FFFFFF', '#F0F7FF', '#D6E7FF', '#A3CCFF', '#70A8FF', 
              '#3D7FFF', '#1A5AE8', '#0033CC', '#001F7A']
    cmap = mcolors.LinearSegmentedColormap.from_list('error_cmap', colors, N=256)
    
    # Plot function
    def plot_panel(ax, err_c, tot_c, err_r, start_idx, end_idx):
        display_data = err_r.copy()
        mask_na = display_data == -1
        display_data[mask_na] = 0
        
        im = ax.imshow(display_data, cmap=cmap, aspect='equal',
                       vmin=0, vmax=1, interpolation='nearest')
        
        # Annotations
        for i in range(err_c.shape[0]):
            for j in range(err_c.shape[1]):
                if tot_c[i, j] > 0 and err_c[i, j] > 0:
                    rate = err_r[i, j]
                    text = "1" if rate >= 0.995 else f"{rate:.1f}"
                    color = 'white' if rate > 0.5 else '#2D3748'
                    ax.text(j, i, text, ha='center', va='center',
                           fontsize=7, color=color, weight='bold')
                elif tot_c[i, j] == 0:
                    ax.add_patch(Rectangle((j-0.5, i-0.5), 1, 1,
                                           fill=True, facecolor='#FAFAFA',
                                           edgecolor='#E5E5E5', linewidth=0.3))
        
        # Axes
        ax.set_xticks(np.arange(len(ABBREVS)))
        ax.set_xticklabels(ABBREVS, fontsize=9, weight='bold')
        ax.tick_params(axis='x', top=True, bottom=False, labeltop=True, labelbottom=False)
        
        y_ticks = np.arange(0, err_c.shape[0], 5)
        ax.set_yticks(y_ticks)
        ax.set_yticklabels([str(start_idx + i + 1) for i in y_ticks], fontsize=8)
        
        # Grid
        ax.set_xticks(np.arange(len(ABBREVS) + 1) - 0.5, minor=True)
        ax.set_yticks(np.arange(err_c.shape[0] + 1) - 0.5, minor=True)
        ax.grid(which='minor', color='#E5E5E5', linestyle='-', linewidth=0.3)
        ax.tick_params(which='minor', size=0)
        ax.grid(which='major', visible=False)
        
        for spine in ax.spines.values():
            spine.set_edgecolor('#CBD5E0')
            spine.set_linewidth(0.5)
        
        ax.set_title(f'Sentences {start_idx+1}-{end_idx}', fontsize=10)
        return im
    
    # Plot three panels
    im = plot_panel(ax1, *parts[0][:3], parts[0][3], parts[0][4])
    ax1.set_ylabel('Sentence', fontsize=10, weight='bold')
    
    plot_panel(ax2, *parts[1][:3], parts[1][3], parts[1][4])
    plot_panel(ax3, *parts[2][:3], parts[2][3], parts[2][4])
    
    # Title
    n_runs = int(np.max(total_counts))
    fig.suptitle(f'{model_name} ({lang.upper()}) - {n_runs} runs',
                 fontsize=13, fontweight='bold', y=0.98)
    
    # Legend
    legend = " | ".join([f"{a}={n}" for a, n in zip(ABBREVS, FULL_NAMES)])
    fig.text(0.5, 0.02, legend, ha='center', va='top',
             fontsize=8, color='#4A5568', style='italic')
    
    # Colorbar
    cbar_ax = fig.add_axes([0.92, 0.4, 0.015, 0.2])
    cbar = plt.colorbar(im, cax=cbar_ax, orientation='vertical')
    cbar.ax.tick_params(labelsize=7)
    cbar.set_ticks([0, 0.25, 0.5, 0.75, 1.0])
    cbar.set_ticklabels(['0%', '25%', '50%', '75%', '100%'])
    
    # Stats
    component_errors = []
    for j in range(len(ABBREVS)):
        field_errors = np.sum(error_counts[:, j])
        field_total = np.sum(total_counts[:, j])
        if field_total > 0:
            rate = field_errors / field_total
            component_errors.append((ABBREVS[j], rate, int(field_errors)))
    
    component_errors.sort(key=lambda x: x[1], reverse=True)
    
    stats_text = "Top errors:\n"
    for abbr, rate, count in component_errors[:3]:
        stats_text += f"{abbr}: {rate:.0%} ({count})\n"
    
    fig.text(0.93, 0.35, stats_text, ha='left', va='top',
             fontsize=8, color='#4A5568')
    
    plt.tight_layout()
    plt.subplots_adjust(bottom=0.08, right=0.88, wspace=0.3)
    plt.savefig(output_path, dpi=200, bbox_inches='tight', facecolor='white')
    plt.close()
    
    print(f"  ✓ Saved matrix: {output_path.name}")


def identify_problematic(error_counts, total_counts, threshold=0.4):
    """Find sentences with high error rates."""
    n_sentences = error_counts.shape[1]
    problematic = []
    
    for sent_idx in range(n_sentences):
        sent_errors = error_counts[:, sent_idx]
        sent_totals = total_counts[:, sent_idx]
        
        valid = sent_totals > 0
        if np.any(valid):
            rate = np.sum(sent_errors[valid]) / np.sum(sent_totals[valid])
            if rate >= threshold:
                problematic.append({
                    'sentence': sent_idx + 1,
                    'error_rate': float(rate),
                    'errors': int(np.sum(sent_errors)),
                    'total': int(np.sum(sent_totals))
                })
    
    return sorted(problematic, key=lambda x: x['error_rate'], reverse=True)


def process_language(lang, output_dir, matrix_dir):
    """Process all models for a specific language."""
    print(f"\n{'='*60}")
    print(f"Processing Language: {lang.upper()}")
    print(f"{'='*60}")

    # Find all models for this language
    eval_files = list(output_dir.glob(f'*_{lang}_run*_evaluation.json'))
    models = set()
    
    for filepath in eval_files:
        stem = filepath.stem
        if '_run' in stem:
            model_name = stem.split(f'_{lang}_run')[0]
            models.add(model_name)
    
    models = sorted(models)
    
    if not models:
        print(f"⚠️  No evaluation files found for language: {lang}")
        return

    print(f"Found {len(models)} model(s): {', '.join(models)}")
    
    # Process each model
    for model_name in models:
        print(f"\n📊 Model: {model_name}")
        
        run_files = collect_runs(output_dir, model_name, lang)
        
        if not run_files:
            print(f"   ⚠️  No runs found")
            continue
        
        print(f"   Found {len(run_files)} run(s)")
        
        error_counts, total_counts = create_error_matrix(run_files)
        
        if error_counts is not None:
            # Create visualization
            output_path = matrix_dir / f"{model_name}_{lang}_error_matrix.png"
            create_heatmap(error_counts, total_counts, model_name, output_path, lang)
            
            # Show problematic sentences
            problematic = identify_problematic(error_counts, total_counts)
            if problematic[:3]:
                print(f"   🔴 Most problematic sentences:")
                for item in problematic[:3]:
                    print(f"      • Sentence {item['sentence']:2d}: "
                          f"{item['error_rate']:.0%} error rate")

# ============================================================================
# MAIN
# ============================================================================

def main():
    # Simple paths
    SCRIPT_DIR = Path(__file__).resolve().parent
    EVAL_DIR = SCRIPT_DIR / '2_evaluation'
    MATRIX_DIR = SCRIPT_DIR / '4_error_matrices'
    
    args = sys.argv[1:]
    
    # Check for baseline flag
    use_baseline = False
    if '--baseline' in args or '-baseline' in args:
        use_baseline = True
        if '--baseline' in args:
            args.remove('--baseline')
        if '-baseline' in args:
            args.remove('-baseline')
        EVAL_DIR = EVAL_DIR / 'baseline'
        MATRIX_DIR = MATRIX_DIR / 'baseline'
        print(f"[BASELINE MODE] Reading from: {EVAL_DIR}")
    
    MATRIX_DIR.mkdir(parents=True, exist_ok=True)
    
    if not EVAL_DIR.exists():
        print(f"Error: Evaluation directory not found: {EVAL_DIR}")
        return
    
    # Determine languages to process
    if args:
        # User specified a language
        languages_to_process = [args[0]]
    else:
        # Default: Process all 3 standard languages
        languages_to_process = ['es', 'zh', 'eu']
        print(f"No language specified. Processing default set: {languages_to_process}")

    # Loop through languages
    for lang in languages_to_process:
        process_language(lang, EVAL_DIR, MATRIX_DIR)

    print(f"\n{'='*60}")
    print(f"✅ All processing complete. Matrices saved to: {MATRIX_DIR}")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()
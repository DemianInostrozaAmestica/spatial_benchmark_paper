#!/usr/bin/env python3
"""Simplified evaluation script for spatial annotation with run averaging and F1-score for configuration."""

import json
import sys
import re
import unicodedata
import statistics
from pathlib import Path
from collections import defaultdict

# ============================================================================
# CONFIGURATION
# ============================================================================

DEBUG = True
SHOW_MISMATCHES = False
SHOW_COMPLETE = False

# ============================================================================
# UTILITIES
# ============================================================================

def levenshtein_distance(s1, s2):
    """Calculate Levenshtein distance between two strings."""
    if len(s1) < len(s2):
        return levenshtein_distance(s2, s1)
    if len(s2) == 0:
        return len(s1)
    
    prev_row = range(len(s2) + 1)
    for i, c1 in enumerate(s1):
        curr_row = [i + 1]
        for j, c2 in enumerate(s2):
            insertions = prev_row[j + 1] + 1
            deletions = curr_row[j] + 1
            substitutions = prev_row[j] + (c1 != c2)
            curr_row.append(min(insertions, deletions, substitutions))
        prev_row = curr_row
    return prev_row[-1]


def levenshtein_similarity(s1, s2):
    """Calculate normalized Levenshtein similarity (0 to 1)."""
    if not s1 and not s2:
        return 1.0
    if not s1 or not s2:
        return 0.0
    distance = levenshtein_distance(s1, s2)
    max_len = max(len(s1), len(s2))
    return 1 - (distance / max_len)


def normalize_string(s):
    """Normalize string: lowercase, remove accents, trim."""
    if not isinstance(s, str):
        return s
    s = s.lower()
    s = unicodedata.normalize('NFD', s)
    s = ''.join(char for char in s if unicodedata.category(char) != 'Mn')
    return ' '.join(s.split()).rstrip('.,;:!?')


def flexible_compare(gold, pred):
    """Compare values flexibly (recursive for dicts/lists)."""
    if gold == pred:
        return True
    if isinstance(gold, str) and isinstance(pred, str):
        return normalize_string(gold) == normalize_string(pred)
    if isinstance(gold, dict) and isinstance(pred, dict):
        if set(gold.keys()) != set(pred.keys()):
            return False
        return all(flexible_compare(gold[k], pred[k]) for k in gold.keys())
    if isinstance(gold, list) and isinstance(pred, list):
        if len(gold) != len(pred):
            return False
        return all(flexible_compare(g, p) for g, p in zip(gold, pred))
    return False


def parse_configuration_features(config_str):
    """Parse configuration string into set of features."""
    if not config_str or not isinstance(config_str, str):
        return set()
    features = re.findall(r'\[([^\]]+)\]', config_str)
    return {normalize_string(f) for f in features}

# ============================================================================
# EVALUATION FUNCTIONS
# ============================================================================

def evaluate_configuration_f1(gold_config, pred_config):
    """Evaluate configuration using F1-score. Returns dict with score and details."""
    gold_features = parse_configuration_features(gold_config)
    pred_features = parse_configuration_features(pred_config)
    
    if len(gold_features) == 0 and len(pred_features) == 0:
        return {'score': None, 'tp': [], 'fp': [], 'fn': []}
    if len(gold_features) == 0 or len(pred_features) == 0:
        return {
            'score': 0.0,
            'tp': [],
            'fp': sorted(list(pred_features)),
            'fn': sorted(list(gold_features))
        }
    
    # Calculate TP, FP, FN
    tp = gold_features & pred_features
    fp = pred_features - gold_features
    fn = gold_features - pred_features
    
    # Calculate precision and recall
    precision = len(tp) / len(pred_features) if len(pred_features) > 0 else 0.0
    recall = len(tp) / len(gold_features) if len(gold_features) > 0 else 0.0
    
    # Calculate F1-score
    if precision + recall == 0:
        f1 = 0.0
    else:
        f1 = 2 * (precision * recall) / (precision + recall)
    
    return {
        'score': f1,
        'tp': sorted(list(tp)),
        'fp': sorted(list(fp)),
        'fn': sorted(list(fn))
    }


def evaluate_projective_f1(gold_proj, pred_proj):
    """Evaluate projective using F1-score treating type and value as independent features. Returns dict with score and details."""
    g_type = normalize_string(gold_proj.get('type', '')) if isinstance(gold_proj, dict) else ''
    g_val = normalize_string(gold_proj.get('value', '')) if isinstance(gold_proj, dict) else ''
    p_type = normalize_string(pred_proj.get('type', '')) if isinstance(pred_proj, dict) else ''
    p_val = normalize_string(pred_proj.get('value', '')) if isinstance(pred_proj, dict) else ''
    
    gold_empty = not g_type and not g_val
    pred_empty = not p_type and not p_val
    
    if gold_empty and pred_empty:
        return {'score': None, 'tp': [], 'fp': [], 'fn': []}
    if gold_empty or pred_empty:
        # Build feature lists for empty cases
        gold_feats = []
        pred_feats = []
        if g_type:
            gold_feats.append(f"type:{g_type}")
        if g_val:
            gold_feats.append(f"value:{g_val}")
        if p_type:
            pred_feats.append(f"type:{p_type}")
        if p_val:
            pred_feats.append(f"value:{p_val}")
        
        return {
            'score': 0.0,
            'tp': [],
            'fp': pred_feats,
            'fn': gold_feats
        }
    
    # Treat type and value as independent features
    gold_features = {f for f in [g_type, g_val] if f}
    pred_features = {f for f in [p_type, p_val] if f}
    
    # Calculate TP, FP, FN
    tp = gold_features & pred_features
    fp = pred_features - gold_features
    fn = gold_features - pred_features
    
    # For display, prefix with type: or value:
    tp_display = []
    fp_display = []
    fn_display = []
    
    for feat in tp:
        if feat == g_type:
            tp_display.append(f"type:{feat}")
        elif feat == g_val:
            tp_display.append(f"value:{feat}")
    
    for feat in fp:
        if feat == p_type:
            fp_display.append(f"type:{feat}")
        elif feat == p_val:
            fp_display.append(f"value:{feat}")
    
    for feat in fn:
        if feat == g_type:
            fn_display.append(f"type:{feat}")
        elif feat == g_val:
            fn_display.append(f"value:{feat}")
    
    # Calculate precision and recall
    precision = len(tp) / len(pred_features) if len(pred_features) > 0 else 0.0
    recall = len(tp) / len(gold_features) if len(gold_features) > 0 else 0.0
    
    # Calculate F1-score
    if precision + recall == 0:
        f1 = 0.0
    else:
        f1 = 2 * (precision * recall) / (precision + recall)
    
    return {
        'score': f1,
        'tp': sorted(tp_display),
        'fp': sorted(fp_display),
        'fn': sorted(fn_display)
    }


def evaluate_spatial_markers_granular(gold_markers, pred_markers):
    """Evaluate markers position-by-position with Levenshtein similarity and length penalty."""
    if not isinstance(gold_markers, list):
        gold_markers = []
    if not isinstance(pred_markers, list):
        pred_markers = []
    
    if len(gold_markers) == 0 and len(pred_markers) == 0:
        return 1.0
    if len(gold_markers) == 0 or len(pred_markers) == 0:
        return 0.0
    
    def normalize_marker_text(text):
        """Normalize and strip leading hyphen."""
        return normalize_string(text).lstrip('-')
    
    scores = []
    max_len = max(len(gold_markers), len(pred_markers))
    
    for i in range(max_len):
        if i >= len(gold_markers) or i >= len(pred_markers):
            # Missing marker in one list
            scores.append(0.0)
            continue
        
        g = gold_markers[i] if isinstance(gold_markers[i], dict) else {}
        p = pred_markers[i] if isinstance(pred_markers[i], dict) else {}
        
        g_text = normalize_marker_text(g.get('text', ''))
        p_text = normalize_marker_text(p.get('text', ''))
        g_type = normalize_string(g.get('type', ''))
        p_type = normalize_string(p.get('type', ''))
        
        # Text score: Levenshtein similarity with length penalty
        text_sim = levenshtein_similarity(g_text, p_text)
        
        if len(p_text) > len(g_text) and len(p_text) > 0:
            ratio = len(g_text) / len(p_text)
            text_score = text_sim * ratio
        else:
            text_score = text_sim
        
        # Type score: exact match
        type_score = 1.0 if g_type == p_type else 0.0
        
        # Average both
        marker_score = (text_score + type_score) / 2
        scores.append(marker_score)
    
    return sum(scores) / len(scores)

def evaluate_spatial_predicate_granular(gold_pred, pred_pred):
    """Evaluate predicate: text similarity (Levenshtein) + type exact match, averaged."""
    g_text = normalize_string(gold_pred.get('text', '')) if isinstance(gold_pred, dict) else ''
    g_type = normalize_string(gold_pred.get('type', '')) if isinstance(gold_pred, dict) else ''
    p_text = normalize_string(pred_pred.get('text', '')) if isinstance(pred_pred, dict) else ''
    p_type = normalize_string(pred_pred.get('type', '')) if isinstance(pred_pred, dict) else ''
    
    # Use Levenshtein similarity for text (granular 0.0-1.0)
    text_score = levenshtein_similarity(g_text, p_text)
    
    # Type is still binary (0 or 1)
    type_score = 1.0 if g_type == p_type else 0.0
    
    # Average both scores
    return (text_score + type_score) / 2


def evaluate_annotation(gold, pred):
    """Evaluate single annotation across all components."""
    # Figure and ground now use Levenshtein similarity directly (granular)
    figure_sim = levenshtein_similarity(
        normalize_string(gold.get('figure', '')), 
        normalize_string(pred.get('figure', ''))
    )
    ground_sim = levenshtein_similarity(
        normalize_string(gold.get('ground', '')), 
        normalize_string(pred.get('ground', ''))
    )
    
    # Evaluate configuration and projective (now return dicts)
    config_result = evaluate_configuration_f1(
        gold.get('stasis', {}).get('configuration', ''), 
        pred.get('stasis', {}).get('configuration', ''))
    
    projective_result = evaluate_projective_f1(
        gold.get('stasis', {}).get('projective', {}), 
        pred.get('stasis', {}).get('projective', {}))
    
    return {
        'figure': figure_sim,  # Now granular: 0.0 to 1.0
        'ground': ground_sim,  # Now granular: 0.0 to 1.0
        'spatial_predicate': evaluate_spatial_predicate_granular(
            gold.get('spatial_predicate', {}), pred.get('spatial_predicate', {})),
        'spatial_markers': evaluate_spatial_markers_granular(
            gold.get('spatial_markers', []), pred.get('spatial_markers', [])),
        'dynamicity': 1.0 if flexible_compare(gold.get('dynamicity'), pred.get('dynamicity')) else 0.0,
        'stasis_configuration': config_result['score'],
        'stasis_configuration_details': {
            'tp': config_result['tp'],
            'fp': config_result['fp'],
            'fn': config_result['fn']
        },
        'stasis_projective': projective_result['score'],
        'stasis_projective_details': {
            'tp': projective_result['tp'],
            'fp': projective_result['fp'],
            'fn': projective_result['fn']
        }
    }


def calculate_metrics(all_results):
    """Calculate aggregated metrics from results."""
    metrics = defaultdict(lambda: {'correct': 0, 'total': 0, 'values': []})
    # Figure and ground are now granular too
    granular = {'figure', 'ground', 'spatial_predicate', 'stasis_configuration', 'stasis_projective', 'spatial_markers'}
    
    for result in all_results:
        for field, value in result.items():
            # Skip detail fields
            if field.endswith('_details'):
                continue
                
            if field in granular:
                if value is not None:
                    metrics[field]['values'].append(value)
                    metrics[field]['total'] += 1
                    if value == 1.0:
                        metrics[field]['correct'] += 1
            else:
                metrics[field]['correct'] += int(value == 1.0)
                metrics[field]['total'] += 1
    
    field_accuracies = {}
    for field, counts in metrics.items():
        if field in granular:
            acc = sum(counts['values']) / len(counts['values']) if counts['values'] else 0.0
            field_accuracies[field] = {
                'accuracy': acc,
                'n_contributing': len(counts['values']),
                'total': counts['total'],
                'is_granular': True
            }
        else:
            acc = counts['correct'] / counts['total'] if counts['total'] > 0 else 0
            field_accuracies[field] = {
                'accuracy': acc,
                'correct': counts['correct'],
                'total': counts['total'],
                'is_granular': False
            }
    
    return field_accuracies

# ============================================================================
# POST-PROCESSING
# ============================================================================

def post_process_predictions(pred_data):
    """Fix 'este'/'oeste' to 'east'/'west' in absolute projective."""
    count = {'este': 0, 'oeste': 0}
    
    for item in pred_data:
        try:
            proj = item.get('stasis', {}).get('projective', {})
            if not isinstance(proj, dict):
                continue
            
            if normalize_string(proj.get('type', '')) == 'absolute':
                norm_val = normalize_string(proj.get('value', ''))
                if norm_val == 'este':
                    proj['value'] = 'east'
                    count['este'] += 1
                elif norm_val == 'oeste':
                    proj['value'] = 'west'
                    count['oeste'] += 1
        except:
            pass
    
    if sum(count.values()) > 0:
        print(f"\nPost-processing: 'este'→'east' ({count['este']}x), 'oeste'→'west' ({count['oeste']}x)")
    
    return pred_data

# ============================================================================
# OUTPUT
# ============================================================================

def print_metrics_with_std(aggregated):
    """Print metrics with mean ± std."""
    print("\n" + "="*70)
    print("EVALUATION METRICS (averaged across runs)")
    print("Using Levenshtein similarity for: figure, ground, spatial_predicate.text")
    print("Using F1-score for: stasis_configuration, stasis_projective")
    print("="*70)
    
    fields = ['figure', 'ground', 'spatial_predicate', 'spatial_markers', 
              'dynamicity', 'stasis_configuration', 'stasis_projective']
    
    for field in fields:
        if field in aggregated:
            s = aggregated[field]
            mean, std = s['mean'] * 100, s['std'] * 100
            n_runs = s['n_runs']
            
            if s.get('is_granular'):
                n = s['n_contributing']
                print(f"{field:30s}: {mean:6.2f}% ± {std:5.2f}% ({n_runs} runs, {n} sentences)")
            else:
                correct = int(s['mean'] * s['total'])
                total = s['total']
                print(f"{field:30s}: {mean:6.2f}% ± {std:5.2f}% ({n_runs} runs, ~{correct}/{total})")
    
    print("="*70)

def find_mismatches(gold_data, pred_data, all_results):
    """Report mismatched annotations for ALL fields."""
    print("\n" + "="*70)
    print("ALL MISMATCHES (Score < 1.0)")
    print("="*70)

    # All fields to check
    keys_to_check = [
        'figure', 'ground', 'spatial_predicate', 'spatial_markers',
        'dynamicity', 'stasis_configuration', 'stasis_projective'
    ]

    for i, (gold, pred, result) in enumerate(zip(gold_data, pred_data, all_results)):
        mismatched_keys = []
        
        # Identify which keys have errors
        for k in keys_to_check:
            score = result.get(k)
            if score is not None and score != 1.0:
                mismatched_keys.append(k)

        # Only print if there is at least one mismatch in this sentence
        if mismatched_keys:
            print(f"\nSentence {i+1}: {gold.get('sentence', 'N/A')}")
            print("-" * 70)

            for k in mismatched_keys:
                score = result.get(k)
                
                # Retrieve values safely for printing
                g_val = None
                p_val = None
                
                if k == 'stasis_configuration':
                    g_val = gold.get('stasis', {}).get('configuration')
                    p_val = pred.get('stasis', {}).get('configuration')
                    details = result.get('stasis_configuration_details', {})
                    print(f"  {k} (F1: {score:.2f}):")
                    print(f"    Gold: {g_val}")
                    print(f"    Pred: {p_val}")
                    if details.get('tp'):
                        print(f"    ✓ TP: {details['tp']}")
                    if details.get('fp'):
                        print(f"    ✗ FP: {details['fp']}")
                    if details.get('fn'):
                        print(f"    ✗ FN: {details['fn']}")
                elif k == 'stasis_projective':
                    g_val = gold.get('stasis', {}).get('projective')
                    p_val = pred.get('stasis', {}).get('projective')
                    details = result.get('stasis_projective_details', {})
                    print(f"  {k} (F1: {score:.2f}):")
                    print(f"    Gold: {g_val}")
                    print(f"    Pred: {p_val}")
                    if details.get('tp'):
                        print(f"    ✓ TP: {details['tp']}")
                    if details.get('fp'):
                        print(f"    ✗ FP: {details['fp']}")
                    if details.get('fn'):
                        print(f"    ✗ FN: {details['fn']}")
                else:
                    g_val = gold.get(k)
                    p_val = pred.get(k)
                    print(f"  {k} (score: {score:.2f}):")
                    print(f"    Gold: {g_val}")
                    print(f"    Pred: {p_val}")

def show_complete_comparison(gold_data, pred_data, all_results):
    """Show complete comparison for all annotations."""
    print("\n" + "="*70)
    print("COMPLETE COMPARISON")
    print("="*70)
    
    for i, (gold, pred, result) in enumerate(zip(gold_data, pred_data, all_results)):
        print(f"\n{'='*70}")
        print(f"Sentence {i+1}: {gold.get('sentence', 'N/A')}")
        print(f"{'='*70}")
        
        components = {
            'figure': (gold.get('figure'), pred.get('figure')),
            'ground': (gold.get('ground'), pred.get('ground')),
            'spatial_predicate': (gold.get('spatial_predicate'), pred.get('spatial_predicate')),
            'spatial_markers': (gold.get('spatial_markers'), pred.get('spatial_markers')),
            'dynamicity': (gold.get('dynamicity'), pred.get('dynamicity')),
            'stasis_configuration': (
                gold.get('stasis', {}).get('configuration'), 
                pred.get('stasis', {}).get('configuration')),
            'stasis_projective': (
                gold.get('stasis', {}).get('projective'), 
                pred.get('stasis', {}).get('projective'))
        }
        
        for comp in ['figure', 'ground', 'spatial_predicate', 'spatial_markers', 
                     'dynamicity', 'stasis_configuration', 'stasis_projective']:
            correct = result[comp]
            g, p = components[comp]
            
            if correct in [True, 1.0]:
                status = "✓ MATCH"
            elif correct is None:
                status = "○ SKIP"
            elif isinstance(correct, float) and 0 < correct < 1:
                status = f"◐ PARTIAL ({correct:.2f})"
            else:
                status = "✗ MISMATCH"
            
            print(f"\n  [{status}] {comp}:\n    Gold: {g}\n    Pred: {p}")

# ============================================================================
# PROCESSING
# ============================================================================

def process_single_file(gold_file, pred_file, eval_output_dir):
    """Process single evaluation and return metrics."""
    with open(gold_file, 'r', encoding='utf-8') as f:
        gold_data = json.load(f)
    with open(pred_file, 'r', encoding='utf-8') as f:
        pred_data = json.load(f)
    
    pred_data = post_process_predictions(pred_data)
    
    if len(gold_data) != len(pred_data):
        if DEBUG:
            print(f"Error: Length mismatch (gold: {len(gold_data)}, pred: {len(pred_data)})")
        return None, None, None
    
    all_results = [evaluate_annotation(g, p) for g, p in zip(gold_data, pred_data)]
    metrics = calculate_metrics(all_results)
    
    # Save individual evaluation file
    eval_output = {
        'metrics': metrics,
        'detailed_results': all_results
    }
    
    eval_file = eval_output_dir / f"{pred_file.stem}_evaluation.json"
    with open(eval_file, 'w', encoding='utf-8') as f:
        json.dump(eval_output, f, indent=2, ensure_ascii=False, default=float)
    
    return gold_data, pred_data, {'metrics': metrics, 'detailed_results': all_results}


def aggregate_metrics_across_runs(all_metrics_data):
    """Aggregate metrics across runs: compute mean and std."""
    aggregated = {}
    
    for model_key, runs_data in all_metrics_data.items():
        aggregated[model_key] = {}
        
        metric_names = set()
        for run_metrics in runs_data:
            metric_names.update(run_metrics.keys())
        
        for metric_name in metric_names:
            accuracies = [run[metric_name]['accuracy'] for run in runs_data if metric_name in run]
            
            if accuracies:
                mean = statistics.mean(accuracies)
                std = statistics.stdev(accuracies) if len(accuracies) > 1 else 0.0
                first_run = runs_data[0][metric_name]
                
                aggregated[model_key][metric_name] = {
                    'mean': mean,
                    'std': std,
                    'n_runs': len(accuracies),
                    'is_granular': first_run.get('is_granular', False),
                    'total': first_run.get('total', 0),
                    'n_contributing': first_run.get('n_contributing', 0)
                }
    
    return aggregated

# ============================================================================
# MAIN
# ============================================================================

def main():
    global DEBUG, SHOW_MISMATCHES, SHOW_COMPLETE
    
    # Simple paths: everything relative to script
    SCRIPT_DIR = Path(__file__).resolve().parent
    DATA_DIR = SCRIPT_DIR / 'data'
    OUTPUT_DIR = SCRIPT_DIR / '1_outputs'
    EVAL_OUTPUT_DIR = SCRIPT_DIR / '2_evaluation'
    EVAL_OUTPUT_DIR.mkdir(exist_ok=True)
    
    args = sys.argv[1:]
    
    # Process flags
    if '--debug' in args:
        DEBUG = True
        args.remove('--debug')
    if '--mismatches' in args:
        SHOW_MISMATCHES = True
        args.remove('--mismatches')
    if '--complete' in args:
        SHOW_COMPLETE = True
        args.remove('--complete')
    
    # Check for baseline flag
    if '--baseline' in args or '-baseline' in args:
        if '--baseline' in args:
            args.remove('--baseline')
        if '-baseline' in args:
            args.remove('-baseline')
        OUTPUT_DIR = OUTPUT_DIR / '1.1.baseline'
        EVAL_OUTPUT_DIR = EVAL_OUTPUT_DIR / 'baseline'
        EVAL_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        print(f"[BASELINE MODE] Evaluating from: {OUTPUT_DIR}")

    # Check for unified flag
    elif '--unified' in args or '-unified' in args:
        if '--unified' in args:
            args.remove('--unified')
        if '-unified' in args:
            args.remove('-unified')
        OUTPUT_DIR = SCRIPT_DIR / '1_outputs' / '1.2.unified'
        EVAL_OUTPUT_DIR = SCRIPT_DIR / '2_evaluation' / 'unified'
        EVAL_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        print(f"[UNIFIED MODE] Evaluating from: {OUTPUT_DIR}")

    # Check for multimodal flag (NUEVO)
    elif '--multimodal' in args or '-multimodal' in args:
        if '--multimodal' in args:
            args.remove('--multimodal')
        if '-multimodal' in args:
            args.remove('-multimodal')
        OUTPUT_DIR = SCRIPT_DIR / '1_outputs' / '1.3.multimodal'
        EVAL_OUTPUT_DIR = SCRIPT_DIR / '2_evaluation' / 'multimodal'
        EVAL_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        print(f"[MULTIMODAL MODE] Evaluating from: {OUTPUT_DIR}")
    
    # Check for specific file
    specific_file = None
    for i, arg in enumerate(args):
        if arg.startswith('--file='):
            specific_file = Path(arg.replace('--file=', ''))
            args.pop(i)
            break
    
    # Mode 1: Single file evaluation
    if specific_file:
        if not specific_file.exists():
            specific_file = OUTPUT_DIR / specific_file.name
            if not specific_file.exists():
                print(f"Error: File not found: {specific_file}")
                sys.exit(1)
        
        # Extract language from filename
        parts = specific_file.stem.split('_')
        lang = next((p for p in reversed(parts) if len(p) == 2 and p.isalpha()), None)
        
        if not lang:
            print(f"Error: Cannot determine language from: {specific_file.name}")
            sys.exit(1)
        
        gold_file = DATA_DIR / f'gold_standard_{lang}.json'
        if not gold_file.exists():
            print(f"Error: Gold standard not found: {gold_file}")
            sys.exit(1)
        
        print(f"Evaluating: {specific_file.name} (language: {lang})")
        
        gold_data, pred_data, result = process_single_file(gold_file, specific_file, EVAL_OUTPUT_DIR)
        
        if result:
            aggregated = aggregate_metrics_across_runs({specific_file.stem: [result['metrics']]})
            print_metrics_with_std(aggregated[specific_file.stem])
            
            if SHOW_MISMATCHES:
                find_mismatches(gold_data, pred_data, result['detailed_results'])
            if SHOW_COMPLETE:
                show_complete_comparison(gold_data, pred_data, result['detailed_results'])
        
        sys.exit(0)
    
    # Mode 2: Automatic search
    lang_filter = args[0] if args else None
    
    if not OUTPUT_DIR.exists():
        print(f"Error: Output directory not found: {OUTPUT_DIR}")
        sys.exit(1)
    
    print(f"Searching in: {OUTPUT_DIR}")
    if lang_filter:
        print(f"Language filter: {lang_filter}")
    
    # Find prediction files
    pred_files = []
    for filepath in OUTPUT_DIR.glob('*.json'):
        if 'evaluation' in filepath.name.lower():
            continue
        
        parts = filepath.stem.split('_')
        lang = next((p for p in reversed(parts) if len(p) == 2 and p.isalpha()), None)
        
        if lang and (not lang_filter or lang == lang_filter):
            pred_files.append((filepath, lang))
    
    if not pred_files:
        print(f"No prediction files found")
        sys.exit(1)
    
    print(f"Found {len(pred_files)} file(s)\n")
    
    # Process files
    all_metrics_by_model = {}
    detailed_by_file = {}
    
    for pred_file, lang in pred_files:
        gold_file = DATA_DIR / f'gold_standard_{lang}.json'
        if not gold_file.exists():
            continue
        
        print(f"Evaluating: {pred_file.name}", end=" ... ")
        
        gold_data, pred_data, result = process_single_file(gold_file, pred_file, EVAL_OUTPUT_DIR)
        
        if result:
            model_name = re.sub(r'_run\d+$', '', pred_file.stem)
            model_key = f"{model_name}_{lang}"
            
            if model_key not in all_metrics_by_model:
                all_metrics_by_model[model_key] = []
            
            all_metrics_by_model[model_key].append(result['metrics'])
            
            if SHOW_MISMATCHES or SHOW_COMPLETE:
                detailed_by_file[pred_file] = (gold_data, pred_data, result['detailed_results'])
            
            print("✓")
        else:
            print("✗")
    
    # Aggregate and display
    if all_metrics_by_model:
        print("\n" + "="*70)
        print("AGGREGATED RESULTS")
        print("="*70)
        
        aggregated = aggregate_metrics_across_runs(all_metrics_by_model)
        
        for model_key in sorted(aggregated.keys()):
            print(f"\n{model_key}:")
            print_metrics_with_std(aggregated[model_key])
        
        if SHOW_MISMATCHES:
            for pred_file, (g, p, r) in detailed_by_file.items():
                print(f"\n\nFile: {pred_file.name}")
                find_mismatches(g, p, r)
        
        if SHOW_COMPLETE:
            for pred_file, (g, p, r) in detailed_by_file.items():
                print(f"\n\nFile: {pred_file.name}")
                show_complete_comparison(g, p, r)
        
        # Save summary
        summary_file = EVAL_OUTPUT_DIR / 'evaluation_summary.json'
        with open(summary_file, 'w', encoding='utf-8') as f:
            json.dump(aggregated, f, indent=2, ensure_ascii=False, default=float)
        
        print(f"\n{'='*70}")
        print(f"Summary saved: {summary_file}")

if __name__ == "__main__":
    main()
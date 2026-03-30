import json
import warnings
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

warnings.filterwarnings("ignore")

def load_json(filepath):
    try:
        with open(filepath, 'r', encoding='utf-8') as f:
            return json.load(f)
    except FileNotFoundError:
        print(f"Error: Could not find {filepath}")
        return []

def get_data_for_window(data_list, start_time, end_time, modality_type):
    collected = []
    for item in data_list:
        item_start = item.get('start', item.get('timestamp', 0))
        if start_time <= item_start < end_time:
            if modality_type == 'visual':
                collected.append(item.get('description', ''))
            elif modality_type == 'dialogue':
                collected.append(item.get('text', ''))
            elif modality_type == 'sfx':
                collected.append(item.get('sound_type', ''))
    
    unique_items = list(dict.fromkeys(collected))
    return " ".join(unique_items).strip()

def get_sim(model, text1, text2):
    """Calculates similarity, defaults to 100% if both strings are legitimately empty."""
    if not text1.strip() and not text2.strip():
        return 100.0 
    if not text1.strip() or not text2.strip():
        return 0.0 # One is empty, one is not
        
    embeddings = model.encode([text1, text2])
    sim = cosine_similarity([embeddings[0]], [embeddings[1]])[0][0]
    return max(0, sim) * 100

def run_temporal_evaluation():
    print("1. Loading Semantic Model (all-MiniLM-L6-v2)...")
    model = SentenceTransformer('all-MiniLM-L6-v2')

    visuals = load_json("temp_workspace/visual_descriptions.json")
    dialogue = load_json("temp_workspace/dialogue.json")
    sfx = load_json("temp_workspace/audio_sfx.json")
    references = load_json("references/human_reference.json")

    print("\n" + "="*75)
    print("      ADVANCED TEMPORAL MULTIMODAL EVALUATION (10s Windows)")
    print("="*75)

    total_score = 0
    valid_windows = 0

    for ref in references:
        start_t = ref['start']
        end_t = ref['end']

        window_vis = get_data_for_window(visuals, start_t, end_t, 'visual')
        window_dial = get_data_for_window(dialogue, start_t, end_t, 'dialogue')
        window_sfx = get_data_for_window(sfx, start_t, end_t, 'sfx')

        # Score independently
        score_v = get_sim(model, ref['visual'], window_vis)
        score_d = get_sim(model, ref['dialogue'], window_dial)
        score_a = get_sim(model, ref['audio'], window_sfx)

        # Window Average
        window_avg = (score_v + score_d + score_a) / 3
        total_score += window_avg
        valid_windows += 1

        print(f"[{start_t}s-{end_t}s] Vis: {score_v:.1f}% | Dial: {score_d:.1f}% | SFX: {score_a:.1f}% --> AVG: {window_avg:.2f}%")

    final_average = total_score / valid_windows if valid_windows > 0 else 0

    print("-" * 75)
    print(f"OVERALL TEMPORAL PIPELINE SCORE: {final_average:.2f}%")
    print("="*75 + "\n")

if __name__ == "__main__":
    run_temporal_evaluation()
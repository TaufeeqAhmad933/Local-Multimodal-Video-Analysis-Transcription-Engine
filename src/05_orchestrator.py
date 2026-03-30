import json
import os

def load_json(filepath):
    """Helper function to load JSON data safely."""
    if os.path.exists(filepath):
        with open(filepath, 'r', encoding='utf-8') as f:
            return json.load(f)
    print(f"Warning: Could not find {filepath}")
    return []

def orchestrate_pipeline():
    print("1. Gathering extracted modalities from temp_workspace...")
    
    # Load all our pieces
    dialogue_data = load_json("temp_workspace/dialogue.json")
    sfx_data = load_json("temp_workspace/audio_sfx.json")
    visual_data = load_json("temp_workspace/visual_descriptions.json")

    print("2. Fusing data into master transcript...")
    
    # Clean up the dialogue data to just the essentials (timestamps and text)
    clean_dialogue = [
        {"start": round(d["start"], 2), "end": round(d["end"], 2), "text": d["text"].strip()} 
        for d in dialogue_data
    ]

    # Structure the final master document
    master_transcript = {
        "metadata": {
            "source_video": "sample.mp4",
            "total_dialogue_segments": len(clean_dialogue),
            "total_sfx_events": len(sfx_data),
            "total_visual_scenes": len(visual_data)
        },
        "modalities": {
            "visual_timeline": visual_data,
            "dialogue_timeline": clean_dialogue,
            "audio_sfx_timeline": sfx_data
        }
    }

    # Create an output directory for the final product
    output_dir = "output"
    os.makedirs(output_dir, exist_ok=True)
    output_file = f"{output_dir}/master_ground_truth.json"

    # Save the fused data
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(master_transcript, f, indent=4)

    print(f"\nSUCCESS! Master ground truth transcript generated and saved to: {output_file}")

if __name__ == "__main__":
    orchestrate_pipeline()
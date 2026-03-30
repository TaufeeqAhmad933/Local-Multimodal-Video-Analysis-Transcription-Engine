import whisper
import os
import json

def extract_dialogue(video_path, output_json="temp_workspace/dialogue.json"):
    print("Loading local Whisper model ('base' size)...")
    # 'base' is fast for development. You can upgrade to 'small' or 'medium' later for higher accuracy
    model = whisper.load_model("base") 

    print(f"Extracting and transcribing audio from: {video_path}...")
    # Whisper automatically handles extracting the audio from the mp4
    result = model.transcribe(video_path)

    # Ensure our temp directory exists
    os.makedirs(os.path.dirname(output_json), exist_ok=True)

    # We only want the specific segments with timestamps for our modular pipeline
    segments = result["segments"]
    
    # Save the output so the Orchestrator can use it later
    with open(output_json, "w", encoding="utf-8") as f:
        json.dump(segments, f, indent=4)

    print(f"Transcription complete! Saved {len(segments)} dialogue segments to {output_json}")
    return segments

if __name__ == "__main__":
    # Pointing to the root input media
    video_file = "input_media/sample.mp4"
    
    # Run it
    extract_dialogue(video_file)
import os
import json
import warnings
from moviepy.editor import VideoFileClip
from transformers import pipeline
import librosa

# Suppress some noisy HuggingFace warnings for a cleaner terminal
warnings.filterwarnings("ignore")

def extract_sfx(video_path, output_json="temp_workspace/audio_sfx.json"):
    print("1. Extracting audio track from video...")
    temp_audio = "temp_workspace/temp_audio.wav"
    
    # Ensure our temp directory exists
    os.makedirs(os.path.dirname(output_json), exist_ok=True)
    
    # Extract just the audio
    video = VideoFileClip(video_path)
    video.audio.write_audiofile(temp_audio, logger=None)
    
    print("2. Loading Audio SFX Model (this might take a minute on first run)...")
    # This model is specifically trained to detect background sounds/events
    classifier = pipeline("audio-classification", model="MIT/ast-finetuned-audioset-10-10-0.4593")
    
    print("3. Analyzing audio for background nuances (doors knocking, etc.)...")
    # Load the audio waveform
    y, sr = librosa.load(temp_audio, sr=16000) # 16kHz is what the model expects
    
    chunk_length_s = 5.0 # Analyze in 5-second windows
    chunk_samples = int(chunk_length_s * sr)
    
    sfx_events = []
    
    # Slide through the audio in chunks
    for i in range(0, len(y), chunk_samples):
        chunk = y[i:i + chunk_samples]
        if len(chunk) < sr: # Skip tiny leftover fragments at the very end
            continue
            
        start_time = i / sr
        end_time = (i + len(chunk)) / sr
        
        # Run the model on this chunk
        predictions = classifier(chunk)
        
        # Grab the most likely sound
        top_pred = predictions[0]
        
        # Filter out generic "Speech" since Whisper already handled that
        # and only keep sounds the model is relatively confident about
        if top_pred['score'] > 0.15 and top_pred['label'] != 'Speech':
            sfx_events.append({
                "start": round(start_time, 2),
                "end": round(end_time, 2),
                "sound_type": top_pred['label'],
                "confidence": round(top_pred['score'], 3)
            })
            
    # Save the background noise data for the orchestrator
    with open(output_json, "w", encoding="utf-8") as f:
        json.dump(sfx_events, f, indent=4)
        
    # Clean up the massive temp wav file to save space
    if os.path.exists(temp_audio):
        os.remove(temp_audio)
        
    print(f"SFX extraction complete! Saved {len(sfx_events)} background events to {output_json}")
    return sfx_events

if __name__ == "__main__":
    video_file = "input_media/sample.mp4"
    extract_sfx(video_file)
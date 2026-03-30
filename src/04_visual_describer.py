import cv2
import os
import json
import warnings
from PIL import Image
import torch
from transformers import BlipProcessor, BlipForConditionalGeneration

warnings.filterwarnings("ignore")


def describe_visuals(video_path, output_json="temp_workspace/visual_descriptions.json"):

    print("1. Loading BLIP image captioning model...")

    processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
    model = BlipForConditionalGeneration.from_pretrained("Salesforce/blip-image-captioning-base")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)

    print(f"2. Opening video: {video_path}")

    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)

    if fps == 0:
        print("Error: Could not read video framerate.")
        return []

    sample_rate_sec = 5
    frame_interval = int(fps * sample_rate_sec)

    visual_events = []
    current_frame = 0

    print(f"3. Analyzing video frames (1 frame every {sample_rate_sec} seconds)...")

    while cap.isOpened():

        ret, frame = cap.read()

        if not ret:
            break

        if current_frame % frame_interval == 0:

            timestamp = round(current_frame / fps, 2)

            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            pil_image = Image.fromarray(rgb_frame)

            inputs = processor(images=pil_image, return_tensors="pt").to(device)

            out = model.generate(**inputs)

            description = processor.decode(out[0], skip_special_tokens=True)

            visual_events.append({
                "timestamp": timestamp,
                "description": description
            })

            print(f"[{timestamp}s] Action spotted: {description}")

        current_frame += 1

    cap.release()

    os.makedirs(os.path.dirname(output_json), exist_ok=True)

    with open(output_json, "w", encoding="utf-8") as f:
        json.dump(visual_events, f, indent=4)

    print(f"\nVisual analysis complete! Saved {len(visual_events)} scene descriptions to {output_json}")

    return visual_events


if __name__ == "__main__":

    PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

    video_file = os.path.join(PROJECT_ROOT, "input_media", "sample.mp4")

    describe_visuals(video_file)


import os
from scenedetect import detect, ContentDetector
from moviepy.editor import VideoFileClip


def analyze_and_chop_video(video_path, output_audio_dir):
    """Detect scenes and extract audio chunks for each scene."""

    print(f"Analyzing video for natural cuts: {video_path}")

    # Detect scenes
    scene_list = detect(video_path, ContentDetector(threshold=27.0))

    print(f"Found {len(scene_list)} distinct scenes!")

    timestamp_buckets = []

    # Load video
    video = VideoFileClip(video_path)

    os.makedirs(output_audio_dir, exist_ok=True)

    # Loop through scenes
    for i, scene in enumerate(scene_list):

        start_time = scene[0].get_seconds()
        end_time = scene[1].get_seconds()

        start_str = scene[0].get_timecode()
        end_str = scene[1].get_timecode()

        print(f"Scene {i+1}: {start_str} -> {end_str}")

        timestamp_buckets.append({
            "scene_id": i + 1,
            "start_time": start_time,
            "end_time": end_time,
            "start_str": start_str,
            "end_str": end_str
        })

        # Extract audio chunk
        audio_chunk = video.subclip(start_time, end_time).audio

        audio_filename = os.path.join(output_audio_dir, f"scene_{i+1}_audio.wav")

        audio_chunk.write_audiofile(audio_filename, logger=None)

    video.close()

    return timestamp_buckets


if __name__ == "__main__":

    # Get project root directory automatically
    PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

    video_file = os.path.join(PROJECT_ROOT, "input_media", "sample.mp4")

    audio_out = os.path.join(PROJECT_ROOT, "temp_workspace", "audio_chunks")

    buckets = analyze_and_chop_video(video_file, audio_out)

    print("\nChopping complete. Ready for models.")

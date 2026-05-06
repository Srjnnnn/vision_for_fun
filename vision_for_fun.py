import cv2
import pyttsx3
import ollama
import threading
import sys
import time

def setup_tts():
    """Initializes the Text-to-Speech engine."""
    engine = pyttsx3.init()
    # Adjust speech rate to be a bit more conversational
    engine.setProperty('rate', 170) 
    return engine

def speak_text(text):
    """Runs the TTS engine in a blocking manner. Meant to be run in a thread."""
    engine = setup_tts()
    engine.say(text)
    engine.runAndWait()

def analyze_video_and_speak(frames):
    """Sends sampled frames from the video to local LLaVA and speaks the result."""
    print(f"\n[AI is analyzing the video clip...]")
    
    # We don't want to send all 300+ frames to the model.
    # Instead, we sample 4 evenly spaced frames to represent the 10 seconds of action.
    num_samples = 4
    if len(frames) < num_samples:
        sampled_frames = frames
    else:
        step = len(frames) // num_samples
        sampled_frames = [frames[i * step] for i in range(num_samples)]

    images_bytes = []
    for frame in sampled_frames:
        success, buffer = cv2.imencode('.jpg', frame)
        if success:
            images_bytes.append(buffer.tobytes())

    try:
        # Call the local open-source model via Ollama
        response = ollama.chat(
            model='llava',
            messages=[{
                'role': 'user',
                'content': 'Here are a few sequential frames from a short video. Describe the overall action or what is happening in this video clip clear, conversational sentences.',
                'images': images_bytes
            }]
        )
        
        description = response['message']['content']
        print(f"\n[Vision]: {description}")
        
        # Speak the description in a background thread so the camera feed doesn't freeze
        speech_thread = threading.Thread(target=speak_text, args=(description,))
        speech_thread.start()
        
    except ollama.ResponseError as e:
        print(f"\n[Error] {e}")
        print("Did you forget to run: `ollama run llava` in your terminal first?")
    except Exception as e:
        print(f"\n[Error] {e}")

def main():
    print("Initializing Camera...")
    # 0 is usually the default MacBook webcam
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("Error: Could not access the webcam.")
        sys.exit(1)

    print("\n=== Offline Video AI ===")
    print("Press [SPACEBAR] to record a 10-second video and analyze.")
    print("Press [Q] or [ESC] to quit.")
    print("=========================\n")

    is_recording = False
    record_start_time = 0
    video_frames = []
    RECORD_DURATION = 10  # Duration in seconds

    while True:
        # Read a frame from the webcam
        ret, frame = cap.read()
        if not ret:
            print("Failed to grab frame.")
            break

        # Create a copy for drawing UI elements on top
        display_frame = frame.copy()

        if is_recording:
            elapsed = time.time() - record_start_time
            video_frames.append(frame.copy())
            
            # Draw recording indicator and countdown
            time_left = max(0, int(RECORD_DURATION - elapsed))
            cv2.putText(display_frame, f"RECORDING... {time_left}s", (50, 50), 
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 3)
            
            # Check if 10 seconds have passed
            if elapsed >= RECORD_DURATION:
                is_recording = False
                print("\nRecording finished. Sending to AI...")
                # Run analysis in a separate thread to avoid freezing the video feed
                analysis_thread = threading.Thread(target=analyze_video_and_speak, args=(video_frames,))
                analysis_thread.start()
        else:
            cv2.putText(display_frame, "Press [SPACE] to record 10s video", (10, 30), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        # Show the live feed
        cv2.imshow('MacBook Vision Feed', display_frame)

        # Wait for a key press (1ms delay)
        key = cv2.waitKey(1) & 0xFF

        if key == ord(' ') and not is_recording:  # Spacebar pressed
            is_recording = True
            record_start_time = time.time()
            video_frames = []  # Reset the frame buffer
            print("\n[Recording started...]")
            
        elif key == ord('q') or key == 27:  # 'q' or 'ESC' pressed
            print("Exiting...")
            break

    # Clean up when done
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
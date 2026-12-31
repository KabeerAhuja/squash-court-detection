import modal
import json
import os
import tempfile
import base64
import cv2
from pathlib import Path
from google.cloud import storage
from google.oauth2 import service_account
import google.generativeai as genai

app = modal.App(
    name="squash-court-detection",
    image=(
        modal.Image.debian_slim()
        .apt_install(
            "ffmpeg", "libsm6", "libxext6", "libgl1", "libavcodec-extra", "libavformat-extra", "libavutil-dev", "libswscale-dev"
        )
        .pip_install(
            "google-cloud-storage",
            "google-generativeai",
            "opencv-python",
            "numpy"
        )
    )
)

@app.function(
    cpu=2,
    memory=4096,
    secrets=[modal.Secret.from_name("googlecloud-secret"), modal.Secret.from_name("gemini-secret")],
    timeout=1800
)
def detect_court_points(gcs_bucket: str, gcs_video_path: str, video_filename: str):
    """
    Process a squash court video to detect key court line intersection points using Gemini AI
    """
    print(f"🏸 Court Detection - Processing video: {video_filename}")
    video_stem = Path(video_filename).stem
    output_path = f"pipeline-V1/{video_stem}/annotated-points.json"

    # Initialize Google Cloud Storage
    service_account_info = json.loads(os.environ["SERVICE_ACCOUNT_JSON"])
    credentials = service_account.Credentials.from_service_account_info(service_account_info)
    storage_client = storage.Client(credentials=credentials)
    bucket = storage_client.bucket(gcs_bucket)
    
    # Initialize Gemini AI
    gemini_api_key = os.environ["GEMINI_API_KEY"]
    genai.configure(api_key=gemini_api_key)
    model = genai.GenerativeModel('gemini-2.0-flash-exp')

    # Squash court detection prompt
    detection_prompt = """
    For the provided real-life squash court image, which will consistently be 1080p (1920 pixels wide x 1080 pixels high), please identify the pixel coordinates (x, y) for the following key points.
    Context for Analysis:
    The camera angle is typically around 6 feet from the ground, positioned behind the squash court, looking into the court. This means the court will likely appear in a clear perspective, receding away from the camera.
    The lighting will generally be well-lit, but there may be instances of glare on the court surface or walls.
    While occlusions (e.g., players) might be present, the main defining lines should be sufficiently visible to allow for reasonable approximation of occluded points.
    The primary purpose of these points is to serve as reference points for a homography matrix, meaning their relative positioning and consistency across images is paramount, with an acceptable tolerance of approximately +/- 20 pixels for each point.
    When determining coordinates for real-life court features, please apply the following precise guidelines:
    Lines: Focus on the inner edge of the painted lines where they define the playing area. If lines appear faded, worn, or slightly obscured by glare/shadows, estimate their intended central path. If a line segment is partially occluded, use the visible portions to infer the complete line's trajectory.
    Intersections (e.g., 'T', Corners): Identify the exact geometric center of the intersection where the defining edges of the lines converge. If lines are slightly blurred or wide, pinpoint the midpoint of their clearest overlap. For points with significant partial occlusion, extrapolate the lines' paths from visible segments to estimate the intersection point.
    Wall/Floor Junctions: For points where lines or court boundaries visually meet a wall or edge, estimate the center pixel where the line/boundary appears to connect or terminate against that surface, always taking the court's perspective into account from the 6ft-behind-court vantage point.
    Please provide the pixel coordinates (x, y, where x is horizontal from left, y is vertical from top, with (0,0) at the top-left corner) for each of the following points:
    T (Center Court Intersection): The precise intersection point of the Short Line (the horizontal line across the court) and the Half-Court Line (the vertical line extending from the T towards the front wall).
    Front Right Point: The precise intersection of the Front Line (the horizontal line closest to the front wall) and the Right Side Wall. This is the corner of the playing area on the right side of the front wall.
    Front Left Point: The precise intersection of the Front Line (the horizontal line closest to the front wall) and the Left Side Wall. This is the corner of the playing area on the left side of the front wall.
    Right Short Wall Point: The precise intersection of the Short Line and the Right Side Wall.
    Left Short Wall Point: The precise intersection of the Short Line and the Left Side Wall.
    Right Service Box Point: The precise intersection of the Short Line and the diagonal line that forms the inner boundary of the Right Service Box.
    Left Service Box Point: The precise intersection of the Short Line and the diagonal line that forms the inner boundary of the Left Service Box.
    Please output the results as a JSON object, adhering to the following structure:
    {
    "image_dimensions": {
    "width": 1920,
    "height": 1080
    },
    "points": [
    {
    "name": "T",
    "x": null,
    "y": null,
    "confidence": "High/Medium/Low",
    "method_description": "Brief explanation of how the point was determined, noting any challenges."
    },
    {
    "name": "Front Right Point",
    "x": null,
    "y": null,
    "confidence": "High/Medium/Low",
    "method_description": "Brief explanation of how the point was determined, noting any challenges."
    },
    {
    "name": "Front Left Point",
    "x": null,
    "y": null,
    "confidence": "High/Medium/Low",
    "method_description": "Brief explanation of how the point was determined, noting any challenges."
    },
    {
    "name": "Right Short Wall Point",
    "x": null,
    "y": null,
    "confidence": "High/Medium/Low",
    "method_description": "Brief explanation of how the point was determined, noting any challenges."
    },
    {
    "name": "Left Short Wall Point",
    "x": null,
    "y": null,
    "confidence": "High/Medium/Low",
    "method_description": "Brief explanation of how the point was determined, noting any challenges."
    },
    {
    "name": "Right Service Box Point",
    "x": null,
    "y": null,
    "confidence": "High/Medium/Low",
    "method_description": "Brief explanation of how the point was determined, noting any challenges."
    },
    {
    "name": "Left Service Box Point",
    "x": null,
    "y": null,
    "confidence": "High/Medium/Low",
    "method_description": "Brief explanation of how the point was determined, noting any challenges."
    }
    ]
    }
    Please populate the x, y, confidence, and method_description fields for each point based on your analysis of the image.
    """

    # Check if video exists
    video_blob = bucket.blob(gcs_video_path)
    if not video_blob.exists():
        print(f"❌ Video {gcs_video_path} not found in gs://{gcs_bucket}/")
        return False

    print(f"🏸 Found video at gs://{gcs_bucket}/{gcs_video_path}")

    # Download video to temporary file
    with tempfile.NamedTemporaryFile(suffix='.mp4', delete=False) as temp_file:
        video_blob.download_to_filename(temp_file.name)
        video_path = temp_file.name

    try:
        # Extract frame from video
        cap = cv2.VideoCapture(video_path)
        
        # Skip to middle of video for better court visibility
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        middle_frame = total_frames // 2
        cap.set(cv2.CAP_PROP_POS_FRAMES, middle_frame)
        
        ret, frame = cap.read()
        cap.release()
        
        if not ret:
            print("❌ Failed to extract frame from video")
            return False

        # Get original frame dimensions
        frame_height, frame_width = frame.shape[:2]
        print(f"🏸 Original frame dimensions: {frame_width}x{frame_height}")
        
        # Convert frame to bytes for Gemini
        _, buffer = cv2.imencode('.jpg', frame)
        frame_bytes = buffer.tobytes()
        
        print("🏸 Analyzing court with Gemini...")

        # Prepare content for Gemini
        content_parts = [detection_prompt]
        
        # Add video frame
        video_frame_b64 = base64.b64encode(frame_bytes).decode('utf-8')
        content_parts.append({
            "inline_data": {
                "mime_type": "image/jpeg",
                "data": video_frame_b64
            }
        })
        
        # Generate content with Gemini
        response = model.generate_content(content_parts)
        
        # Parse JSON response
        response_text = response.text.strip()
        print(f"🏸 Gemini response length: {len(response_text)} characters")
        
        # Extract JSON from response (in case there's additional text)
        json_start = response_text.find('{')
        json_end = response_text.rfind('}') + 1
        
        if json_start != -1 and json_end != -1:
            json_text = response_text[json_start:json_end]
            gemini_result = json.loads(json_text)
            print("✅ Successfully analyzed squash court with Gemini")
        else:
            print("❌ No valid JSON found in Gemini response")
            return False

        # Process and scale coordinates if needed
        # Note: Gemini 2.0 should return coordinates for actual image size, but we'll include scaling logic just in case
        def scale_coordinates_if_needed(points_data, actual_width, actual_height):
            """Scale coordinates if Gemini used a different resolution"""
            # Check if scaling is needed by looking at coordinate ranges
            max_x = max_y = 0
            for point in points_data.get("points", []):
                if point.get("x") and point.get("y"):
                    max_x = max(max_x, point["x"])
                    max_y = max(max_y, point["y"])
            
            # If coordinates seem to be in a different scale, apply scaling
            if max_x > 0 and max_y > 0:
                if max_x <= 1000 and max_y <= 750:  # Gemini's typical internal resolution
                    print(f"🏸 Scaling coordinates from internal resolution to {actual_width}x{actual_height}")
                    x_scale = actual_width / 1000
                    y_scale = actual_height / 750
                    
                    for point in points_data["points"]:
                        if point.get("x") and point.get("y"):
                            point["x"] = int(point["x"] * x_scale)
                            point["y"] = int(point["y"] * y_scale)
            
            return points_data

        # Scale coordinates if necessary
        scaled_result = scale_coordinates_if_needed(gemini_result, frame_width, frame_height)
        
        # Prepare final results
        final_results = {
            "video_filename": video_filename,
            "video_stem": video_stem,
            "frame_dimensions": {
                "width": frame_width,
                "height": frame_height
            },
            "court_detection": scaled_result,
            "processing_metadata": {
                "model_used": "gemini-2.0-flash-exp",
                "frame_extracted_from": "middle_of_video",
                "total_video_frames": total_frames
            }
        }

        # Upload results to GCS
        print(f"🏸 Uploading results to gs://{gcs_bucket}/{output_path}")
        output_blob = bucket.blob(output_path)
        
        with tempfile.NamedTemporaryFile(mode='w', suffix='.json') as temp_json:
            json.dump(final_results, temp_json, indent=2)
            temp_json.flush()
            output_blob.upload_from_filename(temp_json.name)

        print(f"✅ Court detection complete for {video_filename}")
        return True

    except Exception as e:
        print(f"❌ Error processing video: {e}")
        return False
    
    finally:
        # Clean up temporary file
        if os.path.exists(video_path):
            os.unlink(video_path)

@app.local_entrypoint()
def main(video_filename: str):
    """
    Main entrypoint for squash court detection
    
    Args:
        video_filename: Name of the video file (e.g., "bay_club_game.mp4")
    """
    gcs_bucket = "boastiq"
    gcs_video_path = f"videos/{video_filename}"

    print(f"🏸 Running court detection for {video_filename}")
    print(f"🏸 Input: gs://{gcs_bucket}/{gcs_video_path}")
    print(f"🏸 Output: gs://{gcs_bucket}/pipeline-V1/{Path(video_filename).stem}/annotated-points.json")

    success = detect_court_points.remote(gcs_bucket, gcs_video_path, video_filename)
    
    if success:
        print(f"✅ Successfully processed {video_filename}")
    else:
        print(f"❌ Failed to process {video_filename}") 
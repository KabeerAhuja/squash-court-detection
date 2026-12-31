import os
import json
import logging
import sys
import argparse
from pathlib import Path
from typing import Dict, Any, Optional
import base64
import io

# Google Cloud imports
from google.cloud import storage
import google.generativeai as genai
from google.ai.generativelanguage_v1beta.types import content

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class SquashCourtDetector:
    def __init__(self, gemini_api_key: str, gcs_project_id: str):
        """
        Initialize the Squash Court Detector
        
        Args:
            gemini_api_key: Your Gemini API key
            gcs_project_id: Your Google Cloud Storage project ID
        """
        self.gemini_api_key = gemini_api_key
        self.gcs_project_id = gcs_project_id
        
        # Initialize Gemini AI
        genai.configure(api_key=gemini_api_key)
        self.model = genai.GenerativeModel('gemini-2.5-flash')
        
        # Initialize Google Cloud Storage client
        self.storage_client = storage.Client(project=gcs_project_id)
        
        # Squash court detection prompt
        self.detection_prompt = """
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
        code
        Json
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

    def check_video_exists(self, video_filename: str) -> bool:
        """
        Check if video exists in Google Cloud Storage
        
        Args:
            video_filename: Name of the video file (e.g., "bay_club_game.mp4")
            
        Returns:
            bool: True if video exists, False otherwise
        """
        try:
            bucket_name = "boastiq"
            blob_path = f"videos/{video_filename}"
            
            bucket = self.storage_client.bucket(bucket_name)
            blob = bucket.blob(blob_path)
            
            exists = blob.exists()
            logger.info(f"Video {blob_path} exists: {exists}")
            return exists
            
        except Exception as e:
            logger.error(f"Error checking video existence: {e}")
            return False

    def extract_video_frame(self, video_filename: str) -> Optional[tuple]:
        """
        Extract a frame from the video for analysis
        
        Args:
            video_filename: Name of the video file
            
        Returns:
            tuple: (frame_bytes, frame_width, frame_height) or None if extraction fails
        """
        try:
            import cv2
            import tempfile
            
            # Download video to temporary file
            bucket_name = "boastiq"
            blob_path = f"videos/{video_filename}"
            
            bucket = self.storage_client.bucket(bucket_name)
            blob = bucket.blob(blob_path)
            
            with tempfile.NamedTemporaryFile(delete=False, suffix='.mp4') as temp_file:
                blob.download_to_filename(temp_file.name)
                
                # Extract frame using OpenCV
                cap = cv2.VideoCapture(temp_file.name)
                
                # Skip to middle of video for better court visibility
                total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                middle_frame = total_frames // 2
                cap.set(cv2.CAP_PROP_POS_FRAMES, middle_frame)
                
                ret, frame = cap.read()
                
                if ret:
                    # Get original frame dimensions
                    frame_height, frame_width = frame.shape[:2]
                    logger.info(f"Original frame dimensions: {frame_width}x{frame_height}")
                    
                    # Convert frame to bytes
                    _, buffer = cv2.imencode('.jpg', frame)
                    frame_bytes = buffer.tobytes()
                    
                    cap.release()
                    # Clean up temp file
                    os.unlink(temp_file.name)
                    return (frame_bytes, frame_width, frame_height)
                else:
                    logger.error("Failed to extract frame from video")
                    cap.release()
                    os.unlink(temp_file.name)
                    return None
                    
        except Exception as e:
            logger.error(f"Error extracting video frame: {e}")
            return None

    def scale_gemini_coordinates(self, court_points: Dict[str, Any], 
                                frame_width: int, frame_height: int) -> Dict[str, Any]:
        """
        Scale Gemini coordinates from 1000x750 to actual frame dimensions
        
        Args:
            court_points: Dictionary of court points from Gemini (based on 1000x750)
            frame_width: Actual frame width
            frame_height: Actual frame height
            
        Returns:
            Dict with scaled coordinates
        """
        # Gemini's internal image resolution
        gemini_width = 1000
        gemini_height = 750
        
        # Calculate scaling factors
        x_scale = frame_width / gemini_width
        y_scale = frame_height / gemini_height
        
        logger.info(f"Scaling coordinates: {gemini_width}x{gemini_height} → {frame_width}x{frame_height}")
        logger.info(f"Scale factors: x={x_scale:.3f}, y={y_scale:.3f}")
        
        scaled_points = {}
        for point_name, coords in court_points.items():
            if coords and coords.get('x') is not None and coords.get('y') is not None:
                original_x, original_y = coords['x'], coords['y']
                scaled_x = int(original_x * x_scale)
                scaled_y = int(original_y * y_scale)
                
                scaled_points[point_name] = {"x": scaled_x, "y": scaled_y}
                logger.debug(f"{point_name}: ({original_x}, {original_y}) → ({scaled_x}, {scaled_y})")
            else:
                scaled_points[point_name] = coords
        
        return scaled_points

    def upload_reference_image(self) -> str:
        """
        Reference image functionality removed - now analyzing courts directly from video frames
        """
        logger.info("Reference image functionality disabled - analyzing court directly from video frame")
        return None

    def analyze_court_with_gemini(self, video_frame_bytes: bytes) -> Optional[Dict[str, Any]]:
        """
        Analyze video frame with Gemini to detect squash court points
        
        Args:
            video_frame_bytes: Video frame as bytes
            
        Returns:
            Dict containing detected squash court points or None if analysis fails
        """
        try:
            # Prepare the content for Gemini
            content_parts = [self.detection_prompt]
            
            # Add video frame
            video_frame_b64 = base64.b64encode(video_frame_bytes).decode('utf-8')
            content_parts.append({
                "inline_data": {
                    "mime_type": "image/jpeg",
                    "data": video_frame_b64
                }
            })
            
            # Generate content with Gemini
            response = self.model.generate_content(content_parts)
            
            # Parse JSON response
            response_text = response.text.strip()
            
            # Extract JSON from response (in case there's additional text)
            json_start = response_text.find('{')
            json_end = response_text.rfind('}') + 1
            
            if json_start != -1 and json_end != -1:
                json_text = response_text[json_start:json_end]
                result = json.loads(json_text)
                logger.info("Successfully analyzed squash court with Gemini")
                return result
            else:
                logger.error("No valid JSON found in Gemini response")
                return None
                
        except Exception as e:
            logger.error(f"Error analyzing court with Gemini: {e}")
            return None

    def save_results_to_gcs(self, video_filename: str, results: Dict[str, Any]) -> bool:
        """
        Save analysis results to Google Cloud Storage
        
        Args:
            video_filename: Original video filename
            results: Analysis results dictionary
            
        Returns:
            bool: True if save successful, False otherwise
        """
        try:
            # Extract video name without extension
            video_name = Path(video_filename).stem
            
            # Define output path
            bucket_name = "boastiq"
            output_path = f"pipeline-V1/{video_name}/annotated-points.json"
            
            # Convert results to JSON string
            json_data = json.dumps(results, indent=2)
            
            # Upload to GCS
            bucket = self.storage_client.bucket(bucket_name)
            blob = bucket.blob(output_path)
            
            blob.upload_from_string(json_data, content_type='application/json')
            
            logger.info(f"Results saved to gs://{bucket_name}/{output_path}")
            return True
            
        except Exception as e:
            logger.error(f"Error saving results to GCS: {e}")
            return False

    def process_video(self, video_filename: str) -> bool:
        """
        Main function to process a video and detect squash court points
        
        Args:
            video_filename: Name of the video file (e.g., "bay_club_game.mp4")
            
        Returns:
            bool: True if processing successful, False otherwise
        """
        logger.info(f"Starting processing for video: {video_filename}")
        
        # Step 1: Check if video exists
        if not self.check_video_exists(video_filename):
            logger.error(f"Video {video_filename} not found in gs://boastiq/videos/")
            return False
        
        # Step 2: Extract frame from video
        frame_data = self.extract_video_frame(video_filename)
        if frame_data is None:
            logger.error("Failed to extract frame from video")
            return False
        
        frame_bytes, frame_width, frame_height = frame_data

        # Step 3: Analyze with Gemini (no reference image needed)
        results = self.analyze_court_with_gemini(frame_bytes)
        if results is None:
            logger.error("Failed to analyze court with Gemini")
            return False
        
        # Step 4: Scale coordinates back to original frame size
        original_court_points = results.get("court_points", {})
        scaled_court_points = self.scale_gemini_coordinates(original_court_points, frame_width, frame_height)
        
        # Update results with both original and scaled coordinates
        results["court_points_original_gemini"] = original_court_points  # 1000x750 coordinates
        results["court_points"] = scaled_court_points  # Scaled to actual frame size
        results["frame_dimensions"]["original_width"] = frame_width
        results["frame_dimensions"]["original_height"] = frame_height

        # Step 5: Save results to GCS
        if self.save_results_to_gcs(video_filename, results):
            logger.info(f"Successfully processed {video_filename}")
            return True
        else:
            logger.error("Failed to save results")
            return False


def main():
    """
    Squash Court Detector - Analyze videos to detect court line intersection points
    """
    # Set up command line argument parsing
    parser = argparse.ArgumentParser(description='Detect squash court line intersection points from video')
    parser.add_argument('video_filename', help='Name of the video file (e.g., "conrad_tall_dude_G1.mp4")')
    parser.add_argument('--api-key', default=os.environ.get("GEMINI_API_KEY"), 
                       help='Gemini API key (default: GEMINI_API_KEY environment variable)')
    parser.add_argument('--project-id', default="boastiq", 
                       help='Google Cloud Storage project ID (default: boastiq)')
    
    args = parser.parse_args()
    
    # Configuration
    GEMINI_API_KEY = args.api_key
    GCS_PROJECT_ID = args.project_id
    video_filename = args.video_filename
    
    print(f"🎬 Processing video: {video_filename}")
    print(f"📁 Project ID: {GCS_PROJECT_ID}")
    
    # Initialize detector
    detector = SquashCourtDetector(GEMINI_API_KEY, GCS_PROJECT_ID)
    
    # Process video
    success = detector.process_video(video_filename)
    
    if success:
        print(f"✅ Successfully processed {video_filename}")
        print(f"📄 Results saved to gs://boastiq/pipeline-V1/{Path(video_filename).stem}/annotated-points.json")
    else:
        print(f"❌ Failed to process {video_filename}")


if __name__ == "__main__":
    main()
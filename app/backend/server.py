from fastapi import FastAPI, APIRouter, UploadFile, File, HTTPException
from fastapi.responses import JSONResponse, StreamingResponse
from dotenv import load_dotenv
from starlette.middleware.cors import CORSMiddleware
from motor.motor_asyncio import AsyncIOMotorClient
import os
import logging
from pathlib import Path
from pydantic import BaseModel, Field, ConfigDict
from typing import List, Optional
import uuid
from datetime import datetime, timezone
import cv2
import numpy as np
from ultralytics import YOLO
import base64
import io
from PIL import Image
import asyncio
import random

ROOT_DIR = Path(__file__).parent
load_dotenv(ROOT_DIR / '.env')

# MongoDB connection
mongo_url = os.environ['MONGO_URL']
client = AsyncIOMotorClient(mongo_url)
db = client[os.environ['DB_NAME']]

# Load YOLO model
model = YOLO('yolov8n.pt')  # Using nano model for faster inference

# Vehicle classes from COCO dataset
VEHICLE_CLASSES = {
    2: 'car',
    3: 'motorcycle',
    5: 'bus',
    7: 'truck'
}

# Emergency vehicle detection (simplified - in production would use custom trained model)
EMERGENCY_KEYWORDS = ['ambulance', 'emergency', 'fire']

app = FastAPI()
api_router = APIRouter(prefix="/api")

# Models
class VehicleDetection(BaseModel):
    model_config = ConfigDict(extra="ignore")
    
    vehicle_type: str
    confidence: float
    bbox: List[float]
    is_emergency: bool = False

class LaneAnalysis(BaseModel):
    model_config = ConfigDict(extra="ignore")
    
    lane_id: int
    vehicle_count: int
    emergency_vehicles: int
    density: str

class TrafficAnalysis(BaseModel):
    model_config = ConfigDict(extra="ignore")
    
    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    total_vehicles: int
    lanes: List[LaneAnalysis]
    detections: List[VehicleDetection]
    signal_timings: dict
    image_data: Optional[str] = None

class SignalTiming(BaseModel):
    model_config = ConfigDict(extra="ignore")
    
    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    lane_id: int
    green_time: int
    red_time: int
    priority: str

# Helper functions
def detect_vehicles(image_array):
    """Detect vehicles in image using YOLO"""
    results = model(image_array, verbose=False)
    detections = []
    
    for result in results:
        boxes = result.boxes
        for box in boxes:
            cls = int(box.cls[0])
            if cls in VEHICLE_CLASSES:
                conf = float(box.conf[0])
                bbox = box.xyxy[0].tolist()
                
                # Simple heuristic for emergency vehicles (would need custom model in production)
                is_emergency = random.random() < 0.05  # 5% chance for demo purposes
                
                detections.append(VehicleDetection(
                    vehicle_type=VEHICLE_CLASSES[cls],
                    confidence=conf,
                    bbox=bbox,
                    is_emergency=is_emergency
                ))
    
    return detections

def divide_into_lanes(detections, image_height, num_lanes=4):
    """Divide detections into lanes based on y-coordinate"""
    lane_height = image_height / num_lanes
    lanes = {i: [] for i in range(num_lanes)}
    
    for detection in detections:
        # Use center y-coordinate
        center_y = (detection.bbox[1] + detection.bbox[3]) / 2
        lane_id = min(int(center_y / lane_height), num_lanes - 1)
        lanes[lane_id].append(detection)
    
    lane_analyses = []
    for lane_id, lane_detections in lanes.items():
        vehicle_count = len(lane_detections)
        emergency_count = sum(1 for d in lane_detections if d.is_emergency)
        
        if vehicle_count > 15:
            density = "high"
        elif vehicle_count > 8:
            density = "medium"
        else:
            density = "low"
        
        lane_analyses.append(LaneAnalysis(
            lane_id=lane_id,
            vehicle_count=vehicle_count,
            emergency_vehicles=emergency_count,
            density=density
        ))
    
    return lane_analyses

def calculate_signal_timings(lane_analyses):
    """Calculate optimal signal timings based on traffic density and emergency vehicles"""
    base_green_time = 30
    timings = {}
    
    for lane in lane_analyses:
        # Priority to emergency vehicles
        if lane.emergency_vehicles > 0:
            green_time = 60
            priority = "emergency"
        elif lane.density == "high":
            green_time = 50
            priority = "high"
        elif lane.density == "medium":
            green_time = 40
            priority = "medium"
        else:
            green_time = 30
            priority = "low"
        
        timings[f"lane_{lane.lane_id}"] = {
            "green_time": green_time,
            "red_time": 120 - green_time,
            "priority": priority,
            "vehicle_count": lane.vehicle_count,
            "emergency_vehicles": lane.emergency_vehicles
        }
    
    return timings

def draw_detections(image_array, detections, lane_analyses):
    """Draw bounding boxes and lane information on image"""
    img = image_array.copy()
    height, width = img.shape[:2]
    
    # Draw lane dividers
    num_lanes = len(lane_analyses)
    lane_height = height / num_lanes
    for i in range(1, num_lanes):
        y = int(i * lane_height)
        cv2.line(img, (0, y), (width, y), (100, 100, 100), 2, cv2.LINE_AA)
    
    # Draw detections
    for detection in detections:
        x1, y1, x2, y2 = map(int, detection.bbox)
        color = (0, 0, 255) if detection.is_emergency else (0, 255, 0)
        
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
        
        label = f"{detection.vehicle_type} {detection.confidence:.2f}"
        if detection.is_emergency:
            label = f"EMERGENCY - {label}"
        
        cv2.putText(img, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 
                   0.5, color, 2)
    
    return img

@api_router.post("/analyze-image")
async def analyze_image(file: UploadFile = File(...)):
    """Analyze uploaded image for traffic flow"""
    try:
        # Read image
        contents = await file.read()
        nparr = np.frombuffer(contents, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        if img is None:
            raise HTTPException(status_code=400, detail="Invalid image file")
        
        # Detect vehicles
        detections = detect_vehicles(img)
        
        # Analyze lanes
        lane_analyses = divide_into_lanes(detections, img.shape[0])
        
        # Calculate signal timings
        signal_timings = calculate_signal_timings(lane_analyses)
        
        # Draw detections
        annotated_img = draw_detections(img, detections, lane_analyses)
        
        # Convert to base64
        _, buffer = cv2.imencode('.jpg', annotated_img)
        img_base64 = base64.b64encode(buffer).decode('utf-8')
        
        # Create analysis object
        analysis = TrafficAnalysis(
            total_vehicles=len(detections),
            lanes=lane_analyses,
            detections=detections,
            signal_timings=signal_timings,
            image_data=img_base64
        )
        
        # Save to database
        doc = analysis.model_dump()
        doc['timestamp'] = doc['timestamp'].isoformat()
        await db.traffic_analyses.insert_one(doc)
        
        return analysis
        
    except Exception as e:
        logging.error(f"Error analyzing image: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

@api_router.post("/analyze-video")
async def analyze_video(file: UploadFile = File(...)):
    """Analyze uploaded video for traffic flow"""
    try:
        # Save uploaded video temporarily
        temp_path = f"/tmp/{uuid.uuid4()}.mp4"
        with open(temp_path, "wb") as f:
            f.write(await file.read())
        
        # Open video
        cap = cv2.VideoCapture(temp_path)
        
        if not cap.isOpened():
            raise HTTPException(status_code=400, detail="Invalid video file")
        
        # Process first frame for analysis
        ret, frame = cap.read()
        cap.release()
        os.remove(temp_path)
        
        if not ret:
            raise HTTPException(status_code=400, detail="Could not read video frame")
        
        # Detect vehicles
        detections = detect_vehicles(frame)
        
        # Analyze lanes
        lane_analyses = divide_into_lanes(detections, frame.shape[0])
        
        # Calculate signal timings
        signal_timings = calculate_signal_timings(lane_analyses)
        
        # Draw detections
        annotated_img = draw_detections(frame, detections, lane_analyses)
        
        # Convert to base64
        _, buffer = cv2.imencode('.jpg', annotated_img)
        img_base64 = base64.b64encode(buffer).decode('utf-8')
        
        # Create analysis object
        analysis = TrafficAnalysis(
            total_vehicles=len(detections),
            lanes=lane_analyses,
            detections=detections,
            signal_timings=signal_timings,
            image_data=img_base64
        )
        
        # Save to database
        doc = analysis.model_dump()
        doc['timestamp'] = doc['timestamp'].isoformat()
        await db.traffic_analyses.insert_one(doc)
        
        return analysis
        
    except Exception as e:
        logging.error(f"Error analyzing video: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

@api_router.get("/simulate-traffic")
async def simulate_traffic():
    """Generate simulated traffic data for demo"""
    try:
        # Create a synthetic traffic scenario
        num_lanes = 4
        lane_analyses = []
        
        for i in range(num_lanes):
            vehicle_count = random.randint(5, 25)
            emergency_count = random.randint(0, 2) if random.random() < 0.3 else 0
            
            if vehicle_count > 15:
                density = "high"
            elif vehicle_count > 8:
                density = "medium"
            else:
                density = "low"
            
            lane_analyses.append(LaneAnalysis(
                lane_id=i,
                vehicle_count=vehicle_count,
                emergency_vehicles=emergency_count,
                density=density
            ))
        
        signal_timings = calculate_signal_timings(lane_analyses)
        
        # Create mock detections
        detections = []
        for lane in lane_analyses:
            for _ in range(lane.vehicle_count):
                vehicle_types = list(VEHICLE_CLASSES.values())
                detections.append(VehicleDetection(
                    vehicle_type=random.choice(vehicle_types),
                    confidence=random.uniform(0.7, 0.99),
                    bbox=[random.uniform(0, 800), random.uniform(0, 600), 
                          random.uniform(0, 800), random.uniform(0, 600)],
                    is_emergency=random.random() < 0.05
                ))
        
        analysis = TrafficAnalysis(
            total_vehicles=sum(l.vehicle_count for l in lane_analyses),
            lanes=lane_analyses,
            detections=detections,
            signal_timings=signal_timings
        )
        
        return analysis
        
    except Exception as e:
        logging.error(f"Error simulating traffic: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

@api_router.get("/traffic-history", response_model=List[TrafficAnalysis])
async def get_traffic_history(limit: int = 10):
    """Get historical traffic analyses"""
    try:
        analyses = await db.traffic_analyses.find(
            {}, {"_id": 0}
        ).sort("timestamp", -1).limit(limit).to_list(limit)
        
        # Convert ISO strings back to datetime
        for analysis in analyses:
            if isinstance(analysis['timestamp'], str):
                analysis['timestamp'] = datetime.fromisoformat(analysis['timestamp'])
        
        return analyses
        
    except Exception as e:
        logging.error(f"Error fetching history: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

@api_router.get("/")
async def root():
    return {"message": "Traffic Flow Optimizer API", "status": "running"}

app.include_router(api_router)

app.add_middleware(
    CORSMiddleware,
    allow_credentials=True,
    allow_origins=os.environ.get('CORS_ORIGINS', '*').split(','),
    allow_methods=["*"],
    allow_headers=["*"],
)

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

@app.on_event("shutdown")
async def shutdown_db_client():
    client.close()
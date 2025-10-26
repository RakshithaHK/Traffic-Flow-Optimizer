import requests
import sys
import json
import io
from datetime import datetime
from PIL import Image
import numpy as np

class TrafficFlowAPITester:
    def __init__(self, base_url="https://laneguard.preview.emergentagent.com"):
        self.base_url = base_url
        self.api_url = f"{base_url}/api"
        self.tests_run = 0
        self.tests_passed = 0
        self.test_results = []

    def log_test(self, name, success, details=""):
        """Log test result"""
        self.tests_run += 1
        if success:
            self.tests_passed += 1
            print(f"✅ {name} - PASSED")
        else:
            print(f"❌ {name} - FAILED: {details}")
        
        self.test_results.append({
            "test": name,
            "status": "PASSED" if success else "FAILED",
            "details": details
        })

    def run_test(self, name, method, endpoint, expected_status, data=None, files=None):
        """Run a single API test"""
        url = f"{self.api_url}/{endpoint}" if endpoint else self.api_url
        headers = {}
        
        print(f"\n🔍 Testing {name}...")
        print(f"   URL: {url}")
        
        try:
            if method == 'GET':
                response = requests.get(url, headers=headers, timeout=30)
            elif method == 'POST':
                if files:
                    response = requests.post(url, files=files, timeout=60)
                else:
                    headers['Content-Type'] = 'application/json'
                    response = requests.post(url, json=data, headers=headers, timeout=30)

            success = response.status_code == expected_status
            
            if success:
                self.log_test(name, True)
                try:
                    return True, response.json()
                except:
                    return True, response.text
            else:
                self.log_test(name, False, f"Expected {expected_status}, got {response.status_code}. Response: {response.text[:200]}")
                return False, {}

        except Exception as e:
            self.log_test(name, False, f"Exception: {str(e)}")
            return False, {}

    def create_test_image(self):
        """Create a simple test image"""
        # Create a simple RGB image
        img = Image.new('RGB', (640, 480), color='blue')
        
        # Convert to bytes
        img_bytes = io.BytesIO()
        img.save(img_bytes, format='JPEG')
        img_bytes.seek(0)
        
        return img_bytes

    def test_root_endpoint(self):
        """Test root API endpoint"""
        return self.run_test(
            "Root API Endpoint",
            "GET",
            "",
            200
        )

    def test_simulate_traffic(self):
        """Test traffic simulation endpoint"""
        success, response = self.run_test(
            "Traffic Simulation",
            "GET", 
            "simulate-traffic",
            200
        )
        
        if success and isinstance(response, dict):
            # Validate response structure
            required_fields = ['total_vehicles', 'lanes', 'signal_timings']
            missing_fields = [field for field in required_fields if field not in response]
            
            if missing_fields:
                self.log_test("Traffic Simulation Response Structure", False, f"Missing fields: {missing_fields}")
                return False, response
            
            # Check lanes structure
            if 'lanes' in response and len(response['lanes']) > 0:
                lane = response['lanes'][0]
                lane_fields = ['lane_id', 'vehicle_count', 'emergency_vehicles', 'density']
                missing_lane_fields = [field for field in lane_fields if field not in lane]
                
                if missing_lane_fields:
                    self.log_test("Lane Structure Validation", False, f"Missing lane fields: {missing_lane_fields}")
                else:
                    self.log_test("Lane Structure Validation", True)
            
            # Check signal timings
            if 'signal_timings' in response and response['signal_timings']:
                timing_key = list(response['signal_timings'].keys())[0]
                timing = response['signal_timings'][timing_key]
                timing_fields = ['green_time', 'red_time', 'priority']
                missing_timing_fields = [field for field in timing_fields if field not in timing]
                
                if missing_timing_fields:
                    self.log_test("Signal Timing Structure", False, f"Missing timing fields: {missing_timing_fields}")
                else:
                    self.log_test("Signal Timing Structure", True)
        
        return success, response

    def test_analyze_image(self):
        """Test image analysis endpoint"""
        test_image = self.create_test_image()
        files = {'file': ('test_image.jpg', test_image, 'image/jpeg')}
        
        success, response = self.run_test(
            "Image Analysis",
            "POST",
            "analyze-image", 
            200,
            files=files
        )
        
        if success and isinstance(response, dict):
            # Validate response structure
            required_fields = ['total_vehicles', 'lanes', 'detections', 'signal_timings']
            missing_fields = [field for field in required_fields if field not in response]
            
            if missing_fields:
                self.log_test("Image Analysis Response Structure", False, f"Missing fields: {missing_fields}")
            else:
                self.log_test("Image Analysis Response Structure", True)
                
                # Check if image_data is present (base64 encoded image)
                if 'image_data' in response and response['image_data']:
                    self.log_test("Annotated Image Generation", True)
                else:
                    self.log_test("Annotated Image Generation", False, "No image_data in response")
        
        return success, response

    def test_analyze_video(self):
        """Test video analysis endpoint - using image as mock video"""
        # Create a simple test "video" file (using image for testing)
        test_image = self.create_test_image()
        files = {'file': ('test_video.mp4', test_image, 'video/mp4')}
        
        success, response = self.run_test(
            "Video Analysis",
            "POST",
            "analyze-video",
            200,
            files=files
        )
        
        if success and isinstance(response, dict):
            # Validate response structure (same as image analysis)
            required_fields = ['total_vehicles', 'lanes', 'detections', 'signal_timings']
            missing_fields = [field for field in required_fields if field not in response]
            
            if missing_fields:
                self.log_test("Video Analysis Response Structure", False, f"Missing fields: {missing_fields}")
            else:
                self.log_test("Video Analysis Response Structure", True)
        
        return success, response

    def test_traffic_history(self):
        """Test traffic history endpoint"""
        return self.run_test(
            "Traffic History",
            "GET",
            "traffic-history",
            200
        )

    def run_all_tests(self):
        """Run all API tests"""
        print("🚀 Starting Traffic Flow Optimizer API Tests")
        print(f"   Base URL: {self.base_url}")
        print("=" * 60)

        # Test all endpoints
        self.test_root_endpoint()
        self.test_simulate_traffic()
        self.test_analyze_image()
        self.test_analyze_video()
        self.test_traffic_history()

        # Print summary
        print("\n" + "=" * 60)
        print(f"📊 Test Summary: {self.tests_passed}/{self.tests_run} tests passed")
        
        if self.tests_passed == self.tests_run:
            print("🎉 All tests passed!")
            return 0
        else:
            print("⚠️  Some tests failed. Check the details above.")
            return 1

def main():
    tester = TrafficFlowAPITester()
    return tester.run_all_tests()

if __name__ == "__main__":
    sys.exit(main())
#!/home/pemra/anaconda3/envs/IAT/bin/python3
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Imu, LaserScan, Image
from ackermann_msgs.msg import AckermannDrive
from geometry_msgs.msg import PointStamped, PoseStamped
import math, torch, cv2, numpy as np
import torch.nn as nn
from cv_bridge import CvBridge
from ultralytics import YOLO
from nav_msgs.msg import Path
from torchvision import transforms
import os 
import sys
print(f"--- 현재 실행 중인 파이썬 ---")
print(sys.executable)
# ---------------------------------
sys.path.append("/home/pemra/LowLightEnhancemnt/IAT_enhance")

from train_1030 import IAT_Student_BN
import torch
import time
from datetime import datetime
from .niqe import niqe
from PIL import Image

dizin = os.getcwd() + "/src/autonomous_controller/config/"
waypoints = "path1.csv"

LOOK_HEAD_DISTANCE = 6.0

# TURN_LEFT_DURATION = 22      
# STRAIGHT_LEFT_DURATION = 20  
# RETURN_RIGHT_DURATION = 22  
# STRAIGHT_RIGHT_DURATION = 20 
TURN_LEFT_DURATION = 5  
STRAIGHT_LEFT_DURATION = 30  
RETURN_RIGHT_STRONG_DURATION = 10
RETURN_RIGHT_WEAK_DURATION = 10
STRAIGHT_RIGHT_DURATION = 20

# RETURN_RIGHT_DURATION = 15 


class NeuralNetwork(nn.Module):
    def __init__(self):
        super(NeuralNetwork, self).__init__()
        self.layer1 = nn.Linear(6, 32)
        self.layer2 = nn.Linear(32, 16)
        self.output = nn.Linear(16, 2)

    def forward(self, x):
        x = torch.relu(self.layer1(x))
        x = torch.relu(self.layer2(x))
        x = self.output(x)
        return x


def euler_from_quaternion(x, y, z, w):
    t0 = +2.0 * (w * x + y * z)
    t1 = +1.0 - 2.0 * (x * x + y * y)
    roll_x = math.atan2(t0, t1)
    t2 = +2.0 * (w * y - z * x)
    t2 = +1.0 if t2 > +1.0 else t2
    t2 = -1.0 if t2 < -1.0 else t2
    pitch_y = math.asin(t2)
    t3 = +2.0 * (w * z + x * y)
    t4 = +1.0 - 2.0 * (y * y + z * z)
    yaw_z = math.atan2(t3, t4)
    return yaw_z


def dx_dy_calc(x_location, y_location, path):
    global LOOK_HEAD_DISTANCE
    look_head_distance = LOOK_HEAD_DISTANCE
    closest_point_index = 0
    min_distance = float('inf')
    for i, (x, y) in enumerate(path):
        distance = math.sqrt((x - x_location) ** 2 + (y - y_location) ** 2)
        if distance < min_distance:
            min_distance = distance
            closest_point_index = i
    look_ahead_index = closest_point_index
    while look_ahead_index < len(path):
        x, y = path[look_ahead_index]
        distance = math.sqrt((x - x_location) ** 2 + (y - y_location) ** 2)
        if distance > look_head_distance:
            break
        look_ahead_index += 1
        if look_ahead_index == len(path):
            break
    if look_ahead_index == len(path):
        dx, dy = 0.0, 0.0
    else:
        target_x, target_y = path[look_ahead_index]
        dx, dy = target_x - x_location, target_y - y_location
    return dx, dy


def obstacle_detect(min_val, limit):
    return 1 if min_val < limit else 0


def prepare_waypoints(waypoints):
    with open(waypoints, 'r') as file:
        path = np.loadtxt(file, delimiter=',')
    new_x = np.interp(np.arange(0, len(path), 0.3),
                      np.arange(0, len(path)), path[:, 0])
    new_y = np.interp(np.arange(0, len(path), 0.3),
                      np.arange(0, len(path)), path[:, 1])
    return list(zip(new_x, new_y))


class OtonomSurus(Node):
    def __init__(self):
        super().__init__('otonom_surus')

        self.subscription = self.create_subscription(Imu, '/imu', self.imu_callback, 10)
        self.publisher_cmd = self.create_publisher(AckermannDrive, '/cmd_ackermann', 10)
        self.subscription = self.create_subscription(PointStamped, '/vehicle/gps', self.gps_callback, 10)
        self.subscription = self.create_subscription(LaserScan, '/vehicle/lidar_on', self.lidar_front_callback, 10)
        self.subscription = self.create_subscription(LaserScan, '/vehicle/lidar_sag', self.lidar_right_callback, 10)
        self.subscription = self.create_subscription(LaserScan, '/vehicle/lidar_sol', self.lidar_left_callback, 10)
        self.subscription = self.create_subscription(Image, '/vehicle/camera/image_color', self.camera_callback, 10)
        self.publisher_cam = self.create_publisher(Image, '/vehicle/camera/detect_cam', 10)
        self.publisher_route = self.create_publisher(Path, '/vehicle/route/waypoints', 10)
        self.publisher_location = self.create_publisher(Path, '/vehicle/location', 10)
        self.publisher_cam_original = self.create_publisher(Image, '/vehicle/camera/original', 10)
        self.publisher_cam_enhanced = self.create_publisher(Image, '/vehicle/camera/enhanced', 10)

        self.path = prepare_waypoints(dizin + waypoints)

        self.timer = self.create_timer(0.2, self.timer_callback)
        self.speed = 0.0
        self.steering_angle = 0.0

        self.x, self.y, self.yaw = None, None, None
        self.obstacle_front, self.obstacle_right, self.obstacle_left = False, False, False
        self.traffic_light = 0

        self.dx, self.dy = None, None

        self.path_location = Path()
        self.path_location.header.frame_id = 'map'

        self.model = torch.load(dizin + 'otonom_model.pth', weights_only=False)
        self.model.eval()

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.iat_model = IAT_Student_BN().to(device)
        weights_path = "/home/pemra/LowLightEnhancemnt/IAT_enhance/workdirs/IAT_student_bn_local_change/student_best.pth"

        # 만약 state가 dict 안에 'state_dict' 로 들어있을 경우 대비:
        # 1. 먼저 전체 체크포인트 파일을 불러옵니다.
        checkpoint = torch.load(weights_path, map_location=device, weights_only=False)

        # 2. 그 안에서 'state_dict' 키를 이용해 가중치만 정확히 꺼내옵니다.
        state_dict = checkpoint['state_dict']

        # 3. 꺼내온 가중치를 모델에 로드합니다.
        self.iat_model.load_state_dict(state_dict)
        self.iat_model.eval()
        self.device = device 

        self.bridge = CvBridge()
        self.yolo_model = YOLO(dizin + 'yolo11s.pt')
        self.yolo_model.to(self.device)
        self.conf = 0.25
        self.img = None

        self.vehicle_detected = False
        self.lane_change_state = "NORMAL"  
        self.lane_change_counter = 0
        self.detect_latch = 0
        self.lane_change_done = False

        # 장애물 위치 및 로그 파일 설정
        self.obstacle_pos_x = -38.7281
        self.obstacle_pos_y = 38.8387
        self.avoidance_log_file = "avoidance_log.txt"

        # NIQE, Latency 로그 파일 설정
        BASE_LOG_DIR = "/home/pemra/dark_depth_iat_copy/log" # 로그 저장할 폴더
        BASE_NIQE_DIR = os.path.join(BASE_LOG_DIR, "niqe")
        BASE_LATENCY_DIR = os.path.join(BASE_LOG_DIR, "latency")
        os.makedirs(BASE_NIQE_DIR, exist_ok=True)
        os.makedirs(BASE_LATENCY_DIR, exist_ok=True)
        
        self.RUN_ID = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.NIQE_FILE = os.path.join(BASE_NIQE_DIR, f"niqe_log_{self.RUN_ID}.csv")
        self.LATENCY_FILE = os.path.join(BASE_LATENCY_DIR, f"detection_latency_{self.RUN_ID}.csv")

        # 로그 파일 헤더 쓰기
        with open(self.NIQE_FILE, "w") as f:
            f.write("timestamp,niqe\n")
        with open(self.LATENCY_FILE, "w") as f:
            f.write("timestamp,latency_ms\n")

        self.get_logger().info('BASLATILIYOR..')

    def publish_cmd(self):
        msg = AckermannDrive()
        msg.steering_angle = self.steering_angle
        msg.speed = self.speed
        self.publisher_cmd.publish(msg)

    def timer_callback(self):
        t = time.time()
        self.get_logger().info(f"[TIMER] time={t}")

        if self.lane_change_state == "NORMAL" and self.detect_latch > 0 and not self.lane_change_done:
            self.get_logger().info("앞차 탐지 확인 → 왼쪽 차선 변경 시작 (timer_callback)")
            self.lane_change_state = "TURN_LEFT"
            self.lane_change_counter = TURN_LEFT_DURATION
            # detect_latch는 여기서 초기화하지 않음. 자연스럽게 감소하도록 둠
        
        if self.lane_change_state == "TURN_LEFT":
            self.speed, self.steering_angle = 2.0, -0.4
            self.lane_change_counter -= 1
            if self.lane_change_counter <= 0:
                self.lane_change_state = "STRAIGHT_LEFT"
                self.lane_change_counter = STRAIGHT_LEFT_DURATION
            return

        elif self.lane_change_state == "STRAIGHT_LEFT":
            self.speed, self.steering_angle = 8.0, 0.0   
            self.lane_change_counter -= 1
            if self.lane_change_counter <= 0:
                self.lane_change_state = "RETURN_RIGHT_STRONG"
                self.lane_change_counter = RETURN_RIGHT_STRONG_DURATION
            return

        elif self.lane_change_state == "RETURN_RIGHT_STRONG":
            self.speed, self.steering_angle = 1.0, 0.4 # 0.2
            self.lane_change_counter -= 1
            if self.lane_change_counter <= 0:
                self.lane_change_state = "RETURN_RIGHT_WEAK"
                self.lane_change_counter = RETURN_RIGHT_WEAK_DURATION
            return

        elif self.lane_change_state == "RETURN_RIGHT_WEAK":
            self.speed, self.steering_angle = 1.0, 0.07 # 0.08
            self.lane_change_counter -= 1
            if self.lane_change_counter <= 0:
                self.lane_change_state = "STRAIGHT_RIGHT"
                self.lane_change_counter = STRAIGHT_RIGHT_DURATION
            return

        elif self.lane_change_state == "STRAIGHT_RIGHT":
            self.speed, self.steering_angle = 2.0, 0.0   
            self.lane_change_counter -= 1
            if self.lane_change_counter <= 0:
                self.get_logger().info("왼쪽 차선 변경 완료 → NORMAL 복귀")
                self.lane_change_state = "NORMAL"
                self.lane_change_done = True

        # elif self.lane_change_state == "STRAIGHT_RIGHT":
        #     self.speed, self.steering_angle = 1.0, 0.0
        #     self.lane_change_counter -= 1
        #     if self.lane_change_counter <= 0:
        #         self.get_logger().info("차선 변경 완료 → 정상 주행 복귀 (더 이상 회피 없음)")
        #         self.lane_change_state = "DONE"
        #     return

        if self.x is None or self.yaw is None:
            return

        # NN 기본값 계산
        self.dx, self.dy = dx_dy_calc(self.x, self.y, self.path)
        input_data = [self.yaw, self.dx, self.dy, math.atan2(self.dy, self.dx), 0, self.traffic_light]
        input_tensor = torch.tensor(input_data, dtype=torch.float32).unsqueeze(0)
        with torch.no_grad():
            output = self.model(input_tensor)
        base_speed = output[0][0].item()
        base_angle = output[0][1].item()

        base_speed = base_speed * 2

        # if self.lane_change_state == "NORMAL":
        #     if self.vehicle_detected or self.detect_latch > 0:
        #         self.get_logger().info("앞차 탐지 → 왼쪽 차선 변경 시작")
        #         self.lane_change_state = "TURN_LEFT"
        #         self.lane_change_counter = TURN_LEFT_DURATION
        #     
        #         self.vehicle_detected = False
        #         self.detect_latch = 0
        #     else:
        #         self.speed, self.steering_angle = base_speed, base_angle

        if self.lane_change_state == "NORMAL":
            self.speed, self.steering_angle = base_speed, base_angle

        elif self.lane_change_state == "DONE":
            self.speed, self.steering_angle = base_speed, base_angle

        if self.detect_latch > 0:
            self.detect_latch -= 1
            self.get_logger().info(f"detect_latch countdown: {self.detect_latch}")

        msg = AckermannDrive()
        msg.steering_angle = self.steering_angle
        msg.speed = self.speed
        self.publisher_cmd.publish(msg)


    """
    ROS Camera Callback - Fixed IAT Inference
    원본 inference 방식과 동일하게 수정
    """

    def camera_callback(self, msg):

        t_total_start = time.time()  # [추가] 전체 처리 시간 측정 시작

        frame = self.bridge.imgmsg_to_cv2(msg, "bgr8")
    
        # --- 원본 영상 퍼블리시 ---
        self.publisher_cam_original.publish(self.bridge.cv2_to_imgmsg(frame, "bgr8"))

        # IAT inference 시간 측정
        t_iat_start = time.time()

        # ========================================================================
        # IAT 저조도 개선 (원본 inference 방식과 동일)
        # ========================================================================
    
        # 1. BGR -> RGB 변환 (PIL Image.open()은 RGB를 반환하므로)
        img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    
        # 2. 0~1 정규화 (원본: img = np.asarray(img) / 255.0)
        img = img.astype(np.float32) / 255.0
        # img = np.power(img, 2.2)   # sRGB 감마 역변환
    
        # 3. Tensor 변환 (원본과 동일)
        # 원본: input = torch.from_numpy(img).float().cuda()
        #       input = input.permute(2,0,1).unsqueeze(0)
        img_tensor = torch.from_numpy(img).float().to(self.device)
        img_tensor = img_tensor.permute(2, 0, 1).unsqueeze(0)  # [H,W,C] -> [1,C,H,W]

        normalize_process = transforms.Normalize((0.5, 0.5, 0.5),
                                         (0.5, 0.5, 0.5))
        img_tensor = normalize_process(img_tensor[0]).unsqueeze(0)

        # normalize 옵션 (원본 코드에서는 False가 기본값이므로 생략)
        # if config.normalize:
        #     normalize_process = Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
        #     img_tensor = normalize_process(img_tensor)
    
        # 4. IAT model inference
        with torch.no_grad():
            # 원본: _, _, enhanced_img = model(input)
            outputs = self.iat_model(img_tensor, return_intermediates=True)

        t_iat_end = time.time()  # [추가] IAT 처리 시간 측정 종료
        iat_time = (t_iat_end - t_iat_start) * 1000.0  # [추가] ms 단위 변환
        t_preprocessing_start = time.time()
        # print("="*50)
        # print("▶ gamma:", outputs["gamma"].cpu().numpy().flatten())
        # print("▶ color matrix:\n", outputs["color"].cpu().numpy())
        # print("▶ img_high range:", outputs["img_high"].min().item(), "→", outputs["img_high"].max().item())
        # print("="*50)

        enhanced = outputs["img_high"]

        # # IAT.forward는 (mul, add, img_high) 형태로 리턴
        # if isinstance(outputs, (list, tuple)) and len(outputs) >= 3:
        #     enhanced = outputs[2]  # img_high
        # else:
        #     enhanced = outputs if not isinstance(outputs, (list, tuple)) else outputs[-1]

        # 5. Tensor -> numpy (RGB 순서로 나옴)
        # enhanced shape: [1, 3, H, W] -> [H, W, 3]
        enhanced_img = enhanced.squeeze(0).permute(1, 2, 0).cpu().numpy()
        enhanced_img = np.clip(enhanced_img * 255.0, 0, 255).astype(np.uint8)
        enhanced_img = np.ascontiguousarray(enhanced_img)

        # 6. RGB -> BGR 변환 (ROS/OpenCV/YOLO는 BGR 사용)
        enhanced_img_bgr = cv2.cvtColor(enhanced_img, cv2.COLOR_RGB2BGR)
        preprocessing_time = (time.time() - t_preprocessing_start) * 1000.0
        # ========================================================================
    
        # --- 개선 영상 퍼블리시 ---
        self.publisher_cam_enhanced.publish(self.bridge.cv2_to_imgmsg(enhanced_img_bgr, "bgr8"))

        # [추가] NIQE 시간 측정 시작
        t_niqe_start = time.time()
        
        # NIQE log (BGR -> GRAY)
        gray = cv2.cvtColor(enhanced_img_bgr, cv2.COLOR_BGR2GRAY)
        if gray.shape[0] < 192 or gray.shape[1] < 192:
            gray = cv2.resize(gray, (192, 192))
        niqe_score = niqe(gray)

        t_niqe_end = time.time()  # [추가] NIQE 시간 측정 종료
        niqe_time = (t_niqe_end - t_niqe_start) * 1000.0  # [추가] ms 단위 변환
        
        now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with open(self.NIQE_FILE, "a") as f:
            f.write(f"{now_str},{niqe_score:.3f}\n")

        # Latency log + YOLO detection
        t_det_start = time.time()
        results = self.yolo_model(enhanced_img_bgr, imgsz=640, conf=self.conf)
        t_det_end = time.time()
        detection_latency = (t_det_end - t_det_start) * 1000.0  # ms 단위
        with open(self.LATENCY_FILE, "a") as f:
            f.write(f"{now_str},{detection_latency:.2f}\n")

        # YOLO 결과 처리
        annotated_frame = results[0].plot()

        detected = False
        close_vehicle = False
        for r in results[0].boxes:
            cls_id = int(r.cls)
            label = self.yolo_model.names[cls_id]
            if label in ["car", "truck"]:
                detected = True

                x1, y1, x2, y2 = r.xyxy[0].tolist()
                box_width = x2 - x1
                box_height = y2 - y1
                box_area = box_width * box_height

                frame_area = frame.shape[0] * frame.shape[1]
                area_ratio = box_area / frame_area

                if area_ratio > 0.075:   
                    close_vehicle = True
                break

        if detected and close_vehicle and not self.lane_change_done:
            self.vehicle_detected = True
            self.detect_latch = 10
            self.get_logger().info(f"YOLO 결과: {detected}, 근접 차량 비율={area_ratio:.3f}")

            if self.lane_change_state == "NORMAL":
                if self.x is not None and self.y is not None:
                    # 장애물과 차량 사이의 거리 계산
                    dx = self.obstacle_pos_x - self.x
                    dy = self.obstacle_pos_y - self.y
                    distance = math.sqrt(dx**2 + dy**2)

                    # 로그 기록
                    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                    log_message = f"{timestamp} - Obstacle avoidance triggered. Distance: {distance:.2f} m\n"

                    with open(self.avoidance_log_file, 'a') as f:
                        f.write(log_message)
                
                    self.get_logger().info(f"!!! 장애물 회피 시작 (상세 정보는 {self.avoidance_log_file}에 저장됨) !!!")
                    self.get_logger().info(f"--- 장애물과의 거리: {distance:.2f} m ---")
                
                self.get_logger().info("앞차 탐지 → 즉시 왼쪽 차선 시작 (camera_callback)")
                self.lane_change_state = "TURN_LEFT"
                self.lane_change_counter = TURN_LEFT_DURATION
                self.speed, self.steering_angle = 2.0, -0.4
                self.publish_cmd()

        # [추가] 전체 처리 시간 측정 종료 및 출력
        t_total_end = time.time()
        total_time = (t_total_end - t_total_start) * 1000.0
    
        self.get_logger().info(
            f"[FRAME] Total: {total_time:.1f}ms | "
            f"Preprocess: {preprocessing_time:.1f}ms | "
            f"IAT: {iat_time:.1f}ms | "
            f"NIQE: {niqe_time:.1f}ms | "
            f"YOLO: {detection_latency:.1f}ms"
        )

        self.publisher_cam.publish(self.bridge.cv2_to_imgmsg(annotated_frame, "bgr8"))


    def lidar_front_callback(self, msg):
        self.obstacle_front = obstacle_detect(min(msg.ranges), 6.0)

    def lidar_right_callback(self, msg):
        self.obstacle_right = obstacle_detect(min(msg.ranges), 3.5)

    def lidar_left_callback(self, msg):
        self.obstacle_left = obstacle_detect(min(msg.ranges), 4.3)

    def imu_callback(self, msg):
        self.yaw = euler_from_quaternion(msg.orientation.x,
                                         msg.orientation.y,
                                         msg.orientation.z,
                                         msg.orientation.w)

    def gps_callback(self, msg):
        self.x, self.y = msg.point.x, msg.point.y


def main(args=None):
    rclpy.init(args=args)
    otonom_surus = OtonomSurus()
    rclpy.spin(otonom_surus)
    otonom_surus.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
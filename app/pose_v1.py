
import cv2
import numpy as np
from ultralytics import YOLO
import math
import csv
import pandas as pd
from scipy import signal
import matplotlib.pyplot as plt
from pathlib import Path
from boxmot import StrongSort
import torch

model = YOLO("yolo11x-pose.pt")

skeleton = [
    [15,13], [13,11], [16,14], [14,12],
    [11,12], [5,11], [6,12], [5,6]
]

keypoint_names = {
    0: "nose", 1: "left_eye", 2: "right_eye", 3: "left_ear", 4: "right_ear",
    5: "left_shoulder", 6: "right_shoulder", 7: "left_elbow", 8: "right_elbow",
    9: "left_wrist", 10: "right_wrist", 11: "left_hip", 12: "right_hip",
    13: "left_knee", 14: "right_knee", 15: "left_ankle", 16: "right_ankle"
}

input_video = "/home/ali/Project/wresteliX/segment/Valencia_seg.mp4"
output_video = "/home/ali/Project/wresteliX/pose/valensia_pos.mp4"
output_csv = "/home/ali/Project/wresteliX/pose/valensia_biomechanics.csv"
output_summary = "/home/ali/Project/wresteliX/pose/technique_summary__valensia.txt"

cap = cv2.VideoCapture(input_video)

fps = int(cap.get(cv2.CAP_PROP_FPS))
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fourcc = cv2.VideoWriter_fourcc(*'mp4v')
out = cv2.VideoWriter(output_video, fourcc, fps, (width, height))

tracker = StrongSort(
reid_weights=Path('osnet_ain_x1_0_msmt17.pt'),   
    device='cuda:0' if torch.cuda.is_available() else 'cpu',
    half=True if torch.cuda.is_available() else False,
    max_dist=0.001,          
    max_iou_dist=0.9,
    max_age=1000,              
    n_init=1,
)

selected_pid = None
frame_num = 0
while selected_pid is None:
    ret, img_select = cap.read()
    if not ret:
        print("No persons detected in video.")
        break
    frame_num += 1
    results = model(img_select, verbose=False, conf=0.4)
    for result in results:
        if result.boxes is not None and len(result.boxes) > 0:
            dets = result.boxes.data.cpu().numpy()
            if len(dets) == 0:
                continue
            tracks = tracker.update(dets, img_select)
            if len(tracks) == 0:
                continue
            boxes = tracks[:, 0:4]
            confidences = tracks[:, 5]
            class_ids = tracks[:, 6]
            ids = tracks[:, 4].astype(int)
            person_mask = class_ids == 0
            if not np.any(person_mask):
                continue
            boxes = boxes[person_mask]
            confidences = confidences[person_mask]
            ids = ids[person_mask]
            if len(ids) >= 2:
                for box, pid in zip(boxes, ids):
                    x1, y1, x2, y2 = map(int, box)
                    cv2.rectangle(img_select, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    cv2.putText(img_select, f"ID: {pid}", (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                cv2.imshow("Select Person", img_select)
                cv2.waitKey(0)
                selected_pid = int(input("Enter the ID of the person to analyze: "))
                cv2.destroyAllWindows()
                break

cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

tracker = StrongSort(
reid_weights=Path('osnet_ain_x1_0_msmt17.pt'),
    device='cuda:0' if torch.cuda.is_available() else 'cpu',
    half=True if torch.cuda.is_available() else False,
    max_dist=0.3,           
    max_iou_dist=0.7,
    max_age=60,              
    n_init=3,
)


frame_count = 0
prev_coms = {}
prev_vels = {}
dt = 1.0 / fps

movement_phases = []
current_phase = "initial"
phase_start_frame = 1

csv_headers = [
    'frame', 'time_s', 
    # COM Dynamics
    'com_x', 'com_y', 'com_velocity', 'com_velocity_x', 'com_velocity_y', 
    'com_acceleration', 'com_acceleration_x', 'com_acceleration_y',
    # Joint Angles
    'left_knee_angle', 'right_knee_angle', 'left_hip_angle', 'right_hip_angle',
    'trunk_angle', 'left_ankle_angle', 'right_ankle_angle',
    # Advanced Metrics
    'knee_torque_estimate', 'hip_torque_estimate', 'power_estimate',
    'stability_index', 'force_production', 'movement_phase'
]

csv_data = []

def box_iou(box1, box2):
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
    area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
    union = area1 + area2 - inter
    return inter / union if union > 0 else 0

def calculate_angle(p1, p2, p3):
    """Calculate angle between three points"""
    v1 = p1 - p2
    v2 = p3 - p2
    dot = np.dot(v1, v2)
    mag1 = np.linalg.norm(v1)
    mag2 = np.linalg.norm(v2)
    if mag1 == 0 or mag2 == 0:
        return 0
    cos = dot / (mag1 * mag2)
    cos = np.clip(cos, -1.0, 1.0)
    return math.degrees(np.arccos(cos))

def calculate_additional_angles(kpt, confs):
    """Calculate all relevant joint angles for double leg takedown"""
    angles = {}
    
    if all(confs[idx] > 0.3 for idx in [11,13,15]):
        angles['left_knee'] = calculate_angle(kpt[11], kpt[13], kpt[15])
    else:
        angles['left_knee'] = 0
        
    if all(confs[idx] > 0.3 for idx in [12,14,16]):
        angles['right_knee'] = calculate_angle(kpt[12], kpt[14], kpt[16])
    else:
        angles['right_knee'] = 0
    
    if all(confs[idx] > 0.3 for idx in [11,13,12]):
        angles['left_hip'] = calculate_angle(kpt[11], kpt[13], kpt[12])
    else:
        angles['left_hip'] = 0
        
    if all(confs[idx] > 0.3 for idx in [12,14,11]):
        angles['right_hip'] = calculate_angle(kpt[12], kpt[14], kpt[11])
    else:
        angles['right_hip'] = 0
    
    if all(confs[idx] > 0.3 for idx in [5,6,11,12]):
        shoulder_center = (kpt[5] + kpt[6]) / 2
        hip_center = (kpt[11] + kpt[12]) / 2
        trunk_vector = shoulder_center - hip_center
        if np.linalg.norm(trunk_vector) > 0:
            trunk_vector = trunk_vector / np.linalg.norm(trunk_vector)
            vertical_vector = np.array([0, -1])  
            dot = np.dot(vertical_vector, trunk_vector)
            angles['trunk_angle'] = math.degrees(np.arccos(np.clip(dot, -1.0, 1.0)))
        else:
            angles['trunk_angle'] = 0
    else:
        angles['trunk_angle'] = 0
    
    if all(confs[idx] > 0.3 for idx in [13,15,11]):
        angles['left_ankle'] = calculate_angle(kpt[13], kpt[15], kpt[11])
    else:
        angles['left_ankle'] = 0
        
    if all(confs[idx] > 0.3 for idx in [14,16,12]):
        angles['right_ankle'] = calculate_angle(kpt[14], kpt[16], kpt[12])
    else:
        angles['right_ankle'] = 0
    
    return angles

def calculate_advanced_dynamics(kpt, confs, prev_coms, prev_vels, dt, pid):
    """Calculate advanced biomechanical dynamics"""
    dynamics = {}
    
    visible_indices = np.where(confs > 0.3)[0]
    if len(visible_indices) > 0:
        visible_kpts = kpt[visible_indices]
        com_x, com_y = np.mean(visible_kpts, axis=0)
        
        dynamics['com_x'] = com_x
        dynamics['com_y'] = com_y
        
        if pid in prev_coms:
            prev_x, prev_y = prev_coms[pid]
            vel_x = (com_x - prev_x) / dt
            vel_y = (com_y - prev_y) / dt
            speed = np.sqrt(vel_x**2 + vel_y**2)
            
            dynamics['com_velocity'] = speed
            dynamics['com_velocity_x'] = vel_x
            dynamics['com_velocity_y'] = vel_y
            
            if pid in prev_vels:
                prev_vx, prev_vy = prev_vels[pid]
                acc_x = (vel_x - prev_vx) / dt
                acc_y = (vel_y - prev_vy) / dt
                acc = np.sqrt(acc_x**2 + acc_y**2)
                
                dynamics['com_acceleration'] = acc
                dynamics['com_acceleration_x'] = acc_x
                dynamics['com_acceleration_y'] = acc_y
                
                prev_vels[pid] = (vel_x, vel_y)
            else:
                dynamics['com_acceleration'] = 0
                dynamics['com_acceleration_x'] = 0
                dynamics['com_acceleration_y'] = 0
                prev_vels[pid] = (vel_x, vel_y)
        else:
            dynamics['com_velocity'] = 0
            dynamics['com_velocity_x'] = 0
            dynamics['com_velocity_y'] = 0
            dynamics['com_acceleration'] = 0
            dynamics['com_acceleration_x'] = 0
            dynamics['com_acceleration_y'] = 0
        
        prev_coms[pid] = (com_x, com_y)
    
    return dynamics

def estimate_biomechanical_metrics(angles, dynamics, mass=85):
    """Estimate joint torques and other biomechanical metrics"""
    metrics = {}
    
    knee_angle_avg = (angles.get('left_knee', 0) + angles.get('right_knee', 0)) / 2
    hip_angle_avg = (angles.get('left_hip', 0) + angles.get('right_hip', 0)) / 2
    
    acc = dynamics.get('com_acceleration', 0)
    velocity = dynamics.get('com_velocity', 0)
    
    metrics['knee_torque_estimate'] = mass * acc * math.sin(math.radians(knee_angle_avg))
    metrics['hip_torque_estimate'] = mass * acc * math.sin(math.radians(hip_angle_avg))
    
    metrics['power_estimate'] = mass * acc * velocity
    
    metrics['force_production'] = mass * acc
    
    com_velocity = dynamics.get('com_velocity', 0)
    metrics['stability_index'] = com_velocity * acc if acc > 0 else 0
    
    return metrics

def identify_movement_phase(angles, dynamics, frame_count, current_phase):
    """Identify movement phase for double leg takedown"""
    knee_angle_avg = (angles.get('left_knee', 180) + angles.get('right_knee', 180)) / 2
    trunk_angle = angles.get('trunk_angle', 0)
    acceleration = dynamics.get('com_acceleration', 0)
    velocity = dynamics.get('com_velocity', 0)
    
    if current_phase == "initial" and velocity > 50:
        return "approach"
    elif current_phase == "approach" and knee_angle_avg < 100:
        return "deep_dip"
    elif current_phase == "deep_dip" and acceleration > 200:
        return "explosive_lift"
    elif current_phase == "explosive_lift" and trunk_angle > 30:
        return "drive_through"
    elif current_phase == "drive_through" and velocity < 20:
        return "completion"
    else:
        return current_phase

def draw_biomechanical_data(img, angles, dynamics, metrics, phase, x1, y1):
    """Draw comprehensive biomechanical data on frame"""
    y_offset = y1 - 10
    color = (255, 255, 0)
    
    cv2.putText(img, f"Phase: {phase}", (x1, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    y_offset -= 25
    
    cv2.putText(img, f"Knees: L{angles.get('left_knee',0):.0f} R{angles.get('right_knee',0):.0f}", 
                (x1, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
    y_offset -= 20
    cv2.putText(img, f"Hips: L{angles.get('left_hip',0):.0f} R{angles.get('right_hip',0):.0f}", 
                (x1, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
    y_offset -= 20
    cv2.putText(img, f"Trunk: {angles.get('trunk_angle',0):.0f}deg", 
                (x1, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
    y_offset -= 20
    
    cv2.putText(img, f"Accel: {dynamics.get('com_acceleration',0):.0f} px/s2", 
                (x1, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
    y_offset -= 20
    cv2.putText(img, f"Power: {metrics.get('power_estimate',0):.0f}", 
                (x1, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
    y_offset -= 20
    cv2.putText(img, f"Knee T: {metrics.get('knee_torque_estimate',0):.0f}", 
                (x1, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

print("Starting biomechanical analysis of Jordan Burroughs' double leg technique...")

# while True:
#     ret, img = cap.read()
#     if not ret:
#         break
    
#     frame_count += 1
#     current_time = frame_count / fps
    
#     if frame_count % 10 == 0:
#         print(f"Processing frame {frame_count} (Time: {current_time:.2f}s)")
    
#     results = model(img, verbose=False, conf=0.7)
    
#     for result in results:
#         if result.boxes is not None and len(result.boxes) > 0:
#             dets = result.boxes.data.cpu().numpy()
#             keypoints_data = result.keypoints.xy.cpu().numpy()
#             kpts_conf_data = result.keypoints.conf.cpu().numpy()
#             if len(dets) == 0:
#                 continue
#             tracks = tracker.update(dets, img)
#             if len(tracks) == 0:
#                 continue
            
#             keypoints = []
#             kpts_conf_list = []
#             for track in tracks:
#                 track_box = track[0:4]
#                 best_idx = -1
#                 best_iou = -1
#                 for j in range(len(dets)):
#                     det_box = dets[j, 0:4]
#                     cur_iou = box_iou(track_box, det_box)
#                     if cur_iou > best_iou:
#                         best_iou = cur_iou
#                         best_idx = j
#                 if best_idx != -1 and best_iou > 0.5:
#                     keypoints.append(keypoints_data[best_idx])
#                     kpts_conf_list.append(kpts_conf_data[best_idx])
#                 else:
#                     keypoints.append(np.zeros((17, 2)))
#                     kpts_conf_list.append(np.zeros(17))
            
#             keypoints = np.array(keypoints)
#             kpts_conf = np.array(kpts_conf_list)
            
#             boxes = tracks[:, 0:4]
#             confidences = tracks[:, 5]
#             class_ids = tracks[:, 6]
#             ids = tracks[:, 4].astype(int)
            
#             person_mask = class_ids == 0
#             if not np.any(person_mask):
#                 continue
                
#             boxes = boxes[person_mask]
#             confidences = confidences[person_mask]
#             ids = ids[person_mask]
#             keypoints = keypoints[person_mask]
#             kpts_conf = kpts_conf[person_mask]

#             kpts_conf[:, 0:5] = 0.0
            
#             for i, (box, kpt, confs, pid) in enumerate(zip(boxes, keypoints, kpts_conf, ids)):
#                 x1, y1, x2, y2 = map(int, box)
                
#                 color = (0, 255, 255) if pid == selected_pid else (255, 0, 0)
#                 label = f"Selected {confidences[i]:.2f}" if pid == selected_pid else f"Other {confidences[i]:.2f}"
#                 cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
#                 cv2.putText(img, label, (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
                
#                 for j, (kp, conf) in enumerate(zip(kpt, confs)):
#                     if conf > 0.3:
#                         x, y = int(kp[0]), int(kp[1])
#                         cv2.circle(img, (x, y), 5, (255, 0, 0), cv2.FILLED)
                                    
#                 for connection in skeleton:
#                     p1, p2 = connection
#                     if confs[p1] > 0.3 and confs[p2] > 0.3:
#                         pt1 = (int(kpt[p1][0]), int(kpt[p1][1]))
#                         pt2 = (int(kpt[p2][0]), int(kpt[p2][1]))
#                         cv2.line(img, pt1, pt2, (0, 0, 255), 2)
                
#                 if pid == selected_pid:
#                     angles = calculate_additional_angles(kpt, confs)
                    
#                     dynamics = calculate_advanced_dynamics(kpt, confs, prev_coms, prev_vels, dt, pid)
                    
#                     metrics = estimate_biomechanical_metrics(angles, dynamics)
                    
#                     current_phase = identify_movement_phase(angles, dynamics, frame_count, current_phase)
                    
#                     if 'com_x' in dynamics and 'com_y' in dynamics:
#                         cv2.circle(img, (int(dynamics['com_x']), int(dynamics['com_y'])), 10, (0, 255, 255), cv2.FILLED)
                    
#                     draw_biomechanical_data(img, angles, dynamics, metrics, current_phase, x1, y1)
                    
#                     csv_data.append([
#                         frame_count, current_time,
#                         dynamics.get('com_x', 0), dynamics.get('com_y', 0),
#                         dynamics.get('com_velocity', 0), dynamics.get('com_velocity_x', 0), 
#                         dynamics.get('com_velocity_y', 0), dynamics.get('com_acceleration', 0),
#                         dynamics.get('com_acceleration_x', 0), dynamics.get('com_acceleration_y', 0),
#                         angles.get('left_knee', 0), angles.get('right_knee', 0),
#                         angles.get('left_hip', 0), angles.get('right_hip', 0),
#                         angles.get('trunk_angle', 0), angles.get('left_ankle', 0), 
#                         angles.get('right_ankle', 0),
#                         metrics.get('knee_torque_estimate', 0), metrics.get('hip_torque_estimate', 0),
#                         metrics.get('power_estimate', 0), metrics.get('stability_index', 0),
#                         metrics.get('force_production', 0), current_phase
#                     ])
                    
#                     if len(movement_phases) == 0 or movement_phases[-1][1] != current_phase:
#                         movement_phases.append((frame_count, current_phase))
    
#     out.write(img)
    
#     cv2.imshow("Jordan Burroughs Double Leg Biomechanical Analysis", img)
#     if cv2.waitKey(1) & 0xFF == ord('q'):
#         break




# این بخش را کاملاً جایگزین کنید:
while True:
    ret, img = cap.read()
    if not ret:
        break
    
    frame_count += 1
    current_time = frame_count / fps
    
    if frame_count % 10 == 0:
        print(f"Processing frame {frame_count} (Time: {current_time:.2f}s)")
    
    results = model(img, verbose=False, conf=0.5)
    
    for result in results:
        if result.boxes is not None and len(result.boxes) > 0:
            dets = result.boxes.data.cpu().numpy()
            keypoints_data = result.keypoints.xy.cpu().numpy()
            kpts_conf_data = result.keypoints.conf.cpu().numpy()
            if len(dets) == 0:
                continue
            tracks = tracker.update(dets, img)
            if len(tracks) == 0:
                continue
            
            keypoints = []
            kpts_conf_list = []
            for track in tracks:
                track_box = track[0:4]
                best_idx = -1
                best_iou = -1
                for j in range(len(dets)):
                    det_box = dets[j, 0:4]
                    cur_iou = box_iou(track_box, det_box)
                    if cur_iou > best_iou:
                        best_iou = cur_iou
                        best_idx = j
                if best_idx != -1 and best_iou > 0.5:
                    keypoints.append(keypoints_data[best_idx])
                    kpts_conf_list.append(kpts_conf_data[best_idx])
                else:
                    keypoints.append(np.zeros((17, 2)))
                    kpts_conf_list.append(np.zeros(17))
            
            keypoints = np.array(keypoints)
            kpts_conf = np.array(kpts_conf_list)
            
            boxes = tracks[:, 0:4]
            confidences = tracks[:, 5]
            class_ids = tracks[:, 6]
            ids = tracks[:, 4].astype(int)
            
            person_mask = class_ids == 0
            if not np.any(person_mask):
                continue
                
            boxes = boxes[person_mask]
            confidences = confidences[person_mask]
            ids = ids[person_mask]
            keypoints = keypoints[person_mask]
            kpts_conf = kpts_conf[person_mask]

            kpts_conf[:, 0:5] = 0.0
            
            for i, (box, kpt, confs, pid) in enumerate(zip(boxes, keypoints, kpts_conf, ids)):
                # فقط اگر pid برابر با selected_pid باشد
                if pid == selected_pid:
                    x1, y1, x2, y2 = map(int, box)
                    
                    # رسم مستطیل برای شخص انتخاب شده
                    color = (0, 255, 255)
                    label = f"Attacker {confidences[i]:.2f}"
                    cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
                    cv2.putText(img, label, (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
                    
                    # رسم keypoints فقط برای شخص انتخاب شده
                    for j, (kp, conf) in enumerate(zip(kpt, confs)):
                        if conf > 0.2:
                            x, y = int(kp[0]), int(kp[1])
                            cv2.circle(img, (x, y), 5, (255, 0, 0), cv2.FILLED)
                    
                    # رسم اسکلت فقط برای شخص انتخاب شده
                    for connection in skeleton:
                        p1, p2 = connection
                        if confs[p1] > 0.3 and confs[p2] > 0.3:
                            pt1 = (int(kpt[p1][0]), int(kpt[p1][1]))
                            pt2 = (int(kpt[p2][0]), int(kpt[p2][1]))
                            cv2.line(img, pt1, pt2, (0, 0, 255), 2)
                    
                    # تمام پردازش‌های بیومکانیکی فقط برای شخص انتخاب شده
                    angles = calculate_additional_angles(kpt, confs)
                    dynamics = calculate_advanced_dynamics(kpt, confs, prev_coms, prev_vels, dt, pid)
                    metrics = estimate_biomechanical_metrics(angles, dynamics)
                    current_phase = identify_movement_phase(angles, dynamics, frame_count, current_phase)
                    
                    if 'com_x' in dynamics and 'com_y' in dynamics:
                        cv2.circle(img, (int(dynamics['com_x']), int(dynamics['com_y'])), 10, (0, 255, 255), cv2.FILLED)
                    
                    draw_biomechanical_data(img, angles, dynamics, metrics, current_phase, x1, y1)
                    
                    csv_data.append([
                        frame_count, current_time,
                        dynamics.get('com_x', 0), dynamics.get('com_y', 0),
                        dynamics.get('com_velocity', 0), dynamics.get('com_velocity_x', 0), 
                        dynamics.get('com_velocity_y', 0), dynamics.get('com_acceleration', 0),
                        dynamics.get('com_acceleration_x', 0), dynamics.get('com_acceleration_y', 0),
                        angles.get('left_knee', 0), angles.get('right_knee', 0),
                        angles.get('left_hip', 0), angles.get('right_hip', 0),
                        angles.get('trunk_angle', 0), angles.get('left_ankle', 0), 
                        angles.get('right_ankle', 0),
                        metrics.get('knee_torque_estimate', 0), metrics.get('hip_torque_estimate', 0),
                        metrics.get('power_estimate', 0), metrics.get('stability_index', 0),
                        metrics.get('force_production', 0), current_phase
                    ])
                    
                    if len(movement_phases) == 0 or movement_phases[-1][1] != current_phase:
                        movement_phases.append((frame_count, current_phase))
                
                # افراد دیگر: کاملاً نادیده گرفته شوند - هیچ پردازش یا رسمی انجام نده
                else:
                    continue
    
    out.write(img)
    
    cv2.imshow("Jordan Burroughs Double Leg Biomechanical Analysis", img)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break
with open(output_csv, 'w', newline='') as f:
    writer = csv.writer(f)
    writer.writerow(csv_headers)
    writer.writerows(csv_data)

def generate_technique_summary(csv_data, movement_phases, output_file):
    """Generate a comprehensive summary of the double leg technique"""
    df = pd.DataFrame(csv_data, columns=csv_headers)
    
    with open(output_file, 'w') as f:
        f.write("JORDAN BURROUGHS DOUBLE LEG TAKEDOWN - BIOMECHANICAL ANALYSIS\n")
        f.write("=" * 70 + "\n\n")
        
        f.write("MOVEMENT PHASES:\n")
        for frame, phase in movement_phases:
            time = frame / fps
            f.write(f"  Frame {frame:4d} ({time:5.2f}s): {phase}\n")
        
        f.write("\nKEY BIOMECHANICAL METRICS:\n")
        
        explosive_data = df[df['movement_phase'] == 'explosive_lift']
        if len(explosive_data) > 0:
            f.write(f"Explosive Lift Phase:\n")
            f.write(f"  - Peak Acceleration: {explosive_data['com_acceleration'].max():.1f} px/s²\n")
            f.write(f"  - Peak Power: {explosive_data['power_estimate'].max():.1f}\n")
            f.write(f"  - Knee Angles: {explosive_data['left_knee_angle'].mean():.1f}° (L) {explosive_data['right_knee_angle'].mean():.1f}° (R)\n")
            f.write(f"  - Hip Torque: {explosive_data['hip_torque_estimate'].max():.1f}\n")
        
        dip_data = df[df['movement_phase'] == 'deep_dip']
        if len(dip_data) > 0:
            f.write(f"\nDeep Dip Phase:\n")
            f.write(f"  - Minimum Knee Angle: {dip_data['left_knee_angle'].min():.1f}° (L) {dip_data['right_knee_angle'].min():.1f}° (R)\n")
            f.write(f"  - Trunk Angle: {dip_data['trunk_angle'].mean():.1f}°\n")
        
        f.write(f"\nTECHNIQUE SIGNATURE:\n")
        f.write(f"  - Total Frames: {len(df)}\n")
        f.write(f"  - Total Time: {len(df)/fps:.2f}s\n")
        f.write(f"  - Movement Phases: {len(movement_phases)}\n")
        
        f.write(f"\nPERFORMANCE CHARACTERISTICS:\n")
        f.write(f"  - Maximum Velocity: {df['com_velocity'].max():.1f} px/s\n")
        f.write(f"  - Maximum Force Production: {df['force_production'].max():.1f}\n")
        f.write(f"  - Stability Index Range: {df['stability_index'].min():.1f} to {df['stability_index'].max():.1f}\n")

generate_technique_summary(csv_data, movement_phases, output_summary)

cap.release()
out.release()
cv2.destroyAllWindows()

print(f"\n✅ Analysis Complete!")
print(f"📹 Output video: {output_video}")
print(f"📊 Biomechanical data: {output_csv}")
print(f"📋 Technique summary: {output_summary}")
print(f"🎯 Total frames processed: {frame_count}")

def generate_biomechanical_plots(csv_file, fps):
    """Generate comprehensive biomechanical plots"""
    df = pd.read_csv(csv_file)
    
    plt.figure(figsize=(15, 12))

    
    plt.subplot(3, 2, 1)
    plt.plot(df['time_s'], df['left_knee_angle'], 'b-', label='Left Knee', linewidth=2)
    plt.plot(df['time_s'], df['right_knee_angle'], 'r-', label='Right Knee', linewidth=2)
    plt.plot(df['time_s'], df['trunk_angle'], 'g-', label='Trunk', linewidth=2)
    plt.xlabel('Time (s)')
    plt.ylabel('Angle (degrees)')
    plt.title('Joint Angles During Double Leg Takedown')
    plt.legend()
    plt.grid(True)
    
    plt.subplot(3, 2, 2)
    plt.plot(df['time_s'], df['com_velocity'], 'purple', label='COM Velocity', linewidth=2)
    plt.plot(df['time_s'], df['com_acceleration'], 'orange', label='COM Acceleration', linewidth=2)
    plt.xlabel('Time (s)')
    plt.ylabel('Velocity (px/s) / Acceleration (px/s²)')
    plt.title('Center of Mass Dynamics')
    plt.legend()
    plt.grid(True)
    
    plt.subplot(3, 2, 3)
    plt.plot(df['time_s'], df['power_estimate'], 'red', label='Power', linewidth=2)
    plt.plot(df['time_s'], df['knee_torque_estimate'], 'blue', label='Knee Torque', linewidth=2)
    plt.plot(df['time_s'], df['hip_torque_estimate'], 'green', label='Hip Torque', linewidth=2)
    plt.xlabel('Time (s)')
    plt.ylabel('Power / Torque')
    plt.title('Power and Joint Torques')
    plt.legend()
    plt.grid(True)
    
    plt.subplot(3, 2, 4)
    phases = df['movement_phase'].unique()
    colors = plt.cm.Set3(np.linspace(0, 1, len(phases)))
    for i, phase in enumerate(phases):
        phase_data = df[df['movement_phase'] == phase]
        plt.scatter(phase_data['time_s'], phase_data['com_velocity'], 
                   c=[colors[i]], label=phase, s=30)
    plt.xlabel('Time (s)')
    plt.ylabel('COM Velocity (px/s)')
    plt.title('Movement Phases')
    plt.legend()
    plt.grid(True)
    
    plt.subplot(3, 2, 5)
    plt.scatter(df['left_knee_angle'], df['left_hip_angle'], c=df['time_s'], 
               cmap='viridis', s=30)
    plt.xlabel('Left Knee Angle (degrees)')
    plt.ylabel('Left Hip Angle (degrees)')
    plt.title('Knee-Hip Coordination Pattern')
    plt.colorbar(label='Time (s)')
    plt.grid(True)
    
    plt.subplot(3, 2, 6)
    plt.scatter(df['com_velocity'], df['force_production'], c=df['power_estimate'], 
               cmap='hot', s=30)
    plt.xlabel('COM Velocity (px/s)')
    plt.ylabel('Force Production')
    plt.title('Force-Velocity Profile')
    plt.colorbar(label='Power')
    plt.grid(True)
    
    plt.tight_layout()
    plt.savefig('jordan_burroughs_biomechanical_analysis.png', dpi=300, bbox_inches='tight')
    plt.show()

try:
    generate_biomechanical_plots(output_csv, fps)
    print("📈 Biomechanical plots generated: jordan_burroughs_biomechanical_analysis.png")
except Exception as e:
    print(f"Note: Could not generate plots - {e}")

print("\n🎯 Analysis ready for review! Check the generated files for Jordan Burroughs' technique signature.")











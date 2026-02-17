
import cv2
import numpy as np
import torch
from tqdm import tqdm
from sam2.sam2_video_predictor import SAM2VideoPredictor
import torch.nn.functional as F


DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
VIDEO_PATH = "/home/ali/Project/wresteliX/dataset/Valencia.mp4"
OUTPUT_VIDEO_PATH = "/home/ali/Project/wresteliX/segment/Valencia_seg.mp4"
OBJ_IDS_TO_TRACK = [0, 1] 


predictor = SAM2VideoPredictor.from_pretrained("facebook/sam2-hiera-large", device=DEVICE)


def apply_mask_to_frame(frame_rgb, mask):
    mask_binary = (mask > 0.5).astype(np.float32) 
    mask_3ch = np.stack([mask_binary]*3, axis=-1)
    isolated = frame_rgb.astype(np.float32) * mask_3ch
    return np.clip(isolated, 0, 255).astype(np.uint8)


cap = cv2.VideoCapture(VIDEO_PATH)
if not cap.isOpened():
    raise RuntimeError(f"Could not open video: {VIDEO_PATH}")

frame_width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps          = cap.get(cv2.CAP_PROP_FPS) or 25.0
total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

fourcc = cv2.VideoWriter_fourcc(*'mp4v')
out = cv2.VideoWriter(OUTPUT_VIDEO_PATH, fourcc, fps, (frame_width, frame_height))


all_points = []
all_labels = []
all_obj_ids = []

def click_event(event, x, y, flags, param):
    if event == cv2.EVENT_LBUTTONDOWN:
        param['points'].append([x, y])
        param['labels'].append(1)  
        cv2.circle(param['img_display'], (x, y), 5, (0, 255, 0), -1)
        cv2.imshow('Select Points (Press q for next object, esc to finish)', param['img_display'])
    elif event == cv2.EVENT_RBUTTONDOWN:
        param['points'].append([x, y])
        param['labels'].append(-1)  
        cv2.circle(param['img_display'], (x, y), 5, (0, 0, 255), -1)
        cv2.imshow('Select Points (Press q for next object, esc to finish)', param['img_display'])

cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
ret, frame_bgr = cap.read()
if not ret:
    raise RuntimeError("Could not read first frame")

frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
frame_display = frame_bgr.copy()

print("Click on objects: Left for foreground, Right for background. Press 'q' for next object, 'esc' to finish.")

cv2.namedWindow('Select Points (Press q for next object, esc to finish)')
obj_id = 0
while True:
    points = []
    labels = []
    cv2.setMouseCallback('Select Points (Press q for next object, esc to finish)', click_event, {'img_display': frame_display, 'points': points, 'labels': labels})
    
    while True:
        cv2.imshow('Select Points (Press q for next object, esc to finish)', frame_display)
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            if len(points) > 0:
                all_points.append(np.array(points, dtype=np.int32))
                all_labels.append(np.array(labels, dtype=int))
                all_obj_ids.append(obj_id)
                obj_id += 1
            break
        elif key == 27:
            if len(points) > 0:
                all_points.append(np.array(points, dtype=np.int32))
                all_labels.append(np.array(labels, dtype=int))
                all_obj_ids.append(obj_id)
            cv2.destroyAllWindows()
            break_outer = True
            break
    
    if 'break_outer' in locals():
        break

cv2.destroyAllWindows()

if len(all_points) == 0:
    raise ValueError("No points selected!")

print(f"Selected {len(all_points)} objects.")


state = predictor.init_state(video_path=VIDEO_PATH)

cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
ret, frame_bgr = cap.read()
frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)

masks_combined = np.zeros((frame_height, frame_width), dtype=np.float32)

for i, obj_id in enumerate(all_obj_ids):
    frame_idx, object_ids, masks = predictor.add_new_points_or_box(
        state,
        frame_idx=0,
        points=all_points[i],
        labels=all_labels[i],
        obj_id=obj_id
    )
    if masks is not None and obj_id in object_ids:
        mask_idx = object_ids.index(obj_id)
        mask = F.sigmoid(masks[mask_idx]).cpu().numpy().squeeze()
        masks_combined = np.maximum(masks_combined, mask)

initial_mask_binary = (masks_combined > 0.5)
isolated_frame_rgb = apply_mask_to_frame(frame_rgb, initial_mask_binary)
isolated_frame_bgr = cv2.cvtColor(isolated_frame_rgb, cv2.COLOR_RGB2BGR)
out.write(isolated_frame_bgr)


print(f"Starting tracking {total_frames} frames...")

cap.set(cv2.CAP_PROP_POS_FRAMES, 1)

for frame_idx_propagate, object_ids, masks in tqdm(
        predictor.propagate_in_video(state),
        total=total_frames, initial=1, desc="Segmenting frames"):

    ret, frame_bgr = cap.read()
    if not ret:
        break

    frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)

    masks_combined = np.zeros((frame_height, frame_width), dtype=np.float32)

    if masks is not None:
        for obj_id in all_obj_ids:
            if obj_id in object_ids:
                mask_idx = object_ids.index(obj_id)
                mask = F.sigmoid(masks[mask_idx]).cpu().numpy().squeeze()
                if mask.shape != (frame_height, frame_width):
                    mask = cv2.resize(mask, (frame_width, frame_height), interpolation=cv2.INTER_LINEAR)
                masks_combined = np.maximum(masks_combined, mask)

    new_mask_binary = (masks_combined > 0.5)
    isolated_frame_rgb = apply_mask_to_frame(frame_rgb, new_mask_binary)
    isolated_frame_bgr = cv2.cvtColor(isolated_frame_rgb, cv2.COLOR_RGB2BGR)
    out.write(isolated_frame_bgr)


cap.release()
out.release()
cv2.destroyAllWindows()
print(f"Tracking completed! Video saved to: {OUTPUT_VIDEO_PATH}")



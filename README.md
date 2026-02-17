# Wrestling Pose & Biomechanics Analysis

**SAM 2 video segmentation** + **YOLOv11-pose** for extracting wrestler body keypoints frame-by-frame, followed by biomechanical feature calculation (joint angles, center of mass velocity/acceleration, estimated joint torques, movement phase detection).

Used for technique breakdown and tactical analysis in wrestling.

## Demo output examples
- InputVideo:

https://github.com/user-attachments/assets/16368cec-23d2-4420-a988-c377a7c955af

- Segmentaion:

https://github.com/user-attachments/assets/5e11363f-2046-4804-85be-db31e686ad60

- Pose estimation:

https://github.com/user-attachments/assets/ef30c868-a81a-4d8b-9fab-bb4fc23430ea

## Features

- Interactive point-prompt segmentation with **Segment Anything 2 (SAM 2)**
- Multi-object tracking & masking on wrestling video
- Person re-identification + selection with **StrongSORT**
- 17-keypoint pose estimation with **YOLOv11x-pose**
- Calculation of:
  - joint angles (knees, hips, trunk, ankles)
  - center of mass (COM) position, velocity, acceleration
  - estimated joint torques & power
  - automatic movement phase detection (approach, deep dip, explosive lift, …)
- CSV export (frame-level biomechanical time-series)
- Summary report & matplotlib visualization of key metrics


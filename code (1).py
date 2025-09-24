
!pip install opencv-python-headless --quiet

import cv2
import numpy as np
import matplotlib.pyplot as plt
import random
import os
from sklearn.metrics import precision_score, recall_score, f1_score, accuracy_score


def generate_video_frames(num_frames=10, frame_size=(416, 416), max_vehicles=10):
    os.makedirs("frames", exist_ok=True)
    vehicle_data = []

    for i in range(num_frames):
        frame = np.ones((frame_size[1], frame_size[0], 3), dtype=np.uint8) * 255
        vehicles = []

        for _ in range(random.randint(1, max_vehicles)):
            x, y = random.randint(0, 350), random.randint(0, 350)
            w, h = random.randint(20, 40), random.randint(10, 20)
            cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 0, 255), -1)
            vehicles.append((x, y, w, h))

        frame_path = f"frames/frame_{i}.jpg"
        cv2.imwrite(frame_path, frame)
        vehicle_data.append((frame_path, vehicles))

    return vehicle_data

data = generate_video_frames()


def visualize_frames_with_vehicles(data, num_display=5):
    fig, axes = plt.subplots(1, num_display, figsize=(20, 5))
    for i in range(num_display):
        frame_path, vehicles = data[i]
        img = cv2.imread(frame_path)
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        axes[i].imshow(img_rgb)
        axes[i].set_title(f"Frame {i} - {len(vehicles)} vehicles")
        axes[i].axis("off")
    plt.tight_layout()
    plt.show()

visualize_frames_with_vehicles(data)


def simulate_hybrid_detection(ground_truth_data, detection_variance=10):
    results = []
    for frame_path, true_boxes in ground_truth_data:
        predicted_boxes = []
        for (x, y, w, h) in true_boxes:
            dx = x + random.randint(-detection_variance, detection_variance)
            dy = y + random.randint(-detection_variance, detection_variance)
            dw = w + random.randint(-3, 3)
            dh = h + random.randint(-2, 2)
            predicted_boxes.append((dx, dy, dw, dh))
        results.append((frame_path, predicted_boxes))
    return results

predicted_data = simulate_hybrid_detection(data)


def evaluate_detection(true_data, pred_data, iou_threshold=0.5):
    y_true = []
    y_pred = []

    for (_, true_boxes), (_, pred_boxes) in zip(true_data, pred_data):
        for tb in true_boxes:
            tx, ty, tw, th = tb
            found_match = False
            for pb in pred_boxes:
                px, py, pw, ph = pb
                inter_x1 = max(tx, px)
                inter_y1 = max(ty, py)
                inter_x2 = min(tx+tw, px+pw)
                inter_y2 = min(ty+th, py+ph)
                inter_area = max(0, inter_x2 - inter_x1) * max(0, inter_y2 - inter_y1)
                true_area = tw * th
                pred_area = pw * ph
                union_area = true_area + pred_area - inter_area
                iou = inter_area / union_area if union_area > 0 else 0
                if iou >= iou_threshold:
                    found_match = True
                    break
            y_true.append(1)
            y_pred.append(1 if found_match else 0)
        for _ in range(len(pred_boxes) - len(true_boxes)):
            y_true.append(0)
            y_pred.append(1)

    precision = precision_score(y_true, y_pred, zero_division=0)
    recall = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    accuracy = accuracy_score(y_true, y_pred)
    return {
        'Precision': round(precision * 100, 2),
        'Recall': round(recall * 100, 2),
        'F1 Score': round(f1 * 100, 2),
        'Accuracy': round(accuracy * 100, 2)
    }

metrics = evaluate_detection(synthetic_data, predicted_data)
print("🔍 Detection Performance:\n", metrics)


def visualize_predictions(true_data, pred_data, num_display=5):
    fig, axes = plt.subplots(1, num_display, figsize=(20, 5))
    for i in range(num_display):
        frame_path, true_boxes = true_data[i]
        _, pred_boxes = pred_data[i]

        img = cv2.imread(frame_path)

        for (x, y, w, h) in true_boxes:
            cv2.rectangle(img, (x, y), (x+w, y+h), (0, 0, 255), 2)  # Red = True
        for (x, y, w, h) in pred_boxes:
            cv2.rectangle(img, (x, y), (x+w, y+h), (0, 255, 0), 2)  # Green = Predicted

        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        axes[i].imshow(img_rgb)
        axes[i].set_title(f"Frame {i}")
        axes[i].axis("off")
    plt.tight_layout()
    plt.show()

visualize_predictions(Ori_data, predicted_data)

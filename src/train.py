
# from roboflow import Roboflow
# rf = Roboflow(api_key="vXA3407ZEqbFxDU6IQa0")
# project = rf.workspace("algosiumai").project("fire_smoke_2-0")
# version = project.version(3)
# dataset = version.download("yolo26")
                
                
                # !pip install roboflow

# from roboflow import Roboflow
# rf = Roboflow(api_key="vXA3407ZEqbFxDU6IQa0")
# project = rf.workspace("algosiumai").project("fire_smoke_2-0")
# version = project.version(4)
# dataset = version.download("yolo26")
                
                
                
from ultralytics import YOLO

model = YOLO("yolov8n.pt")

model.train(
    data="fire_smoke_2.0-4/data.yaml",
    epochs=100,
    patience=50,
    imgsz=640,
    batch=16,
    cos_lr=True,       # ← capital T
    lrf=0.001,
    dropout=0.1,
    mixup=0.1,
    copy_paste=0.2,
    cls=0.5,
    weight_decay=0.001,
    device=0
)




# from ultralytics import YOLO
# import cv2

# # Load your trained model
# model = YOLO("runs/detect/train2/weights/best.pt")

# # Open webcam
# cap = cv2.VideoCapture(0)

# while True:
#     ret, frame = cap.read()
#     if not ret:
#         break

#     # Run inference
#     results = model(frame, conf=0.3, iou=0.6)

#     # Draw results
#     annotated_frame = results[0].plot()

#     # Show output
#     cv2.imshow("YOLO Camera", annotated_frame)

#     if cv2.waitKey(1) & 0xFF == ord('q'):
#         break

# cap.release()
# cv2.destroyAllWindows()
from ultralytics import YOLO


model = YOLO("ultralytics/cfg/models/mamba-yolo/Mamba-YOLO-T.yaml").load("yolov8n.pt")  # build from YAML and transfer weights

# Train the model
results = model.train(data="ultralytics/cfg/datasets/VOC-edit.yaml",
                      batch=12, 
                      epochs=2, 
                      imgsz=640)

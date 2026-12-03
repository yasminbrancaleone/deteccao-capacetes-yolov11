from ultralytics import YOLO

# Treinamento com YOLOv11n
model = YOLO("yolo11n.pt")
model.train(
    data=r"C:\Users\Yasmin\Documents\git\yolo-analise\data.yaml",
    epochs=50,
    imgsz=640,
    batch=16,
    project=r"C:\Users\Yasmin\Documents\git\yolo-analise\runs\detect",
    name="train"
)

# Carrega o melhor modelo treinado (best.pt)
best_model = YOLO(r"C:\Users\Yasmin\Documents\git\yolo-analise\runs\detect\train\weights\best.pt")

# Inferência no vídeo com conf=0.50
best_model.predict(
    source=r"C:\Users\Yasmin\Documents\git\yolo-analise\video.mp4",
    conf=0.50,
    save=True,
    project=r"C:\Users\Yasmin\Documents\git\yolo-analise\runs\detect",
    name="predict_conf50"
)

# Inferência no vídeo com conf=0.80
best_model.predict(
    source=r"C:\Users\Yasmin\Documents\git\yolo-analise\video.mp4",
    conf=0.80,
    save=True,
    project=r"C:\Users\Yasmin\Documents\git\yolo-analise\runs\detect",
    name="predict_conf80"
)

print("Tudo finalizado! Verifique a pasta runs/detect/")
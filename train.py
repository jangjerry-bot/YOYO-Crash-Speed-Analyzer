import os
from ultralytics import YOLO

def main():
    os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

    # 1. 載入基底模型權重
    model = YOLO("yolov26m.pt")

    # 2. 執行微調訓練 (Fine-tuning)
    results = model.train(
        data="dataset/data.yaml",
        epochs=50,
        imgsz=1280,
        batch=4,
        device="cpu", # 若使用 Mac M1/M2/M3 可改為 "mps"
        workers=2,
        box=7.5,
        cls=1.5,
        augment=True,
        save=True,
        project="intersection_forensic_project",
        name="yolov26m_fine_tuned"
    )

    print("🎉 模型微調訓練完成！")
    print("📁 最佳權重檔儲存於: intersection_forensic_project/yolov26m_fine_tuned/weights/best.pt")

if __name__ == "__main__":
    main()

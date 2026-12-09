import os
from ultralytics import YOLO

def main():
    os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

    # 修正：檔名與 app.py 一致。原版寫成 "yolov26m.pt"（多一個 v），
    # 與 app.py 的 "yolo26m.pt" 對不起來，會載入失敗 / 下載到錯誤檔案。
    base_model = "yolo26m.pt"

    data_yaml = "dataset/data.yaml"
    if not os.path.exists(data_yaml):
        raise FileNotFoundError(
            f"找不到 {data_yaml}。請確認 dataset/ 已與 train.py 放在同一層，"
            "且 data.yaml 內的 train/val 路徑正確。"
        )

    # 1. 載入基底模型權重
    model = YOLO(base_model)

    # 2. 執行微調訓練 (Fine-tuning)
    results = model.train(
        data=data_yaml,
        epochs=50,
        imgsz=1280,
        batch=4,
        device="cpu",  # 若使用 Mac M1/M2/M3 可改為 "mps"
        workers=2,
        box=7.5,
        cls=1.5,
        augment=True,
        save=True,
        project="intersection_forensic_project",
        name="yolov26m_fine_tuned"
    )

    # 3. 在驗證集上評估，留下可稽核的指標（不要只看訓練 loss）。
    metrics = model.val(data=data_yaml)
    print("📊 驗證指標：")
    print(f"   mAP50: {metrics.box.map50:.4f}")
    print(f"   mAP50-95: {metrics.box.map:.4f}")

    print("🎉 模型微調訓練完成！")
    print("📁 最佳權重檔儲存於: intersection_forensic_project/yolov26m_fine_tuned/weights/best.pt")
    print("⚠️ 注意：app.py 目前載入的是原廠預訓練模型（yolo26x/m/s.pt），")
    print("   若要改用微調後的模型，請把 app.py 的模型選項改為上述 best.pt 的路徑。")

if __name__ == "__main__":
    main()

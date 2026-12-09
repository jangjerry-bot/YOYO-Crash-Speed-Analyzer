import hashlib
import os

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import re
import tempfile
import cv2
import easyocr
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image
import supervision as sv
from ultralytics import YOLO

hide_streamlit_style = """
    <style>
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    </style>
"""
st.markdown(hide_streamlit_style, unsafe_allow_html=True)


@st.cache_resource
def get_ocr_reader():
  return easyocr.Reader(["en"], gpu=False)


def calculate_sha256(file_path):
  sha256_hash = hashlib.sha256()
  with open(file_path, "rb") as f:
    for byte_block in iter(lambda: f.read(4096), b""):
      sha256_hash.update(byte_block)
  return sha256_hash.hexdigest()


def enhance_frame_for_detection(frame):
  lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
  l, a, b = cv2.split(lab)
  clahe = cv2.createCLAHE(clipLimit=4.0, tileGridSize=(8, 8))
  cl = clahe.apply(l)
  limg = cv2.merge((cl, a, b))
  return cv2.cvtColor(limg, cv2.COLOR_LAB2BGR)


st.set_page_config(
    page_title="AI 交通事故鑑識與安全分析平台",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    "<h1 style='text-align: center; color: #1E3A8A;'>AI"
    " 交通事故鑑識與安全分析平台</h1>",
    unsafe_allow_html=True,
)
st.markdown(
    "<p style='text-align: center; color: #64748B;'>專注物理測速，支援防抖動 EMA 深度濾波與採樣時間窗控制</p>",
    unsafe_allow_html=True,
)
st.markdown("---")

# ==================== 側邊欄：環境與時間設定 ====================
st.sidebar.markdown("### 🎥 攝影機物理參照系")
camera_type = st.sidebar.radio(
    "選擇影片來源類型",
    ["固定式監視器 (如太康國小 - 絕對測速)", "移動式行車記錄器 (如義士路二段 - 相對測速)"]
)

st.sidebar.markdown("### ⏱️ 碰撞事件時間窗過濾")
enable_time_filter = st.sidebar.checkbox("啟用【碰撞前後 3 秒】精準分析", value=True)
if enable_time_filter:
    collision_time = st.sidebar.number_input(
        "輸入碰撞發生時間點 (秒)", min_value=0.0, max_value=3600.0, value=10.0, step=0.5
    )
    st.sidebar.caption(f"👉 系統將僅分析: {max(0, collision_time - 3.0):.1f}s 至 {collision_time + 3.0:.1f}s")
else:
    collision_time = 0.0

st.sidebar.markdown("---")
st.sidebar.markdown("### ⚙️ 偵測引擎與防抖設定")
detection_engine = st.sidebar.selectbox(
    "選擇動態捕捉核心",
    [
        "YOLO26 智慧深度檢測 (推薦：精準辨識車/機車輪廓，免疫樹葉)",
        "MOG2 區域暴力捕捉 (需搭配極小 ROI 遮罩)",
    ],
)

if "YOLO26" in detection_engine:
  selected_model_name = st.sidebar.selectbox(
      "選擇 AI 辨識模型",
      ["yolo26x.pt", "yolo26m.pt", "yolo26s.pt"], index=0
  )
  conf_threshold = st.sidebar.slider("模型置信度閾值", 0.01, 0.50, 0.15, 0.01)
  iou_threshold = st.sidebar.slider("交疊抑制閾值 (IoU)", 0.1, 0.9, 0.50, 0.05)
  inference_size = st.sidebar.selectbox("推論解析度", [1280, 960, 640], index=0)
else:
  mog2_var_threshold = st.sidebar.slider("MOG2 變異閾值 (越低越靈敏)", 10, 100, 25, 5)
  min_contour_area = st.sidebar.slider("動態目標最小像素面積", 20, 2000, 100, 20)
  morph_close_size = st.sidebar.slider("物件合併容忍度 (切開相近車輛)", 1, 31, 5, 2)

# 🌟 新增：抗抖動與濾波核心參數
st.sidebar.markdown("### 🎢 速度數學濾波與防抖 (抗突波)")
speed_calc_frames = st.sidebar.slider("測速採樣影格跨度 (數值越大，抗干擾越強，但反應較慢)", 5, 45, 15, 5)
ema_alpha = st.sidebar.slider("EMA 速度平滑係數 (數值越小，越能吸收瞬間暴衝)", 0.01, 1.00, 0.10, 0.01)

st.sidebar.markdown("---")
st.sidebar.markdown("### 📏 測速與 ROI 範圍設定")
pixel_to_kmh_scale = st.sidebar.slider("像素位移轉時速係數", 0.01, 1.00, 0.08, 0.01)
st.sidebar.caption("👉 請利用 ROI 將無關的樹木、對向車道排除在橘色框外")
roi_x1 = st.sidebar.slider("ROI 左界 (比例)", 0.0, 1.0, 0.20)
roi_y1 = st.sidebar.slider("ROI 上界 (比例)", 0.0, 1.0, 0.30)
roi_x2 = st.sidebar.slider("ROI 右界 (比例)", 0.0, 1.0, 0.80)
roi_y2 = st.sidebar.slider("ROI 下界 (比例)", 0.0, 1.0, 0.90)


# ==================== Session State 初始化 ====================
if "analysis_done" not in st.session_state:
  st.session_state.analysis_done = False
if "output_path" not in st.session_state:
  st.session_state.output_path = None
if "df_result" not in st.session_state:
  st.session_state.df_result = None

# ==================== 主頁面 ====================
tab1, tab2, tab3 = st.tabs(["📁 1. 證據載入", "🔍 2. 預覽與分析", "📊 3. 鑑識報告"])

with tab1:
  st.subheader("數位證據檔案載入")
  uploaded_file = st.file_uploader("請上傳影片檔案", type=["mov", "mp4", "avi"])

  if uploaded_file is not None:
    tfile = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
    tfile.write(uploaded_file.read())
    st.session_state.video_path = tfile.name
    st.session_state.file_hash = calculate_sha256(st.session_state.video_path)

    cap = cv2.VideoCapture(st.session_state.video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    fps = fps if fps > 0 else 30.0
    cap.release()
    st.success(f"✅ 影片載入成功！總影格: {total_frames} | FPS: {fps:.1f}")

with tab2:
  st.subheader("分析參數與影像預覽")
  if "video_path" in st.session_state:
    cap = cv2.VideoCapture(st.session_state.video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    fps = fps if fps > 0 else 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    default_frame = int(collision_time * fps) if enable_time_filter else 0
    default_frame = max(0, min(default_frame, total_frames - 1))

    selected_frame_idx = st.slider("選擇預覽影格編號", 0, max(0, total_frames - 1), default_frame)
    cap.set(cv2.CAP_PROP_POS_FRAMES, selected_frame_idx)
    ret, frame = cap.read()
    cap.release()

    if ret:
      preview_frame = frame.copy()
      rx1, ry1 = int(roi_x1 * width), int(roi_y1 * height)
      rx2, ry2 = int(roi_x2 * width), int(roi_y2 * height)
      
      mask = np.zeros_like(preview_frame)
      mask[ry1:ry2, rx1:rx2] = preview_frame[ry1:ry2, rx1:rx2]
      preview_frame = cv2.addWeighted(preview_frame, 0.4, mask, 0.6, 0)
      cv2.rectangle(preview_frame, (rx1, ry1), (rx2, ry2), (0, 165, 255), 3)

      st.image(cv2.cvtColor(preview_frame, cv2.COLOR_BGR2RGB), caption="橘色框外將被系統強制過濾", use_container_width=True)

    st.markdown("---")
    if st.button("🚀 啟動黃金時間窗鑑識分析", type="primary"):
      progress_bar = st.progress(0)
      status_text = st.empty()

      cap = cv2.VideoCapture(st.session_state.video_path)
      output_path = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4").name
      fourcc = cv2.VideoWriter_fourcc(*"avc1")
      out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

      ocr_reader = get_ocr_reader() if "行車記錄器" in camera_type else None

      box_annotator = sv.BoxAnnotator(thickness=2, color_lookup=sv.ColorLookup.TRACK)
      label_annotator = sv.LabelAnnotator(text_scale=0.5, text_padding=4, color_lookup=sv.ColorLookup.TRACK)

      if "MOG2" in detection_engine:
        bg_subtractor = cv2.createBackgroundSubtractorMOG2(history=500, varThreshold=mog2_var_threshold, detectShadows=True)
        mog2_tracks = {}
        next_track_id = 1
      else:
        model = YOLO(selected_model_name)
        yolo_tracks = {}

      csv_records = []
      frame_count = 0
      last_valid_speed = 0.0 if "監視器" in camera_type else 50.0
      
      start_time = max(0, collision_time - 3.0) if enable_time_filter else 0.0
      end_time = collision_time + 3.0 if enable_time_filter else (total_frames / fps)

      while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
          break

        frame_count += 1
        current_time = frame_count / fps

        if enable_time_filter:
            if current_time < start_time:
                continue
            if current_time > end_time:
                break

        rx1, ry1 = int(roi_x1 * width), int(roi_y1 * height)
        rx2, ry2 = int(roi_x2 * width), int(roi_y2 * height)

        processed_frame = frame.copy()
        active_targets = 0
        max_object_speed = 0.0

        if "MOG2" in detection_engine:
          mask_frame = np.zeros_like(processed_frame)
          mask_frame[ry1:ry2, rx1:rx2] = processed_frame[ry1:ry2, rx1:rx2]
          
          boxes_list, track_ids_list, custom_labels = [], [], []
          fg_mask = bg_subtractor.apply(mask_frame)
          _, thresh = cv2.threshold(fg_mask, 200, 255, cv2.THRESH_BINARY)

          kernel_close = cv2.getStructuringElement(cv2.MORPH_RECT, (morph_close_size, morph_close_size))
          thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel_close)
          
          contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
          current_frame_tracks = {}

          for cnt in contours:
            if cv2.contourArea(cnt) >= min_contour_area:
              x, y, w, h = cv2.boundingRect(cnt)
              cx, cy = x + w / 2, y + h / 2
              
              if rx1 <= cx <= rx2 and ry1 <= cy <= ry2:
                matched_id = None
                min_dist = 60.0
                for tid, data in mog2_tracks.items():
                  dist = np.sqrt((cx - data["history"][-1][0])**2 + (cy - data["history"][-1][1])**2)
                  if dist < min_dist:
                    min_dist, matched_id = dist, tid

                if matched_id is not None:
                  current_id = matched_id
                  current_frame_tracks[current_id] = mog2_tracks[matched_id]
                else:
                  current_id = next_track_id
                  next_track_id += 1
                  current_frame_tracks[current_id] = {"history": [], "smoothed_speed": 0.0}

                # 🌟 動態套用測速採樣影格跨度
                current_frame_tracks[current_id]["history"].append((cx, cy, current_time))
                if len(current_frame_tracks[current_id]["history"]) > speed_calc_frames:
                    current_frame_tracks[current_id]["history"].pop(0)

                hist = current_frame_tracks[current_id]["history"]
                pixel_speed = 0.0
                
                # 至少累積足夠的幀數才計算，減少初期雜訊
                if len(hist) >= min(3, speed_calc_frames): 
                    old_cx, old_cy, old_time = hist[0]
                    dt = current_time - old_time
                    if dt > 0:
                        raw_speed = (np.sqrt((cx - old_cx)**2 + (cy - old_cy)**2) / dt) * pixel_to_kmh_scale
                        # 🌟 動態套用 EMA 平滑濾波係數
                        pixel_speed = (ema_alpha) * raw_speed + (1.0 - ema_alpha) * current_frame_tracks[current_id]["smoothed_speed"]
                        current_frame_tracks[current_id]["smoothed_speed"] = pixel_speed
                
                active_targets += 1
                if pixel_speed > max_object_speed: max_object_speed = pixel_speed

                boxes_list.append([x, y, x + w, y + h])
                track_ids_list.append(current_id)
                custom_labels.append(f"ID #{current_id} | {pixel_speed:.1f} km/h")

          mog2_tracks = current_frame_tracks

          if boxes_list:
            detections = sv.Detections(
                xyxy=np.array(boxes_list, dtype=np.float32),
                tracker_id=np.array(track_ids_list, dtype=int),
                class_id=np.zeros(len(boxes_list), dtype=int)
            )
            frame = box_annotator.annotate(scene=frame, detections=detections)
            frame = label_annotator.annotate(scene=frame, detections=detections, labels=custom_labels)

        else:
          results = model.track(processed_frame, persist=True, device="cpu", verbose=False, conf=conf_threshold, iou=iou_threshold, imgsz=inference_size, augment=True, classes=[2, 3])
          
          if results[0].boxes is not None and results[0].boxes.id is not None:
            detections = sv.Detections.from_ultralytics(results[0])
            custom_labels = []
            
            for i in range(len(detections)):
                box = detections.xyxy[i]
                tracker_id = int(detections.tracker_id[i])
                class_id = int(detections.class_id[i])
                cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
                
                if not (rx1 <= cx <= rx2 and ry1 <= cy <= ry2):
                    continue
                    
                active_targets += 1
                if tracker_id not in yolo_tracks:
                    yolo_tracks[tracker_id] = {"history": [], "smoothed_speed": 0.0}
                
                yolo_tracks[tracker_id]["history"].append((cx, cy, current_time))
                if len(yolo_tracks[tracker_id]["history"]) > speed_calc_frames:
                    yolo_tracks[tracker_id]["history"].pop(0)
                
                hist = yolo_tracks[tracker_id]["history"]
                pixel_speed = 0.0
                if len(hist) >= min(3, speed_calc_frames): 
                    old_cx, old_cy, old_time = hist[0]
                    dt = current_time - old_time
                    if dt > 0:
                        raw_speed = (np.sqrt((cx - old_cx)**2 + (cy - old_cy)**2) / dt) * pixel_to_kmh_scale
                        pixel_speed = (ema_alpha) * raw_speed + (1.0 - ema_alpha) * yolo_tracks[tracker_id]["smoothed_speed"]
                        yolo_tracks[tracker_id]["smoothed_speed"] = pixel_speed
                
                if pixel_speed > max_object_speed: max_object_speed = pixel_speed
                custom_labels.append(f"ID {tracker_id} {model.names[class_id]} | {pixel_speed:.1f} km/h")
                
                single_det = sv.Detections(xyxy=np.array([box]), tracker_id=np.array([tracker_id]), class_id=np.array([class_id]))
                box_annotator.annotate(scene=frame, detections=single_det)
                label_annotator.annotate(scene=frame, detections=single_det, labels=[custom_labels[-1]])

        current_osd_speed = 0.0
        if "行車記錄器" in camera_type:
            if frame_count % 3 == 0 or frame_count == 1:
              try:
                osd_crop = frame[int(height * 0.82):height, int(width * 0.55):width]
                ocr_results = ocr_reader.readtext(cv2.cvtColor(cv2.resize(osd_crop, (0, 0), fx=2.0, fy=2.0), cv2.COLOR_BGR2GRAY), detail=0)
                match = re.search(r"(\d{2,3})\s*km/h", " ".join(ocr_results), re.IGNORECASE)
                if match and 10.0 <= float(match.group(1)) <= 150.0:
                  last_valid_speed = float(match.group(1))
              except: pass
            current_osd_speed = last_valid_speed

        cv2.rectangle(frame, (rx1, ry1), (rx2, ry2), (0, 165, 255), 2)
        cv2.rectangle(frame, (20, 15), (550, 85), (0, 0, 0), -1)
        cv2.putText(frame, f"Time: {current_time:.1f}s | Camera Speed: {current_osd_speed:.1f} km/h", (30, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        cv2.putText(frame, f"Targets: {active_targets} | Max Object Speed: {max_object_speed:.1f} km/h", (30, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        csv_records.append({
            "Time(s)": round(current_time, 2),
            "Camera_Speed(km/h)": round(current_osd_speed, 2),
            "Tracked_Targets": active_targets,
            "Target_Speed(km/h)": round(max_object_speed, 1),
        })

        out.write(frame)
        progress_bar.progress(min((current_time - start_time) / 6.0, 1.0) if enable_time_filter else min(frame_count / total_frames, 1.0))
        status_text.text(f"分析進度: 影片時間 {current_time:.1f} 秒")

      cap.release()
      out.release()
      status_text.success("分析完成！請至標籤頁 3 查看結果與下載報告。")

      st.session_state.output_path = output_path
      st.session_state.df_result = pd.DataFrame(csv_records)
      st.session_state.analysis_done = True

with tab3:
  st.subheader("📊 鑑識分析摘要與證據導出")
  if st.session_state.analysis_done:
    if st.session_state.output_path and os.path.exists(st.session_state.output_path):
      st.video(st.session_state.output_path)
      with open(st.session_state.output_path, "rb") as video_file:
        st.download_button("📥 下載黃金 6 秒鑑識影片 (MP4)", data=video_file.read(), file_name="collision_forensic.mp4", mime="video/mp4")
    if st.session_state.df_result is not None and not st.session_state.df_result.empty:
      st.subheader("📋 結構化數據偵測紀錄")
      st.dataframe(st.session_state.df_result, use_container_width=True)
      st.download_button("📊 下載分析數據 (CSV)", data=st.session_state.df_result.to_csv(index=False).encode("utf-8"), file_name="collision_data.csv", mime="text/csv")

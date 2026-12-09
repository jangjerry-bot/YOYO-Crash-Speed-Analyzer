"""
AI 交通事故鑑識與安全分析平台 v2（修正版）
主要修正：4 點透視校正取代手動時速係數、底部接地點、實際時間戳、
原始+平滑速度並列、逐車軌跡 CSV、params.json。
使用前必讀：README_CALIBRATION.md
"""
import hashlib
import json
import os

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import re
import tempfile
import cv2
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image
import supervision as sv
from ultralytics import YOLO

try:
    from streamlit_image_coordinates import streamlit_image_coordinates
    CLICK_AVAILABLE = True
except Exception:
    CLICK_AVAILABLE = False
    streamlit_image_coordinates = None

_OCR_READER = None


def get_ocr_reader():
    global _OCR_READER
    if _OCR_READER is None:
        import easyocr
        _OCR_READER = easyocr.Reader(["en"], gpu=False)
    return _OCR_READER


def calculate_sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def enhance_frame_for_detection(frame, enabled: bool):
    """CLAHE 亮度增強（可選）。只用於偵測輸入，不改變原始幀。"""
    if not enabled:
        return frame
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=4.0, tileGridSize=(8, 8))
    cl = clahe.apply(l)
    limg = cv2.merge((cl, a, b))
    return cv2.cvtColor(limg, cv2.COLOR_LAB2BGR)


def compute_homography(cal_points):
    """cal_points: [(px, py, wx_m, wy_m) x 4] -> (H, reprojection_error_m)"""
    if len(cal_points) != 4:
        return None, None
    src = np.array([[p[0], p[1]] for p in cal_points], dtype=np.float32)
    dst = np.array([[p[2], p[3]] for p in cal_points], dtype=np.float32)
    area = abs(cv2.contourArea(src))
    if area < 100.0:
        return None, None
    H, _ = cv2.findHomography(src, dst, method=0)
    if H is None:
        return None, None
    projected = []
    for px, py, _, _ in cal_points:
        pt = np.array([px, py, 1.0], dtype=float)
        out = H @ pt
        projected.append(out[:2] / out[2])
    projected = np.array(projected)
    err = float(np.sqrt(((projected - dst) ** 2).sum(axis=1)).mean())
    return H, err


def project_point(H, x, y):
    pt = np.array([x, y, 1.0], dtype=float)
    out = H @ pt
    if abs(out[2]) < 1e-9:
        return None
    return float(out[0] / out[2]), float(out[1] / out[2])


def speed_from_history(hist, fps):
    """hist: [(world_x_m, world_y_m, time_s), ...] -> (raw, low, high) km/h"""
    if len(hist) < 2:
        return 0.0, 0.0, 0.0
    x0, y0, t0 = hist[0]
    x1, y1, t1 = hist[-1]
    dist = float(np.hypot(x1 - x0, y1 - y0))
    dt = float(t1 - t0)
    if dt <= 0 or dist <= 0:
        return 0.0, 0.0, 0.0
    raw = dist / dt * 3.6
    frame_dt = 1.0 / fps if fps and fps > 0 else 1.0 / 30.0
    low = max(0.0, dist - 0.5) / (dt + frame_dt) * 3.6
    high = (dist + 0.5) / max(dt - frame_dt, 1e-6) * 3.6 if dt > frame_dt else raw
    return raw, low, high

hide_streamlit_style = """
    <style>
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    </style>
"""
st.markdown(hide_streamlit_style, unsafe_allow_html=True)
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
    "<p style='text-align: center; color: #64748B;'>專注物理測速：透視校正 + 接地點追蹤 + 原始/平滑速度並列 + 誤差界</p>",
    unsafe_allow_html=True,
)
st.markdown("---")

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
    inference_size = st.sidebar.selectbox("推論解析度", [1280, 960, 640], index=0)
    st.sidebar.caption("註：YOLO26 為無 NMS 端到端模型，IoU 閾值不適用，已移除該滑桿。")
else:
    mog2_var_threshold = st.sidebar.slider("MOG2 變異閾值 (越低越靈敏)", 10, 100, 25, 5)
    min_contour_area = st.sidebar.slider("動態目標最小像素面積", 20, 2000, 100, 20)
    morph_close_size = st.sidebar.slider("物件合併容忍度 (切開相近車輛)", 1, 31, 5, 2)

use_clahe = st.sidebar.checkbox("啟用 CLAHE 亮度增強（偵測用）", value=False)
st.sidebar.markdown("### 🎢 速度數學濾波與防抖 (抗突波)")
speed_calc_frames = st.sidebar.slider("測速採樣影格跨度 (數值越大，抗干擾越強，但反應較慢)", 5, 45, 15, 5)
ema_alpha = st.sidebar.slider("EMA 速度平滑係數 (數值越小，越能吸收瞬間暴衝)", 0.01, 1.00, 0.10, 0.01)
st.sidebar.caption("⚠️ 鑑識報告同時列出原始速度與平滑速度，請以原始速度為主、平滑速度為參考，不要只看平滑值。")
st.sidebar.markdown("---")
st.sidebar.markdown("### 📏 測速與 ROI 範圍設定")
st.sidebar.caption("👉 請利用 ROI 將無關的樹木、對向車道排除在橘色框外")
roi_x1 = st.sidebar.slider("ROI 左界 (比例)", 0.0, 1.0, 0.20)
roi_y1 = st.sidebar.slider("ROI 上界 (比例)", 0.0, 1.0, 0.30)
roi_x2 = st.sidebar.slider("ROI 右界 (比例)", 0.0, 1.0, 0.80)
roi_y2 = st.sidebar.slider("ROI 下界 (比例)", 0.0, 1.0, 0.90)

if "analysis_done" not in st.session_state:
    st.session_state.analysis_done = False
if "output_path" not in st.session_state:
    st.session_state.output_path = None
if "df_result" not in st.session_state:
    st.session_state.df_result = None
if "params" not in st.session_state:
    st.session_state.params = None
if "cal_clicks" not in st.session_state:
    st.session_state.cal_clicks = []
if "cal_click_ts" not in st.session_state:
    st.session_state.cal_click_ts = None
if "cal_points" not in st.session_state:
    # 預設值只是範例格式，不是實測值；使用者務必改成現場量測值。
    st.session_state.cal_points = [
        {"px": 400.0, "py": 600.0, "wx": 0.0, "wy": 0.0},
        {"px": 800.0, "py": 600.0, "wx": 3.5, "wy": 0.0},
        {"px": 300.0, "py": 900.0, "wx": 0.0, "wy": 10.0},
        {"px": 900.0, "py": 900.0, "wx": 3.5, "wy": 10.0},
    ]

tab1, tab2, tab3 = st.tabs(["📁 1. 證據載入", "🔍 2. 預覽與分析", "📊 3. 鑑識報告"])

with tab1:
    st.subheader("數位證據檔案載入")
    uploaded_file = st.file_uploader("請上傳影片檔案", type=["mov", "mp4", "avi"])
    if uploaded_file is not None:
        raw_bytes = uploaded_file.getvalue()
        st.session_state.file_hash = calculate_sha256_bytes(raw_bytes)
        st.session_state.original_filename = uploaded_file.name
        st.session_state.original_size = len(raw_bytes)
        suffix = os.path.splitext(uploaded_file.name)[1].lower() or ".mp4"
        tfile = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
        tfile.write(raw_bytes)
        tfile.close()
        st.session_state.video_path = tfile.name
        cap = cv2.VideoCapture(st.session_state.video_path)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        fps = fps if fps > 0 else 30.0
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cap.release()
        st.session_state.fps = fps
        st.session_state.video_width = width
        st.session_state.video_height = height
        st.success(f"✅ 影片載入成功！{uploaded_file.name} | 總影格: {total_frames} | FPS: {fps:.1f} | {width}x{height}")
        st.code(f"原始檔案 SHA256: {st.session_state.file_hash}")

with tab2:
    st.subheader("分析參數與影像預覽")
    st.markdown("### 🖱️ 點圖取點（推薦，不用手打像素座標）")
    st.caption("在下圖依序點 P1 → P2 → P3 → P4，每點一下，像素座標就會自動填入下方表格；你只要再填每個點的真實 X、Y（公尺）。點錯了按「清除已點的點」重來。")
    if "video_path" not in st.session_state:
        st.info("👆 請先到第 1 頁上傳影片，點圖取點才會出現。")
    elif not CLICK_AVAILABLE:
        st.warning("點圖功能需要套件 streamlit-image-coordinates，請先 pip install -r requirements.txt，再重新啟動程式。")
    else:
        _cap2 = cv2.VideoCapture(st.session_state.video_path)
        _fps2 = _cap2.get(cv2.CAP_PROP_FPS) or 30.0
        _w2 = int(_cap2.get(cv2.CAP_PROP_FRAME_WIDTH))
        _h2 = int(_cap2.get(cv2.CAP_PROP_FRAME_HEIGHT))
        _frame_idx = int(collision_time * _fps2) if enable_time_filter else 0
        _cap2.set(cv2.CAP_PROP_POS_FRAMES, max(0, _frame_idx))
        _ret2, _frame2 = _cap2.read()
        _cap2.release()
        if _ret2:
            _disp_w = 1280 if _w2 > 1280 else _w2
            _disp_h = int(_h2 * _disp_w / _w2)
            _small = cv2.resize(_frame2, (_disp_w, _disp_h))
            _pil = Image.fromarray(cv2.cvtColor(_small, cv2.COLOR_BGR2RGB))
            _clicked = streamlit_image_coordinates(_pil, key="cal_click_image")
            if _clicked is not None and _clicked.get("x") is not None:
                _ts = _clicked.get("timestamp")
                if _ts != st.session_state.get("cal_click_ts"):
                    st.session_state.cal_click_ts = _ts
                    _idx = len(st.session_state.cal_clicks)
                    if _idx < 4:
                        _scale = _w2 / _disp_w
                        _px = float(_clicked["x"] * _scale)
                        _py = float(_clicked["y"] * _scale)
                        st.session_state.cal_clicks.append((_px, _py))
                        st.session_state.cal_points[_idx]["px"] = _px
                        st.session_state.cal_points[_idx]["py"] = _py
                    else:
                        st.info("已經點滿 4 個點了，要重選請先按「清除已點的點」。")
            if st.session_state.cal_clicks:
                _txt = "、".join([f"P{i+1}=({x:.0f},{y:.0f})" for i, (x, y) in enumerate(st.session_state.cal_clicks)])
                st.success(f"已點 {len(st.session_state.cal_clicks)}/4：{_txt}")
            if st.button("清除已點的點"):
                st.session_state.cal_clicks = []
                st.session_state.cal_click_ts = None
        else:
            st.warning("讀不到該影格，請換一個碰撞時間點再試。")
    st.markdown("### 📏 地面校正（透視投影）— 必填，否則不計算時速")
    st.warning(
        "請在現場實測 4 個地面固定點的真實距離（例如車道線、標線、路緣的間距），"
        "再把該點在畫面中的像素座標與真實座標（公尺）填入下表。"
        "下方預設值只是範例格式，不是實測值；未改成實測值就分析，時速仍是錯的。"
        "詳細量測方法見 README_CALIBRATION.md。"
    )
    cal_cols = st.columns(4)
    for i in range(4):
        with cal_cols[i]:
            st.markdown(f"**校正點 P{i + 1}**")
            st.session_state.cal_points[i]["px"] = st.number_input(
                f"P{i + 1} 像素 X", value=float(st.session_state.cal_points[i]["px"]), step=1.0, key=f"cal_px_{i}")
            st.session_state.cal_points[i]["py"] = st.number_input(
                f"P{i + 1} 像素 Y", value=float(st.session_state.cal_points[i]["py"]), step=1.0, key=f"cal_py_{i}")
            st.session_state.cal_points[i]["wx"] = st.number_input(
                f"P{i + 1} 真實 X (m)", value=float(st.session_state.cal_points[i]["wx"]), step=0.1, key=f"cal_wx_{i}")
            st.session_state.cal_points[i]["wy"] = st.number_input(
                f"P{i + 1} 真實 Y (m)", value=float(st.session_state.cal_points[i]["wy"]), step=0.1, key=f"cal_wy_{i}")
    cal_tuples = [(p["px"], p["py"], p["wx"], p["wy"]) for p in st.session_state.cal_points]
    H, cal_err = compute_homography(cal_tuples)
    if H is None:
        st.error("❌ 校正點無效：請確認 4 個點不共線、且形成一個四邊形（面積過小會被拒絕）。")
    else:
        st.success(f"✅ 校正矩陣已建立，反投影平均誤差：{cal_err:.3f} 公尺（誤差越大，時速越不可信，請重標點位）。")
        if cal_err > 0.5:
            st.warning("反投影誤差超過 0.5 公尺，建議重新量測 / 重新標定校正點。")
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
            for i, (px, py, wx, wy) in enumerate(cal_tuples):
                cv2.circle(preview_frame, (int(px), int(py)), 8, (0, 255, 0), -1)
                cv2.putText(preview_frame, f"P{i + 1} ({wx:.1f},{wy:.1f})", (int(px) + 10, int(py)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            st.image(cv2.cvtColor(preview_frame, cv2.COLOR_BGR2RGB),
                     caption="橘色框外將被系統強制過濾；綠點為校正點 P1-P4", use_container_width=True)
        st.markdown("---")
        if st.button("🚀 啟動黃金時間窗鑑識分析", type="primary"):
            if H is None:
                st.error("❌ 未完成有效地面校正，無法計算時速。請先填好 4 個校正點再分析。")
                st.stop()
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
            last_valid_speed = None
            time_source = "frame_pts_ms"
            start_time = max(0, collision_time - 3.0) if enable_time_filter else 0.0
            end_time = collision_time + 3.0 if enable_time_filter else (total_frames / fps)
            window_seconds = max(end_time - start_time, 1e-6)
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break
                frame_count += 1
                pts_ms = cap.get(cv2.CAP_PROP_POS_MSEC)
                if pts_ms and pts_ms > 0:
                    current_time = pts_ms / 1000.0
                else:
                    current_time = frame_count / fps
                    time_source = "frame_count_div_fps_fallback"
                if enable_time_filter:
                    if current_time < start_time:
                        continue
                    if current_time > end_time:
                        break
                rx1, ry1 = int(roi_x1 * width), int(roi_y1 * height)
                rx2, ry2 = int(roi_x2 * width), int(roi_y2 * height)
                processed_frame = enhance_frame_for_detection(frame.copy(), use_clahe)
                active_targets = 0
                max_raw_speed = 0.0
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
                            cx, cy_ground = x + w / 2, y + h
                            if rx1 <= cx <= rx2 and ry1 <= cy_ground <= ry2:
                                matched_id = None
                                min_dist = 60.0
                                for tid, data in mog2_tracks.items():
                                    dist = np.sqrt((cx - data["history_px"][-1][0]) ** 2 + (cy_ground - data["history_px"][-1][1]) ** 2)
                                    if dist < min_dist:
                                        min_dist, matched_id = dist, tid
                                if matched_id is not None:
                                    current_id = matched_id
                                    current_frame_tracks[current_id] = mog2_tracks[matched_id]
                                else:
                                    current_id = next_track_id
                                    next_track_id += 1
                                    current_frame_tracks[current_id] = {"history": [], "history_px": [], "smoothed_speed": None}
                                world = project_point(H, cx, cy_ground)
                                if world is None:
                                    continue
                                current_frame_tracks[current_id]["history"].append((world[0], world[1], current_time))
                                current_frame_tracks[current_id]["history_px"].append((cx, cy_ground, current_time))
                                for key in ("history", "history_px"):
                                    if len(current_frame_tracks[current_id][key]) > speed_calc_frames:
                                        current_frame_tracks[current_id][key].pop(0)
                                hist = current_frame_tracks[current_id]["history"]
                                raw_speed, low_speed, high_speed = (0.0, 0.0, 0.0)
                                if len(hist) >= min(3, speed_calc_frames):
                                    raw_speed, low_speed, high_speed = speed_from_history(hist, fps)
                                    prev = current_frame_tracks[current_id]["smoothed_speed"]
                                    if prev is None:
                                        smoothed = raw_speed
                                    else:
                                        smoothed = ema_alpha * raw_speed + (1.0 - ema_alpha) * prev
                                    current_frame_tracks[current_id]["smoothed_speed"] = smoothed
                                else:
                                    smoothed = current_frame_tracks[current_id]["smoothed_speed"] or 0.0
                                active_targets += 1
                                if raw_speed > max_raw_speed:
                                    max_raw_speed = raw_speed
                                csv_records.append({
                                    "Frame": frame_count, "Time(s)": round(current_time, 3),
                                    "Track_ID": current_id, "Class": "MOG2_contour",
                                    "Pixel_X": round(cx, 1), "Pixel_Y_ground": round(cy_ground, 1),
                                    "World_X(m)": round(world[0], 3), "World_Y(m)": round(world[1], 3),
                                    "Raw_Speed(km/h)": round(raw_speed, 1),
                                    "Smoothed_Speed(km/h)": round(smoothed, 1),
                                    "Speed_Low(km/h)": round(low_speed, 1),
                                    "Speed_High(km/h)": round(high_speed, 1),
                                    "Camera_Speed_OSD(km/h)": "" if last_valid_speed is None else round(last_valid_speed, 1),
                                    "Time_Source": time_source,
                                })
                                boxes_list.append([x, y, x + w, y + h])
                                track_ids_list.append(current_id)
                                custom_labels.append(f"ID #{current_id} | 原始 {raw_speed:.1f} / 平滑 {smoothed:.1f} km/h")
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
                    results = model.track(processed_frame, persist=True, device="cpu", verbose=False,
                                          conf=conf_threshold, imgsz=inference_size, augment=False, classes=[2, 3])
                    if results[0].boxes is not None and results[0].boxes.id is not None:
                        detections = sv.Detections.from_ultralytics(results[0])
                        for i in range(len(detections)):
                            box = detections.xyxy[i]
                            tracker_id = int(detections.tracker_id[i])
                            class_id = int(detections.class_id[i])
                            cx = (box[0] + box[2]) / 2
                            cy_ground = box[3]
                            if not (rx1 <= cx <= rx2 and ry1 <= cy_ground <= ry2):
                                continue
                            active_targets += 1
                            if tracker_id not in yolo_tracks:
                                yolo_tracks[tracker_id] = {"history": [], "smoothed_speed": None}
                            world = project_point(H, cx, cy_ground)
                            if world is None:
                                continue
                            yolo_tracks[tracker_id]["history"].append((world[0], world[1], current_time))
                            if len(yolo_tracks[tracker_id]["history"]) > speed_calc_frames:
                                yolo_tracks[tracker_id]["history"].pop(0)
                            hist = yolo_tracks[tracker_id]["history"]
                            raw_speed, low_speed, high_speed = (0.0, 0.0, 0.0)
                            if len(hist) >= min(3, speed_calc_frames):
                                raw_speed, low_speed, high_speed = speed_from_history(hist, fps)
                                prev = yolo_tracks[tracker_id]["smoothed_speed"]
                                if prev is None:
                                    smoothed = raw_speed
                                else:
                                    smoothed = ema_alpha * raw_speed + (1.0 - ema_alpha) * prev
                                yolo_tracks[tracker_id]["smoothed_speed"] = smoothed
                            else:
                                smoothed = yolo_tracks[tracker_id]["smoothed_speed"] or 0.0
                            if raw_speed > max_raw_speed:
                                max_raw_speed = raw_speed
                            label = f"ID {tracker_id} {model.names[class_id]} | 原始 {raw_speed:.1f} / 平滑 {smoothed:.1f} km/h"
                            csv_records.append({
                                "Frame": frame_count, "Time(s)": round(current_time, 3),
                                "Track_ID": tracker_id, "Class": model.names[class_id],
                                "Pixel_X": round(float(cx), 1), "Pixel_Y_ground": round(float(cy_ground), 1),
                                "World_X(m)": round(world[0], 3), "World_Y(m)": round(world[1], 3),
                                "Raw_Speed(km/h)": round(raw_speed, 1),
                                "Smoothed_Speed(km/h)": round(smoothed, 1),
                                "Speed_Low(km/h)": round(low_speed, 1),
                                "Speed_High(km/h)": round(high_speed, 1),
                                "Camera_Speed_OSD(km/h)": "" if last_valid_speed is None else round(last_valid_speed, 1),
                                "Time_Source": time_source,
                            })
                            single_det = sv.Detections(xyxy=np.array([box]), tracker_id=np.array([tracker_id]), class_id=np.array([class_id]))
                            box_annotator.annotate(scene=frame, detections=single_det)
                            label_annotator.annotate(scene=frame, detections=single_det, labels=[label])
                current_osd_speed = last_valid_speed
                if "行車記錄器" in camera_type:
                    if frame_count % 3 == 0 or frame_count == 1:
                        try:
                            osd_crop = frame[int(height * 0.82):height, int(width * 0.55):width]
                            ocr_results = ocr_reader.readtext(cv2.cvtColor(cv2.resize(osd_crop, (0, 0), fx=2.0, fy=2.0), cv2.COLOR_BGR2GRAY), detail=0)
                            match = re.search(r"(\d{2,3})\s*km/h", " ".join(ocr_results), re.IGNORECASE)
                            if match and 10.0 <= float(match.group(1)) <= 150.0:
                                last_valid_speed = float(match.group(1))
                        except Exception:
                            pass
                    current_osd_speed = last_valid_speed
                osd_text = f"{current_osd_speed:.1f} km/h" if current_osd_speed is not None else "未讀取"
                cv2.rectangle(frame, (rx1, ry1), (rx2, ry2), (0, 165, 255), 2)
                cv2.rectangle(frame, (20, 15), (620, 85), (0, 0, 0), -1)
                cv2.putText(frame, f"Time: {current_time:.1f}s | Camera Speed: {osd_text}", (30, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
                cv2.putText(frame, f"Targets: {active_targets} | Max Raw Speed: {max_raw_speed:.1f} km/h", (30, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                out.write(frame)
                progress_bar.progress(min((current_time - start_time) / window_seconds, 1.0))
                status_text.text(f"分析進度: 影片時間 {current_time:.1f} 秒")
            cap.release()
            out.release()
            status_text.success("分析完成！請至標籤頁 3 查看結果與下載報告。")
            st.session_state.output_path = output_path
            st.session_state.df_result = pd.DataFrame(csv_records)
            st.session_state.params = {
                "app_version": "v2-homography",
                "original_filename": st.session_state.get("original_filename"),
                "original_sha256": st.session_state.get("file_hash"),
                "original_size_bytes": st.session_state.get("original_size"),
                "fps": fps, "width": width, "height": height,
                "total_frames": total_frames,
                "time_source": time_source,
                "camera_type": camera_type,
                "collision_time_s": collision_time,
                "time_window_s": [start_time, end_time],
                "detection_engine": detection_engine,
                "model": selected_model_name if "YOLO26" in detection_engine else "MOG2",
                "conf_threshold": conf_threshold if "YOLO26" in detection_engine else None,
                "inference_size": inference_size if "YOLO26" in detection_engine else None,
                "use_clahe": use_clahe,
                "speed_calc_frames": speed_calc_frames,
                "ema_alpha": ema_alpha,
                "roi_ratio": [roi_x1, roi_y1, roi_x2, roi_y2],
                "calibration_points_px_py_wx_m_wy_m": cal_tuples,
                "calibration_reprojection_error_m": cal_err,
                "speed_error_model": "距離 ±0.5 m、時間 ±1 幀（見 Speed_Low/High）",
                "note": "時速由透視校正後的真實地面距離 / 實際時間戳計算；未校正不計算時速。",
            }
            st.session_state.analysis_done = True

with tab3:
    st.subheader("📊 鑑識分析摘要與證據導出")
    if st.session_state.analysis_done:
        if st.session_state.params:
            st.markdown("**分析參數（可重算的完整紀錄）**")
            st.json(st.session_state.params)
            st.download_button("📥 下載分析參數 (JSON)", data=json.dumps(st.session_state.params, ensure_ascii=False, indent=2).encode("utf-8"),
                               file_name="analysis_params.json", mime="application/json")
        if st.session_state.output_path and os.path.exists(st.session_state.output_path):
            st.video(st.session_state.output_path)
            with open(st.session_state.output_path, "rb") as video_file:
                st.download_button("📥 下載黃金 6 秒鑑識影片 (MP4)", data=video_file.read(), file_name="collision_forensic.mp4", mime="video/mp4")
        if st.session_state.df_result is not None and not st.session_state.df_result.empty:
            st.subheader("📋 結構化數據偵測紀錄（每台車、每幀一筆）")
            st.dataframe(st.session_state.df_result, use_container_width=True)
            st.download_button("📊 下載分析數據 (CSV)", data=st.session_state.df_result.to_csv(index=False).encode("utf-8"), file_name="collision_data.csv", mime="text/csv")
            st.caption("判讀提醒：請以 Raw_Speed 為主，Smoothed_Speed 僅供參考；Speed_Low / Speed_High 為簡易誤差界，不是統計信賴區間。")

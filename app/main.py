from datetime import datetime, timedelta
from pathlib import Path

import av
import cv2
import numpy as np

VIDEO_PATH = Path(
    "app/video/R4_IN_SISTEM_PARKIR_20260620004317_20260620010314_2770947.mp4"
)


def open_video_container(video_path):
    if not video_path.exists():
        raise FileNotFoundError(f"Video tidak ditemukan: {video_path}")
    container = av.open(str(video_path))
    return container


container = open_video_container(VIDEO_PATH)
video_stream = container.streams.video[0]


def extract_video_metadata(container, video_stream):
    metadata = {
        "width": video_stream.codec_context.width,
        "height": video_stream.codec_context.height,
        "fps": float(video_stream.average_rate),
        "time_base": video_stream.time_base,
        "duration_sec": (
            float(video_stream.duration * video_stream.time_base)
            if video_stream.duration
            else None
        ),
        "codec_name": video_stream.codec_context.name,
        "total_frame_estimate": (
            float(video_stream.average_rate)
            * float(video_stream.duration * video_stream.time_base)
            if video_stream.duration
            else None
        ),
        # "total_frame_estimate":video_stream.frames  ,
    }
    return metadata


metadata = extract_video_metadata(container, video_stream)
print(metadata)


def parse_start_datetime_from_filename(filename):
    parts = filename.stem.split("_")
    start_str = parts[4]
    return datetime.strptime(start_str, "%Y%m%d%H%M%S")


video_start_datetime = parse_start_datetime_from_filename(VIDEO_PATH)
print(video_start_datetime)


def sample_frames(container, video_stream, sample_interval_sec):
    frame_interval = int(round(video_stream.average_rate * sample_interval_sec))
    frame_counter = 0

    for frame in container.decode(video_stream):
        if frame_counter % frame_interval == 0:
            timestamp_sec = float(frame.pts * video_stream.time_base)
            yield frame, timestamp_sec
        frame_counter += 1


# for frame, ts in   sample_frames(container, video_stream,0.5 ):
#     img=frame.to_ndarray(format="bgr24")


def create_roi_mask(frame_shape, roi_polygon):
    """
    frame_shape: (height, width) dari frame yang SUDAH di-resize
    roi_polygon: list titik [(x1,y1), (x2,y2), ...] dalam koordinat frame resize
    """
    mask = np.zeros(frame_shape[:2], dtype=np.uint8)
    points = np.array([roi_polygon], dtype=np.int32)
    cv2.fillPoly(mask, points, 255)
    return mask


def apply_roi_mask(frame_bgr, roi_mask):
    return cv2.bitwise_and(frame_bgr, frame_bgr, mask=roi_mask)


# config: ANPR__ROI__GATE_POLYGON
# contoh: [[100, 200], [500, 200], [520, 480], [80, 480]]


def create_background_subtractor(history=500, var_threshold=16, detect_shadows=True):
    subtractor = cv2.createBackgroundSubtractorMOG2(
        history=history,
        varThreshold=var_threshold,
        detectShadows=detect_shadows,
    )
    return subtractor


bg_subtractor = create_background_subtractor(
    history=500,  # ANPR__MOG2__HISTORY
    var_threshold=16,  # ANPR__MOG2__VAR_THRESHOLD
    detect_shadows=True,  # ANPR__MOG2__DETECT_SHADOWS
)


def get_foreground_mask(bg_subtractor, frame_bgr, roi_mask):
    fg_mask = bg_subtractor.apply(frame_bgr)

    # Buang shadow (nilai 127), hanya ambil foreground murni (255)
    _, fg_mask_clean = cv2.threshold(fg_mask, 200, 255, cv2.THRESH_BINARY)

    # Terapkan ROI supaya motion di luar jalur diabaikan
    fg_mask_roi = cv2.bitwise_and(fg_mask_clean, fg_mask_clean, mask=roi_mask)

    return fg_mask_roi


def clean_foreground_mask(fg_mask, kernel_size=5, iterations=2):
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))

    # Opening: hilangkan noise kecil
    opened = cv2.morphologyEx(fg_mask, cv2.MORPH_OPEN, kernel, iterations=1)

    # Closing: sambung lubang di dalam objek kendaraan
    closed = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, kernel, iterations=iterations)

    return closed


def resize_frame(frame_bgr, target_width):
    h, w = frame_bgr.shape[:2]
    scale = target_width / w
    new_w = target_width
    new_h = int(h * scale)
    resized = cv2.resize(frame_bgr, (new_w, new_h), interpolation=cv2.INTER_AREA)
    return resized, scale


# Alur Lengkap Sampai Tahap Ini
def process_video_motion_stage(video_path, roi_polygon, target_width=960):
    container = open_video_container(video_path)
    video_stream = container.streams.video[0]
    metadata = extract_video_metadata(container, video_stream)
    video_start_datetime = parse_start_datetime_from_filename(video_path)

    bg_subtractor = create_background_subtractor()
    roi_mask = None  # dibuat setelah tahu ukuran frame hasil resize

    for frame, ts_sec in sample_frames(
        container, video_stream, sample_interval_sec=0.5
    ):
        img = frame.to_ndarray(format="bgr24")
        resized_frame, scale_factor = resize_frame(img, target_width)

        if roi_mask is None:
            roi_mask = create_roi_mask(resized_frame.shape, roi_polygon)

        fg_mask = get_foreground_mask(bg_subtractor, resized_frame, roi_mask)
        fg_mask_clean = clean_foreground_mask(fg_mask)

        frame_datetime = video_start_datetime + timedelta(seconds=ts_sec)

        yield {
            "frame": resized_frame,
            "original_frame": img,
            "scale_factor": scale_factor,
            "fg_mask": fg_mask_clean,
            "timestamp_sec": ts_sec,
            "frame_datetime": frame_datetime,
        }

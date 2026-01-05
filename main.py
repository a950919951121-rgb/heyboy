import os
import tempfile
from pathlib import Path

import streamlit as st
from faster_whisper import WhisperModel
import ffmpeg


# -----------------------------
# Subtitle helpers
# -----------------------------
def format_srt_time(seconds: float) -> str:
    ms = int(round((seconds - int(seconds)) * 1000))
    s = int(seconds) % 60
    m = (int(seconds) // 60) % 60
    h = int(seconds) // 3600
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def to_srt(segments) -> str:
    out = []
    for i, seg in enumerate(segments, 1):
        out.append(
            f"{i}\n{format_srt_time(seg['start'])} --> {format_srt_time(seg['end'])}\n{seg['text'].strip()}\n"
        )
    return "\n".join(out).strip() + "\n"


def format_vtt_time(seconds: float) -> str:
    ms = int(round((seconds - int(seconds)) * 1000))
    s = int(seconds) % 60
    m = (int(seconds) // 60) % 60
    h = int(seconds) // 3600
    return f"{h:02d}:{m:02d}:{s:02d}.{ms:03d}"


def to_vtt(segments) -> str:
    out = ["WEBVTT\n"]
    for seg in segments:
        out.append(
            f"{format_vtt_time(seg['start'])} --> {format_vtt_time(seg['end'])}\n{seg['text'].strip()}\n"
        )
    return "\n".join(out).strip() + "\n"


# -----------------------------
# Audio duration (seconds)
# -----------------------------
def get_duration_seconds(file_path: str) -> float:
    """
    Uses ffmpeg probe to get audio duration.
    Requires ffmpeg accessible in PATH.
    """
    meta = ffmpeg.probe(file_path)
    dur = meta.get("format", {}).get("duration", None)
    if dur is not None:
        return float(dur)

    best = 0.0
    for s in meta.get("streams", []):
        d = s.get("duration")
        if d is not None:
            best = max(best, float(d))
    return float(best)


# -----------------------------
# Cached model loader
# -----------------------------
@st.cache_resource
def load_model(model_size: str, device: str, compute_type: str):
    return WhisperModel(model_size, device=device, compute_type=compute_type)


# -----------------------------
# UI
# -----------------------------
st.set_page_config(page_title="MP3 → 文字", page_icon="🎧", layout="centered")
st.title("🎧 MP3 → 文字")


with st.sidebar:
    st.header("設定")

    model_size = st.selectbox(
        "模型",
        ["tiny", "base", "small", "medium", "large-v2", "large-v3"],
        index=3
    )

    device = st.selectbox(
        "運算裝置",
        ["cuda", "cpu"],
        index=0,
        help="如果 cuda 跑不起來就切 cpu（一定可跑，只是慢）。"
    )

    # Auto compute_type (avoid int8_float16 incompatibility)
    compute_type = "float16" if device == "cuda" else "int8"
    st.caption(f"compute_type（自動）：**{compute_type}**")

    language = st.selectbox("語言（可選）", ["自動偵測", "zh", "en", "ja", "ko"], index=0)
    vad_filter = st.checkbox("VAD 去除靜音（推薦）", value=True)

    output_formats = st.multiselect("輸出格式", ["TXT", "SRT", "VTT"], default=["TXT", "SRT"])

uploaded = st.file_uploader("上傳 MP3 / WAV / M4A", type=["mp3", "wav", "m4a", "mp4", "aac"])
run = st.button("開始轉錄", type="primary", disabled=(uploaded is None))

if run and uploaded is not None:
    suffix = Path(uploaded.name).suffix.lower() or ".mp3"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(uploaded.read())
        tmp_path = tmp.name

    try:
        status = st.status("準備中…", expanded=True)
        status.write("1) 讀取音檔資訊…")

        total_sec = None
        try:
            total_sec = get_duration_seconds(tmp_path)
            status.write(f"音檔長度：約 {total_sec:.1f} 秒")
        except Exception as e:
            status.write(f"（無法取得音檔長度，進度條會用估算）原因：{e}")

        progress = st.progress(0)
        progress_text = st.empty()

        status.write("2) 載入模型…（第一次會比較久）")
        model = load_model(model_size, device=device, compute_type=compute_type)

        status.write("3) 開始轉錄…")
        fw_language = None if language == "自動偵測" else language

        segments_iter, info = model.transcribe(
            tmp_path,
            language=fw_language,
            vad_filter=vad_filter
        )

        segments = []
        full_text_parts = []
        last_end = 0.0

        for seg in segments_iter:
            segments.append({"start": float(seg.start), "end": float(seg.end), "text": seg.text})
            full_text_parts.append(seg.text)

            last_end = max(last_end, float(seg.end))

            # Progress update
            if total_sec and total_sec > 0:
                pct = min(0.99, last_end / total_sec)  # keep <1 until finalize
                progress.progress(int(pct * 100))
                progress_text.write(f"進度：{last_end:.1f} / {total_sec:.1f} 秒")
            else:
                progress_text.write(f"已處理到：{last_end:.1f} 秒（估算）")

        text = "".join(full_text_parts).strip()

        progress.progress(100)
        progress_text.write("完成 ✅")
        status.update(label="轉錄完成", state="complete", expanded=False)

        st.subheader("轉錄結果")
        st.text_area("文字", value=text, height=260)

        base = Path(uploaded.name).stem
        st.subheader("下載")
        cols = st.columns(3)

        if "TXT" in output_formats:
            cols[0].download_button(
                "⬇️ 下載 TXT",
                data=(text + "\n").encode("utf-8"),
                file_name=f"{base}.txt",
                mime="text/plain; charset=utf-8"
            )

        if "SRT" in output_formats:
            srt = to_srt(segments)
            cols[1].download_button(
                "⬇️ 下載 SRT",
                data=srt.encode("utf-8"),
                file_name=f"{base}.srt",
                mime="text/plain; charset=utf-8"
            )

        if "VTT" in output_formats:
            vtt = to_vtt(segments)
            cols[2].download_button(
                "⬇️ 下載 VTT",
                data=vtt.encode("utf-8"),
                file_name=f"{base}.vtt",
                mime="text/vtt; charset=utf-8"
            )

    except Exception as e:
        st.error(f"轉錄失敗：{e}")
    finally:
        try:
            os.remove(tmp_path)
        except Exception:
            pass
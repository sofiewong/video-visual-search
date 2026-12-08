"""
Streamlit GUI with four pages, picked in the sidebar: Home, Search, Add videos (upload and index), and
Library (indexed videos in a grid, a large player, and delete).

Run with:
    streamlit run app.py
"""

from __future__ import annotations

import html
import json
import math
import mimetypes
import re
from pathlib import Path

import streamlit as st

from src import database
from src.index_builder import (
    build_index,
    detect_indexed_videos,
    load_unindexed_records,
    remove_deleted_videos,
    remove_videos,
)
from src.search import OBJECT_SEARCH_MIN_CONFIDENCE, search_objects, search_query
from src.video_processor import (
    SUPPORTED_EXTENSIONS,
    VideoProcessingError,
    make_video_id,
    process_video,
)

# Same folders as the command line (python -m src.main)
VIDEOS_DIR = Path("data/videos")
FRAMES_DIR = Path("data/processed/frames")
INDEX_DIR = Path("data/index")
SAMPLE_INTERVAL_SEC = 2.0
# Sidebar width in pixels, and its colours (for the dark theme)
SIDEBAR_WIDTH = 240
# Width of the icon strip left when the sidebar is collapsed
SIDEBAR_COLLAPSED_WIDTH = 64
SIDEBAR_BACKGROUND = "#121110"                # slightly darker than the page
SIDEBAR_LINE = "rgba(250, 250, 250, 0.12)"   # thin line between sidebar and page
SIDEBAR_HOVER = "rgba(250, 250, 250, 0.06)"
SIDEBAR_SELECTED = "rgba(250, 250, 250, 0.10)"
# Background of the counts on the Home page
METRIC_BACKGROUND = "rgba(250, 250, 250, 0.05)"
# Stained-glass tints of the three count boxes (left to right)
GLASS_TINTS = ["rgba(90, 140, 230, 0.22)", "rgba(160, 110, 220, 0.22)", "rgba(60, 180, 170, 0.22)"]
# Background of the search box on the Search page
SEARCH_BOX_BACKGROUND = "rgba(250, 250, 250, 0.04)"
# Shadow under the count boxes and the Start Searching button
HOME_SHADOW = "0 4px 14px rgba(0, 0, 0, 0.55)"
# Text size on the Search and Add videos pages, in pixels
PAGE_FONT_SIZE = 17
# Width of the pop-up video player in pixels ("large" is up to 1280)
PLAYER_DIALOG_WIDTH = 1000
# Height of the video in the search result pop-up, in pixels
DIALOG_PLAYER_HEIGHT = 480
# Space above the content of every page
PAGE_TOP_PADDING = "6.5rem"
# Height of everything on the Home page except the thumbnails, in pixels: the
# thumbnails get the rest of the window height so the page fits without scrolling
HOME_FIXED_HEIGHT = 485
# Layouts the search results can be toggled between. fixed_height is the
# height of everything on the page except the thumbnails, in pixels: the
# thumbnails share the rest so the page fits without scrolling.
SEARCH_LAYOUTS = {
    "1x3": {"label": ":material/view_week:", "rows": 1, "columns": 3, "fixed_height": 524},
    "2x4": {"label": ":material/grid_view:", "rows": 2, "columns": 4, "fixed_height": 625},
}
DEFAULT_SEARCH_LAYOUT = "1x3"
# The two ways to search, picked with the toggle next to the Search title:
# a sentence (CLIP, with a small YOLO boost) or YOLO objects alone (no prompt)
SEARCH_MODES = {"sentence": ":material/notes: Sentence", "objects": ":material/sell: Objects"}
# The most videos a search returns
SEARCH_MAX_RESULTS = 1000
# Videos per page in the Library, and per row (Home and Search use GRID_COLUMNS)
LIBRARY_PER_PAGE = 8
LIBRARY_COLUMNS = 4
# Height of everything on the Library page except the two rows of thumbnails,
# in pixels: the thumbnails share the rest so the page fits without scrolling
LIBRARY_FIXED_HEIGHT = 482
# Videos per row in the Library grid
GRID_COLUMNS = 3


# --- models ---------------------------------------------------------------------------

@st.cache_resource(show_spinner=False)
def clip_loading():
    """
    Start loading CLIP in a background thread, once per app process, so the page
    opens at once and the first search does not wait ~10 s for the model.
    Returns a Future that holds the encoder when loading finishes.
    """
    from concurrent.futures import ThreadPoolExecutor

    def load():
        from src.clip_encoder import CLIPEncoder

        return CLIPEncoder()

    executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="clip-loader")
    future = executor.submit(load)
    executor.shutdown(wait=False)  # the thread exits once the model is loaded
    return future


def get_encoder():
    """CLIP model, loaded once and shared by indexing and search."""
    future = clip_loading()
    try:
        if future.done():
            return future.result()
        with st.spinner("Loading CLIP..."):
            return future.result()
    except Exception:
        clip_loading.clear()  # let the next call try again instead of keeping the failure
        raise


@st.cache_resource(show_spinner="Loading YOLO...")
def get_detector():
    """YOLO model, loaded once."""
    from src.object_detector import YOLODetector

    return YOLODetector()


# --- helpers --------------------------------------------------------------------------

def indexed_videos() -> dict[str, Path]:
    """Source path of every indexed video, by video id, sorted by file name."""
    database.initialize_database()
    videos = {
        video_id: Path(path)
        for video_id, path in database.get_video_paths().items()
        if path and database.is_video_indexed(video_id)
    }
    return dict(sorted(videos.items(), key=lambda item: item[1].name.lower()))


def delete_videos(video_ids: list[str]) -> None:
    """Remove videos from the index and delete their files from VIDEOS_DIR."""
    removed = remove_videos(video_ids, INDEX_DIR)
    uploads_dir = VIDEOS_DIR.resolve()
    for path in map(Path, removed):
        #only delete files in the video folder, never elsewhere on disk
        if path.resolve().parent == uploads_dir:
            path.unlink(missing_ok=True)
    #results may point at the removed videos
    st.session_state.pop("results", None)


def index_uploads(uploads) -> None:
    """Save the uploaded files, extract their frames, and add them to the index."""
    VIDEOS_DIR.mkdir(parents=True, exist_ok=True)
    FRAMES_DIR.mkdir(parents=True, exist_ok=True)
    database.initialize_database()

    with st.status("Indexing...", expanded=True) as status:
        extracted = 0
        for upload in uploads:
            path = (VIDEOS_DIR / upload.name).resolve()
            if database.is_video_indexed(make_video_id(path)):
                st.write(f"{upload.name}: already indexed, skipped")
                continue
            path.write_bytes(upload.getbuffer())
            st.write(f"{upload.name}: extracting frames...")
            try:
                video, records = process_video(path, FRAMES_DIR, SAMPLE_INTERVAL_SEC)
            except VideoProcessingError as exc:
                st.write(f"{upload.name}: failed ({exc})")
                continue
            database.replace_video_metadata(video.video_id, records)
            extracted += 1

        if extracted:
            st.write("Encoding frames with CLIP and detecting objects with YOLO...")
            remove_deleted_videos(INDEX_DIR)
            detect_indexed_videos(detector=get_detector())
            count = build_index(
                records=load_unindexed_records(),
                index_dir=INDEX_DIR,
                frames_dir=FRAMES_DIR,
                encoder=get_encoder(),
                detector=get_detector(),
            )
            status.update(label=f"Indexed {extracted} video(s), {count} frames", state="complete")
        else:
            status.update(label="Nothing new to index", state="complete")


@st.cache_data(show_spinner=False)
def thumbnail(path: str, modified: float):
    """
    A frame from 10% into the video, as RGB, or None if it cannot be read.
    modified (the file's modification time) makes the cache refresh when the file changes.
    """
    import cv2

    capture = cv2.VideoCapture(path)
    try:
        frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        capture.set(cv2.CAP_PROP_POS_FRAMES, frames // 10)
        ok, frame = capture.read()
    finally:
        capture.release()
    return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB) if ok else None


@st.cache_data(show_spinner=False)
def thumbnail_url(path: str, modified: float, width: int = 480) -> str | None:
    """The thumbnail as a small JPEG data URL, for use as a CSS background."""
    import base64
    import cv2

    image = thumbnail(path, modified)
    if image is None:
        return None
    height = round(image.shape[0] * width / image.shape[1])
    small = cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)
    ok, jpeg = cv2.imencode(".jpg", cv2.cvtColor(small, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 80])
    return "data:image/jpeg;base64," + base64.b64encode(jpeg.tobytes()).decode() if ok else None


@st.dialog("Video", width=PLAYER_DIALOG_WIDTH)
def play_video(path: Path) -> None:
    """Pop-up window with a large player for one video."""
    st.subheader(path.name)
    st.video(str(path), autoplay=True)


@st.dialog("Delete video")
def confirm_delete(video_id: str, path: Path) -> None:
    """Pop-up window asking before a video is deleted."""
    st.write(f"Delete **{path.name}**?")
    st.caption("Deleted videos cannot be restored")
    left, right = st.columns(2)
    if left.button("Delete", type="primary", width="stretch"):
        delete_videos([video_id])
        st.rerun()
    if right.button("Cancel", width="stretch"):
        st.rerun()


PLAYER_HEIGHT = 360
# Colour of matched clips on the time bar (same as primaryColor in .streamlit/config.toml)
HIGHLIGHT_COLOR = "#dee2e3"
# Text on top of that colour (buttons and Next clip on hover): dark grey, since the colour is light
TEXT_ON_HIGHLIGHT = "#3a3d42"

PLAYER_HTML = """
<style>
  body { margin: 0; font-family: sans-serif; color: #fafafa; }
  .player { max-width: __MAX_WIDTH__; }
  video { width: 100%; height: __HEIGHT__px; background: #000; display: block; cursor: pointer; }
  .controls { display: flex; align-items: center; gap: 10px; padding: 8px 0; }
  button { background: none; border: none; color: #fafafa; font-size: 18px; cursor: pointer; padding: 0 4px; }
  .bar { position: relative; flex: 1; height: 10px; background: #3a3d45; border-radius: 5px; cursor: pointer; }
  .clip { position: absolute; top: 0; height: 100%; background: __COLOR__; border-radius: 5px; }
  .head { position: absolute; top: -3px; width: 4px; height: 16px; margin-left: -2px;
          background: #fafafa; border-radius: 2px; pointer-events: none;
          box-shadow: 0 0 0 2px #0e1117; }
  .time { font-size: 13px; min-width: 90px; text-align: right; }
  .screen { position: relative; }
  .next { position: absolute; right: 10px; bottom: 10px; font-size: 13px; padding: 6px 12px;
          background: rgba(0, 0, 0, 0.6); border: 1px solid __COLOR__; border-radius: 6px; }
  .next:hover { background: __COLOR__; color: __TEXT_ON_COLOR__; }
</style>
<div class="player">
  <div class="screen">
    <video id="video" src="__URL__" preload="metadata"></video>
    <button class="next" id="next" title="Jump to the next matched clip">Next Clip &#9197;</button>
  </div>
  <div class="controls">
    <button id="play" title="Play / pause">&#9654;</button>
    <div class="bar" id="bar"><div class="head" id="head"></div></div>
    <span class="time" id="time">0:00 / 0:00</span>
    <button id="mute" title="Mute / unmute">&#128266;</button>
    <button id="full" title="Full screen">&#x26F6;</button>
  </div>
</div>
<script>
  const clips = __CLIPS__;
  const video = document.getElementById("video");
  const bar = document.getElementById("bar");
  const head = document.getElementById("head");
  const play = document.getElementById("play");
  const time = document.getElementById("time");
  const fmt = s => `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, "0")}`;

  // one highlighted block on the time bar per matched clip; clicking it jumps to the clip
  video.addEventListener("loadedmetadata", () => {
    for (const clip of clips) {
      const block = document.createElement("div");
      block.className = "clip";
      block.style.left = `${100 * clip.start / video.duration}%`;
      block.style.width = `${Math.max(0.5, 100 * (clip.end - clip.start) / video.duration)}%`;
      block.title = `${fmt(clip.start)} - ${fmt(clip.end)}  (score ${clip.score.toFixed(3)})`;
      block.addEventListener("click", event => {
        event.stopPropagation();
        video.currentTime = clip.start;
      });
      bar.insertBefore(block, head);
    }
    // start at the first clip
    video.currentTime = clips[0].start;
  });

  // next clip after the current time, back to the first after the last one
  document.getElementById("next").addEventListener("click", () => {
    const next = clips.find(clip => clip.start > video.currentTime + 0.5) || clips[0];
    video.currentTime = next.start;
  });

  // clicking anywhere else on the bar seeks there
  bar.addEventListener("click", event => {
    const box = bar.getBoundingClientRect();
    video.currentTime = video.duration * (event.clientX - box.left) / box.width;
  });

  const toggle = () => (video.paused ? video.play() : video.pause());
  play.addEventListener("click", toggle);
  video.addEventListener("click", toggle);
  video.addEventListener("play", () => (play.innerHTML = "&#10074;&#10074;"));
  video.addEventListener("pause", () => (play.innerHTML = "&#9654;"));
  video.addEventListener("timeupdate", () => {
    head.style.left = `${100 * video.currentTime / video.duration}%`;
    time.textContent = `${fmt(video.currentTime)} / ${fmt(video.duration)}`;
  });
  // mute toggle; the icon follows the video's own muted state
  const mute = document.getElementById("mute");
  mute.addEventListener("click", () => (video.muted = !video.muted));
  video.addEventListener("volumechange", () => {
    mute.innerHTML = video.muted ? "&#128263;" : "&#128266;";
  });
  // full screen, when the browser allows it inside the app's frame
  const full = document.getElementById("full");
  if (document.fullscreenEnabled) full.addEventListener("click", () => video.requestFullscreen());
  else full.style.display = "none";
</script>
"""


def media_url(path: Path, key: str) -> str | None:
    """
    URL the browser can stream a local video from, served by Streamlit the
    same way st.video serves files. None outside a running app (e.g. tests).
    """
    from streamlit import runtime

    if not runtime.exists():
        return None
    mimetype = mimetypes.guess_type(path.name)[0] or "video/mp4"
    return runtime.get_instance().media_file_mgr.add(str(path), mimetype, key)


def clip_player(path: Path, clips: list[dict], key: str,
                height: int = PLAYER_HEIGHT, max_width: str = "720px") -> None:
    """Video player whose time bar highlights the matched clips."""
    url = media_url(path, key)
    if url is None:
        st.video(str(path))
        return
    #in time order, for the first clip and the next-clip button
    data = [{"start": c["start_sec"], "end": c["end_sec"], "score": c["score"]}
            for c in sorted(clips, key=lambda c: c["start_sec"])]
    html = (PLAYER_HTML
            .replace("__HEIGHT__", str(height))
            .replace("__MAX_WIDTH__", max_width)
            .replace("__COLOR__", HIGHLIGHT_COLOR)
            .replace("__TEXT_ON_COLOR__", TEXT_ON_HIGHLIGHT)
            .replace("__URL__", url)
            .replace("__CLIPS__", json.dumps(data)))
    st.iframe(html, height=height + 50)


@st.dialog("Video", width=PLAYER_DIALOG_WIDTH)
def play_clips(path: Path, clips: list[dict]) -> None:
    """Pop-up window with a large player whose time bar highlights the matched clips."""
    st.subheader(path.name)
    clip_player(path, clips, key="search_dialog_player", height=DIALOG_PLAYER_HEIGHT, max_width="100%")


def clip_time(clip: dict) -> str:
    """A clip's start and end as m:ss - m:ss."""
    def fmt(t: float) -> str:
        return f"{int(t) // 60}:{int(t) % 60:02d}"
    return f"{fmt(clip['start_sec'])} - {fmt(clip['end_sec'])}"


def clip_bar_html(clips: list[dict]) -> str:
    """A thin time bar for a card, with the matched clips highlighted (hover for times)."""
    duration = max(float(clips[0].get("duration_sec") or 0), max(c["end_sec"] for c in clips))
    blocks = ""
    if duration > 0:
        for c in clips:
            left = 100 * c["start_sec"] / duration
            width = max(1.0, 100 * (c["end_sec"] - c["start_sec"]) / duration)
            blocks += (f'<div class="clip" title="{clip_time(c)}" '
                       f'style="left: {left:.2f}%; width: {width:.2f}%"></div>')
    return f'<div class="clip-bar">{blocks}</div>'


def thumb_key(video_id: str) -> str:
    """Widget key of a video's thumbnail button (CSS class st-key-<key>)."""
    return "thumb_" + re.sub(r"[^A-Za-z0-9_-]", "_", video_id)


def video_card(video_id: str, path: Path, caption: str, deletable: bool = True,
               clips: list[dict] | None = None) -> None:
    """
    A bordered card: name (with an x to delete), a thumbnail that opens the
    video in a pop-up when clicked, and a caption. With clips (search
    results), a time bar under the thumbnail highlights them, and the pop-up
    player highlights them too.
    """
    with st.container(border=True):
        #top row: file name, and an x button at the right to delete the video
        name, close = st.columns([5, 1], vertical_alignment="center")
        #one line; a long name ends in "..." and shows in full on hover
        name.markdown(f'<div class="card-name" title="{html.escape(path.name)}">{html.escape(path.name)}</div>',
                      unsafe_allow_html=True)
        if deletable and close.container(horizontal_alignment="right").button(
                "✕", key=f"delete_{video_id}", type="tertiary", help="Delete from the index"):
            confirm_delete(video_id, path)
        # the thumbnail is a button: the frame is its background (set in
        # video_grid) and a play icon sits on top (the .st-key-thumb_ page CSS)
        if not path.is_file():
            st.warning("Video file not found")
        elif st.button("Play", key=thumb_key(video_id), icon=":material/play_arrow:", type="tertiary",
                       width="stretch", help=f"Play {path.name}"):
            if clips:
                play_clips(path, clips)
            else:
                play_video(path)
        if clips:
            st.markdown(clip_bar_html(clips), unsafe_allow_html=True)
        st.caption(caption)


def video_grid(videos: dict[str, Path], captions: dict[str, str], deletable: bool = True,
               clips: dict[str, list[dict]] | None = None, columns: int = GRID_COLUMNS) -> None:
    """Cards in rows of `columns`. clips: matched clips per video, for search results."""
    #each thumbnail button's background image, in one style block
    rules = []
    for video_id, path in videos.items():
        url = thumbnail_url(str(path), path.stat().st_mtime) if path.is_file() else None
        if url:
            rules.append(f".st-key-{thumb_key(video_id)} button {{ background-image: url({url}); }}")
    st.markdown(f"<style>{''.join(rules)}</style>", unsafe_allow_html=True)

    items = list(videos.items())
    for row in range(0, len(items), columns):
        for column, (video_id, path) in zip(st.columns(columns), items[row:row + columns]):
            with column:
                video_card(video_id, path, captions.get(video_id, ""), deletable,
                           (clips or {}).get(video_id))


def current_page(state_key: str, total: int, per_page: int) -> tuple[int, int]:
    """
    The page number kept in session_state[state_key], kept in range (for
    example after videos are deleted), and the number of pages.
    """
    pages = max(1, math.ceil(total / per_page))
    current = min(max(st.session_state.get(state_key, 1), 1), pages)
    st.session_state[state_key] = current
    return current, pages


def page_nav(state_key: str, current: int, pages: int) -> None:
    """Previous arrow, page number, next arrow, centred; hidden when there is one page."""
    if pages <= 1:
        return
    nav = st.container(horizontal=True, horizontal_alignment="center", vertical_alignment="center")
    if nav.button("", key=f"{state_key}_prev", icon=":material/chevron_left:", type="tertiary",
                  disabled=current == 1, help="Previous page"):
        st.session_state[state_key] = current - 1
        st.rerun()
    nav.markdown(f"Page **{current}** of {pages}", width="content")
    if nav.button("", key=f"{state_key}_next", icon=":material/chevron_right:", type="tertiary",
                  disabled=current == pages, help="Next page"):
        st.session_state[state_key] = current + 1
        st.rerun()


def keep_first_result_visible() -> None:
    """After the results layout changes, show the page with the first video that was on screen."""
    first = (st.session_state.get("search_page", 1) - 1) * st.session_state.get("search_per_page", 1)
    layout = SEARCH_LAYOUTS[st.session_state.search_layout]
    st.session_state.search_page = first // (layout["rows"] * layout["columns"]) + 1


def fit_rows(fixed_height: int, rows: int) -> None:
    """
    CSS so a page with `rows` rows of cards fits in the window: less bottom
    padding and smaller gaps, and the thumbnails share the height left after
    fixed_height (everything else on the page, in pixels).
    """
    st.markdown(f"""<style>
      [data-testid="stMainBlockContainer"] {{ padding-bottom: 0.5rem; }}
      [data-testid="stMain"] [data-testid="stVerticalBlock"] {{ gap: 0.75rem; }}
      [class*="st-key-thumb_"] button {{
        aspect-ratio: auto; height: clamp(56px, calc((100vh - {fixed_height}px) / {rows}), 220px);
      }}
    </style>""", unsafe_allow_html=True)


# --- page -----------------------------------------------------------------------------

st.set_page_config(page_title="Video Visual Search", layout="wide")

# start loading CLIP now, in the background, so it is ready by the first search
clip_loading()

# Primary buttons use primaryColor as their background, and Streamlit has no
# setting for their text colour, so make it bold dark grey to show on the light colour
st.markdown(f"""<style>
  [data-testid^="stBaseButton-primary"],
  [data-testid^="stBaseButton-primary"] * {{ color: {TEXT_ON_HIGHLIGHT} !important; font-weight: 700; }}
  /* chosen objects in the Objects search multiselect also take primaryColor:
     dark grey with white text instead, so they are readable */
  [data-testid="stMultiSelectTagsContainer"] [data-tag] {{ background-color: #3d3d3d !important; }}
  [data-testid="stMultiSelectTagsContainer"] [data-tag],
  [data-testid="stMultiSelectTagsContainer"] [data-tag] * {{ color: #fafafa !important; }}
  /* blocks that only hold CSS (like this one) take no space, so they don't
     add gaps that push the page down by different amounts on each page */
  [data-testid="stMain"] [data-testid="stElementContainer"]:has(style):not(:has(p, h1, h2, h3, img, button, .clip-bar)) {{
    display: none;
  }}
  /* space above every page's content (Streamlit's default is 6rem) */
  [data-testid="stMainBlockContainer"] {{ padding-top: {PAGE_TOP_PADDING}; }}
  /* page titles start right at the top padding on every page */
  [data-testid="stMain"] h1 {{ padding-top: 0; }}
  /* no border on a disabled button, e.g. Index before any video is chosen */
  [data-testid^="stBaseButton-primary"]:disabled {{ border-color: transparent !important; }}
</style>""", unsafe_allow_html=True)

# Sidebar: app name, then sections of page links with icons. The current
# page's link gets a soft rounded highlight.
SIDEBAR_SECTIONS = {
    "Discover": [("Home", ":material/home:"), ("Search", ":material/search:")],
    "Videos": [("Add videos", ":material/upload:"), ("Library", ":material/video_library:")],
}
page = st.session_state.setdefault("page", "Home")


def go_to(name: str) -> None:
    """Switch to another page."""
    st.session_state.page = name
    st.rerun()


def nav_key(name: str) -> str:
    return "nav_" + name.lower().replace(" ", "_")


st.markdown(f"""<style>
  /* the Home page's Start Searching button: theme colour (it is a primary
     button), made bigger, with a shadow */
  .st-key-start_searching button {{
    box-shadow: {HOME_SHADOW}; padding: 12px 28px; border-radius: 10px;
  }}
  [data-testid="stMain"] .st-key-start_searching button p,
  [data-testid="stMain"] .st-key-start_searching button [data-testid="stIconMaterial"] {{ font-size: 20px; }}
  /* video thumbnails: the frame fills the button, with a round play icon in the middle */
  [class*="st-key-thumb_"] button {{
    width: 100%; aspect-ratio: 16 / 9; padding: 0; border: none; border-radius: 8px;
    background-size: cover; background-position: center; background-color: #000;
  }}
  [class*="st-key-thumb_"] button p {{ display: none; }}
  [class*="st-key-thumb_"] button [data-testid="stIconMaterial"] {{
    width: 56px !important; height: 56px !important; min-width: 56px; flex-shrink: 0;
    border-radius: 50%; font-size: 36px;
    display: flex; align-items: center; justify-content: center;
    background: rgba(0, 0, 0, 0.55); color: #ffffff; transition: transform 0.15s, background 0.15s;
  }}
  [class*="st-key-thumb_"] button:hover [data-testid="stIconMaterial"] {{
    background: {HIGHLIGHT_COLOR}; color: {TEXT_ON_HIGHLIGHT}; transform: scale(1.1);
  }}
  /* video name on a card: one line, cut off with "..." when too long */
  .card-name {{ font-weight: 600; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }}
  /* time bar under a search result's thumbnail: matched clips highlighted */
  .clip-bar {{ position: relative; height: 8px; margin: 2px 0 4px; border-radius: 4px; background: #3a3d45; }}
  .clip-bar .clip {{ position: absolute; top: 0; height: 100%; border-radius: 4px; background: {HIGHLIGHT_COLOR}; }}
  /* the Home page counts: slightly lighter than the page */
  [data-testid="stMetric"] {{ background-color: {METRIC_BACKGROUND}; box-shadow: {HOME_SHADOW}; }}
  /* stained glass: each count box is a pane of tinted, frosted glass with a
     light edge and a highlight along its top */
  [data-testid="stMetric"] {{
    position: relative; overflow: hidden;
    backdrop-filter: blur(14px) saturate(150%);
    border: 1px solid rgba(255, 255, 255, 0.16) !important;
    box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.18), {HOME_SHADOW};
  }}
  [data-testid="stMetric"]::before {{
    content: ""; position: absolute; inset: 0; pointer-events: none;
    background: radial-gradient(120% 90% at 0% 0%, rgba(255, 255, 255, 0.10), transparent 55%);
  }}
  [data-testid="stColumn"]:nth-child(1) [data-testid="stMetric"] {{
    background: linear-gradient(135deg, {GLASS_TINTS[0]}, rgba(255, 255, 255, 0.02));
  }}
  [data-testid="stColumn"]:nth-child(2) [data-testid="stMetric"] {{
    background: linear-gradient(135deg, {GLASS_TINTS[1]}, rgba(255, 255, 255, 0.02));
  }}
  [data-testid="stColumn"]:nth-child(3) [data-testid="stMetric"] {{
    background: linear-gradient(135deg, {GLASS_TINTS[2]}, rgba(255, 255, 255, 0.02));
  }}
  /* the search box on the Search page: slightly lighter than the page */
  [data-testid="stForm"] {{ background-color: {SEARCH_BOX_BACKGROUND}; }}
  /* narrower sidebar (Streamlit's default is about 300px), slightly darker than
     the page, with a thin line on its right */
  [data-testid="stSidebar"] {{
    width: {SIDEBAR_WIDTH}px !important; min-width: {SIDEBAR_WIDTH}px !important;
    background-color: {SIDEBAR_BACKGROUND}; border-right: 1px solid {SIDEBAR_LINE};
    /* no width animation when opening, so text never wraps in a half-open sidebar */
    transition: none !important;
  }}
  [data-testid="stSidebar"] :is(.sidebar-name, .sidebar-section, p) {{ white-space: nowrap; overflow: hidden; }}
  .sidebar-name {{ font-size: 20px; font-weight: 600; margin: 0 0 20px 10px; }}
  /* the app name sits at the very top, level with the sidebar's collapse
     button (shown on hover), which moves to the right edge and stays clickable */
  [data-testid="stSidebarUserContent"] {{ margin-top: -64px; }}
  [data-testid="stSidebarCollapseButton"] {{ position: relative; z-index: 2; margin-right: -20px; }}
  .sidebar-section {{ font-size: 13px; font-weight: 600; margin: 12px 0 -4px 10px; }}
  /* page links: left aligned, small text, rounded highlight on hover */
  [data-testid="stSidebar"] [data-testid="stBaseButton-tertiary"] {{
    justify-content: flex-start; padding: 6px 10px; min-height: 0;
    border-radius: 8px; color: inherit !important;
  }}
  [data-testid="stSidebar"] [data-testid="stBaseButton-tertiary"] > div {{ justify-content: flex-start; }}
  [data-testid="stSidebar"] [data-testid="stBaseButton-tertiary"] > div > span {{ gap: 10px; }}
  [data-testid="stSidebar"] [data-testid="stBaseButton-tertiary"] p {{ font-size: 15px; }}
  [data-testid="stSidebar"] [data-testid="stBaseButton-tertiary"]:hover {{ background: {SIDEBAR_HOVER}; }}
  /* the current page */
  .st-key-{nav_key(page)} button {{ background: {SIDEBAR_SELECTED} !important; }}

  /* collapsed sidebar: Streamlit slides it off screen and shows an expand
     button in the page header. While that button exists, keep a narrow strip
     on screen with only the page icons. */
  body:has([data-testid="stExpandSidebarButton"]) [data-testid="stSidebar"] {{
    transform: none !important; width: {SIDEBAR_COLLAPSED_WIDTH}px !important;
    min-width: {SIDEBAR_COLLAPSED_WIDTH}px !important;
  }}
  /* hide the name and section labels, including the space their blocks take up,
     so the four icons sit in one evenly spaced column */
  body:has([data-testid="stExpandSidebarButton"]) [data-testid="stSidebar"]
    [data-testid="stElementContainer"]:has(:is(.sidebar-name, .sidebar-section)),
  body:has([data-testid="stExpandSidebarButton"]) [data-testid="stSidebar"] [data-testid="stBaseButton-tertiary"] p,
  body:has([data-testid="stExpandSidebarButton"]) [data-testid="stSidebarCollapseButton"] {{ display: none; }}
  body:has([data-testid="stExpandSidebarButton"]) [data-testid="stSidebar"] [data-testid="stBaseButton-tertiary"] > div {{
    justify-content: center;
  }}
  body:has([data-testid="stExpandSidebarButton"]) [data-testid="stSidebarContent"] {{ padding: 0 !important; }}
  body:has([data-testid="stExpandSidebarButton"]) [data-testid="stSidebarUserContent"] {{
    width: 100% !important; padding: 0 !important; box-sizing: border-box; margin-top: 0;
  }}
  body:has([data-testid="stExpandSidebarButton"]) [data-testid="stSidebarUserContent"]
    :is([data-testid="stVerticalBlock"], [data-testid="stLayoutWrapper"], [data-testid="stElementContainer"]) {{
    width: 100% !important;
  }}
  body:has([data-testid="stExpandSidebarButton"]) [data-testid="stSidebarUserContent"] [data-testid="stVerticalBlock"] {{
    gap: 4px !important;
  }}
  body:has([data-testid="stExpandSidebarButton"]) [data-testid="stSidebar"] [data-testid="stBaseButton-tertiary"] {{
    width: 44px !important; min-width: 44px; height: 40px; padding: 0; margin: 0 auto; justify-content: center;
  }}
  body:has([data-testid="stExpandSidebarButton"]) [data-testid="stSidebar"] [data-testid="stBaseButton-tertiary"] > div {{
    width: auto;
  }}
  body:has([data-testid="stExpandSidebarButton"]) [data-testid="stSidebar"] [data-testid="stIconMaterial"] {{
    font-size: 22px;
  }}
</style>""", unsafe_allow_html=True)

# Bigger text on the Home, Search, and Add videos pages (Streamlit's labels, inputs,
# and captions are 14px by default)
if page in ("Home", "Search", "Add videos"):
    st.markdown(f"""<style>
      [data-testid="stMain"] [data-testid="stWidgetLabel"] p,
      [data-testid="stMain"] input,
      [data-testid="stMain"] button p,
      [data-testid="stMain"] [data-testid="stFileUploaderDropzoneInstructions"] span {{ font-size: {PAGE_FONT_SIZE}px; }}
      [data-testid="stMain"] [data-testid="stCaptionContainer"] p,
      [data-testid="stMain"] [data-testid="stFileUploaderDropzoneInstructions"] small,
      [data-testid="stMain"] [data-testid="stSliderThumbValue"],
      [data-testid="stMain"] [data-testid="stSliderTickBar"] {{ font-size: {PAGE_FONT_SIZE - 1}px; }}
    </style>""", unsafe_allow_html=True)

with st.sidebar:
    st.markdown('<div class="sidebar-name">Video Visual Search</div>', unsafe_allow_html=True)
    for section, links in SIDEBAR_SECTIONS.items():
        st.markdown(f'<div class="sidebar-section">{section}</div>', unsafe_allow_html=True)
        with st.container(gap="xxsmall"):
            for name, icon in links:
                if st.button(name, key=nav_key(name), icon=icon, type="tertiary", width="stretch"):
                    go_to(name)


# Home: welcome, a button to the Search page, counts, and the most recently added videos
if page == "Home":
    # the whole page fits in one window: less padding, a compact header row,
    # smaller count boxes, and thumbnails that shrink with the window height
    st.markdown(f"""<style>
      [data-testid="stMainBlockContainer"] {{ padding-bottom: 0.5rem; }}
      [data-testid="stMain"] h1 {{ padding: 0; }}
      [data-testid="stMain"] h3 {{ padding: 0; }}
      [data-testid="stMetric"] {{ padding: 6px 16px !important; }}
      [data-testid="stMetricValue"] {{ font-size: 1.75rem; }}
      [data-testid="stMain"] [data-testid="stVerticalBlock"] {{ gap: 0.75rem; }}
      [class*="st-key-thumb_"] button {{
        aspect-ratio: auto; height: clamp(56px, calc(100vh - {HOME_FIXED_HEIGHT}px), 220px);
      }}
    </style>""", unsafe_allow_html=True)

    # header row: welcome text on the left, Start Searching on the right
    text, action = st.columns([3, 1], vertical_alignment="center")
    with text:
        st.title("Welcome")
        st.caption("Find moments in your videos by describing what you are looking for.")
    with action.container(horizontal_alignment="right"):
        if st.button("Start Searching", key="start_searching", type="primary",
                     icon=":material/arrow_forward:", icon_position="right"):
            go_to("Search")

    videos = indexed_videos()
    info = database.get_indexed_video_info()
    if not videos:
        st.info("No videos indexed yet. Add a video to start searching.")
        if st.button("Add videos", type="primary"):
            go_to("Add videos")
    else:
        counts = st.columns(3)
        counts[0].metric("Videos", len(videos), border=True)
        counts[1].metric("Indexed frames", sum(info[v]["frame_count"] for v in videos if v in info), border=True)
        newest = next((v for v in info if v in videos), None)
        counts[2].metric("Last added", info[newest]["indexed_at"][:10] if newest else "-", border=True)

        recent = [v for v in info if v in videos][:GRID_COLUMNS]
        # "Recently added" with a link to the Library on the same row
        heading, more = st.columns([3, 1], vertical_alignment="center")
        heading.subheader("Recently added")
        if len(videos) > len(recent) and more.container(horizontal_alignment="right").button(
                "See all videos", type="tertiary", icon=":material/arrow_forward:", icon_position="right"):
            go_to("Library")
        video_grid({v: videos[v] for v in recent},
                   {v: f"{info[v]['frame_count']} frames" for v in recent}, deletable=False)


# Search: search box and results
elif page == "Search":
    # the chosen results layout (toggle next to "Search Results"), and CSS so
    # its rows fit in the window
    layout = SEARCH_LAYOUTS[st.session_state.setdefault("search_layout", DEFAULT_SEARCH_LAYOUT)]
    fit_rows(layout["fixed_height"], rows=layout["rows"])
    # "Search" with the Sentence / Objects toggle on the right; switching
    # clears the results of the other mode
    title, mode_toggle = st.columns([3, 1], vertical_alignment="center")
    title.title("Search")
    mode = mode_toggle.container(horizontal_alignment="right").segmented_control(
        "Search by", list(SEARCH_MODES), key="search_mode", required=True, default="sentence",
        format_func=SEARCH_MODES.get, label_visibility="collapsed",
        on_change=lambda: st.session_state.update(results=None),
        help="Search by a sentence (CLIP and YOLO), or by YOLO objects alone",
    )

    if mode == "sentence":
        with st.form("search"):
            # one row: the text box, with the Search button right next to it
            row = st.container(horizontal=True, vertical_alignment="bottom", gap="small")
            query = row.text_input("Find this moment", placeholder="e.g. a dog drinking from a water fountain")
            submitted = row.form_submit_button("Search", type="primary", key="search_button")
        wanted = query.strip()
    else:
        # objects YOLO found in the indexed videos, most frequent first
        # (counted at the confidence Objects search uses, so the counts match it)
        detected = database.get_detected_classes(OBJECT_SEARCH_MIN_CONFIDENCE)
        with st.form("search_objects"):
            row = st.container(horizontal=True, vertical_alignment="bottom", gap="small")
            objects = row.multiselect(
                "Find these objects", list(detected), placeholder="Choose objects YOLO detected",
                format_func=lambda name: f"{name} ({detected[name]} frames)",
                help="Find clips containing chosen object(s)",
            )
            submitted = row.form_submit_button("Search", type="primary", key="search_objects_button")
        wanted = objects

    def run_search(mode: str, wanted: str | list[str]) -> None:
        """Search and keep every matching video in session_state, best first, from page 1."""
        try:
            if mode == "sentence":
                st.session_state.results = search_query(
                    wanted, index_dir=INDEX_DIR, top_k=SEARCH_MAX_RESULTS, encoder=get_encoder()
                )
                st.session_state.query = f'"{wanted}"'
            else:
                st.session_state.results = search_objects(
                    wanted, index_dir=INDEX_DIR, top_k=SEARCH_MAX_RESULTS
                )
                st.session_state.query = ", ".join(wanted)
            st.session_state.results_mode = mode
            st.session_state.search_page = 1
        except FileNotFoundError:
            st.session_state.results = None
            st.error("No index yet. Add a video first.")
        except (ValueError, RuntimeError) as exc:
            st.session_state.results = None
            st.error(str(exc))

    if submitted and wanted:
        run_search(mode, wanted)

    # results are kept in session_state so clicking a clip or changing page
    # does not clear them
    results = st.session_state.get("results")
    if results is not None:
        # "Search Results" with the layout toggle on the right
        heading, toggle = st.columns([3, 1], vertical_alignment="center")
        heading.header("Search Results")
        toggle.container(horizontal_alignment="right").segmented_control(
            "Layout", list(SEARCH_LAYOUTS), key="search_layout", required=True,
            format_func=lambda name: SEARCH_LAYOUTS[name]["label"],
            on_change=keep_first_result_visible, label_visibility="collapsed",
            help="Layout: one row of 3, or two rows of 4",
        )
        by_objects = st.session_state.get("results_mode") == "objects"
        if not results:
            st.info(f"No matches containing all of: {st.session_state.query}." if by_objects
                    else f"No matches for {st.session_state.query}.")
        # per page: the layout's rows x columns, in the same cards as the
        # Library, with the matched clips highlighted on a time bar under
        # each thumbnail
        per_page = layout["rows"] * layout["columns"]
        st.session_state.search_per_page = per_page
        current, pages = current_page("search_page", len(results), per_page)
        shown = results[(current - 1) * per_page:current * per_page]
        video_grid(
            {v["video_id"]: Path(v.get("video_path") or v["video_filename"]) for v in shown},
            {v["video_id"]: f"{len(v['clips'])} clip{'s' if len(v['clips']) != 1 else ''} · "
                            + (f"confidence {v['score']:.2f}" if by_objects else
                               f"best {v['score']:.3f}"
                               + (f" · YOLO: {', '.join(v['objects'])}" if v["objects"] else ""))
             for v in shown},
            deletable=False,
            clips={v["video_id"]: v["clips"] for v in shown},
            columns=layout["columns"],
        )
        page_nav("search_page", current, pages)


# Add videos: upload and index
elif page == "Add videos":
    st.title("Add Videos")
    uploads = st.file_uploader(
        "Upload videos",
        type=[ext.lstrip(".") for ext in sorted(SUPPORTED_EXTENSIONS)],
        accept_multiple_files=True,
    )
    # the Index button only appears once a video is chosen
    if uploads and st.button("Index", type="primary"):
        index_uploads(uploads)


# Library: indexed videos in a grid, a large player on Play, and delete on the x
elif page == "Library":
    # two rows of cards and the page arrows fit in one window: the
    # thumbnails share the height left after everything else
    fit_rows(LIBRARY_FIXED_HEIGHT, rows=2)
    st.title("Library")
    videos = indexed_videos()
    if not videos:
        st.caption("No videos indexed yet.")
    else:
        info = database.get_indexed_video_info()
        # LIBRARY_PER_PAGE videos per page, with page arrows below
        current, pages = current_page("library_page", len(videos), LIBRARY_PER_PAGE)
        shown = dict(list(videos.items())[(current - 1) * LIBRARY_PER_PAGE:current * LIBRARY_PER_PAGE])
        video_grid(shown, {v: f"{i['frame_count']} frames" for v, i in info.items()},
                   columns=LIBRARY_COLUMNS)
        page_nav("library_page", current, pages)

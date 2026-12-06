import io
import json
import logging
import re
import subprocess
import zipfile
from pathlib import Path
from urllib.parse import urlparse

from fastapi import APIRouter, Depends, Request
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from pydantic import BaseModel
from sqlalchemy import and_, or_, select
from sqlalchemy.orm import Session, selectinload

from .. import config
from ..database import get_db
from ..deps import require_csrf_header, require_user_api, require_user_page
from ..models import Playlist, PlaylistSong, Song, User
from ..security import ensure_csrf

log = logging.getLogger(__name__)
router = APIRouter()

YOUTUBE_DOMAINS = ("youtube.com", "youtu.be", "music.youtube.com")

SORT_FIELDS = {
    "recent": ("created_at", True),
    "oldest": ("created_at", False),
    "title": ("title", False),
    "artist": ("artist", False),
    "plays": ("plays", True),
}


def _is_youtube_url(url: str) -> bool:
    try:
        parsed = urlparse(url)
    except ValueError:
        return False
    if parsed.scheme not in ("http", "https"):
        return False
    host = (parsed.hostname or "").lower()
    return any(host == d or host.endswith(f".{d}") for d in YOUTUBE_DOMAINS)


def _serialize(song: Song, owner: str | None = None) -> dict:
    d = {
        "id": song.id,
        "title": song.title,
        "artist": song.artist,
        "album": song.album,
        "thumbnail": song.thumbnail,
        "duration": song.duration,
        "plays": song.plays,
        "is_favorite": song.is_favorite,
        "bpm": song.bpm,
        "is_shared": song.is_shared,
    }
    if owner is not None:
        d["owner"] = owner
    return d


def _jobs_dir() -> Path:
    d = config.MUSIC_UPLOADS_ROOT.parent / "jobs"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _write_progress(user_id: int, data: dict) -> None:
    try:
        (_jobs_dir() / f"{user_id}.json").write_text(json.dumps(data))
    except Exception:
        pass


def _safe_filename(text: str) -> str:
    name = re.sub(r'[^\w\s\-.]', '', text).strip()
    return re.sub(r'\s+', '_', name) or "file"


def _detect_bpm(file_path: str) -> float | None:
    """Detect BPM from an audio file using ffmpeg + numpy via energy autocorrelation."""
    try:
        import numpy as np

        sr = 22050
        hop = 441  # ~20ms frames

        cmd = [
            "ffmpeg", "-i", file_path, "-t", "90",
            "-ar", str(sr), "-ac", "1", "-f", "f32le",
            "-vn", "-loglevel", "quiet", "-",
        ]
        proc = subprocess.run(cmd, capture_output=True, timeout=60)
        if not proc.stdout or len(proc.stdout) < sr * 4 * 5:
            return None

        y = np.frombuffer(proc.stdout, dtype=np.float32)

        frames = len(y) // hop
        energy = np.array(
            [np.sqrt(np.mean(y[i * hop : (i + 1) * hop] ** 2) + 1e-10) for i in range(frames)]
        )

        onset = np.maximum(0, np.diff(energy))

        fps = sr / hop
        lag_min = max(1, int(fps * 60 / 200))
        lag_max = min(len(onset) // 2, int(fps * 60 / 50))

        if lag_min >= lag_max:
            return None

        onset = onset - onset.mean()
        acf = np.correlate(onset, onset, mode="full")
        acf = acf[len(onset) - 1 :]

        candidates = acf[lag_min : lag_max + 1]
        if not len(candidates):
            return None

        best_lag = int(np.argmax(candidates)) + lag_min
        bpm = fps * 60 / best_lag

        # Check half/double tempo alternatives
        for mult in (0.5, 2.0):
            alt = bpm * mult
            if 50 <= alt <= 200:
                alt_lag = int(fps * 60 / alt)
                if lag_min <= alt_lag < len(acf) and acf[alt_lag] > acf[best_lag] * 0.85:
                    bpm = alt

        bpm = round(bpm, 1)
        return float(bpm) if 50 <= bpm <= 200 else None

    except Exception as exc:
        log.debug("_detect_bpm failed for %s: %s", file_path, exc)
        return None


def _templates(request: Request):
    return request.app.state.templates


RANGE_RE = re.compile(r"bytes=(\d*)-(\d*)")


# ── Pages ──────────────────────────────────────────────────────────────────

@router.get("/", name="index")
def index(request: Request, user: User = Depends(require_user_page), db: Session = Depends(get_db)):
    songs = db.scalars(select(Song).where(Song.user_id == user.id)).all()
    csrf_token = ensure_csrf(request)
    return _templates(request).TemplateResponse(
        request,
        "music/index.html",
        {
            "user": user,
            "songs_json": json.dumps([_serialize(s) for s in songs]),
            "csrf_token": csrf_token,
            "version": config.VERSION,
        },
    )


# ── Songs API ──────────────────────────────────────────────────────────────

@router.get("/api/songs", name="songs_list")
def songs_list(
    request: Request,
    search: str = "",
    sort: str = "recent",
    favorites: str = "",
    artist: str = "",
    album: str = "",
    user: User = Depends(require_user_api),
    db: Session = Depends(get_db),
):
    q = (search or "").strip()
    field_name, descending = SORT_FIELDS.get(sort, SORT_FIELDS["recent"])

    stmt = select(Song).where(Song.user_id == user.id)
    if q:
        like = f"%{q}%"
        stmt = stmt.where(or_(Song.title.ilike(like), Song.artist.ilike(like)))
    if favorites == "1":
        stmt = stmt.where(Song.is_favorite.is_(True))
    if artist:
        stmt = stmt.where(Song.artist == artist)
    if album:
        stmt = stmt.where(Song.album == album)

    column = getattr(Song, field_name)
    stmt = stmt.order_by(column.desc() if descending else column.asc())

    songs = db.scalars(stmt).all()
    return JSONResponse({"songs": [_serialize(s) for s in songs]})


def _group_user_songs(db: Session, user: User, key_fn, skip_empty_key: bool = False) -> list[dict]:
    songs = db.scalars(
        select(Song).where(Song.user_id == user.id).order_by(Song.created_at.desc())
    ).all()
    groups: dict[str, dict] = {}
    for s in songs:
        key = key_fn(s)
        if skip_empty_key and not key:
            continue
        key = key or "Desconocido"
        g = groups.setdefault(key, {"name": key, "count": 0, "thumbnail": ""})
        g["count"] += 1
        if not g["thumbnail"] and s.thumbnail:
            g["thumbnail"] = s.thumbnail
    return sorted(groups.values(), key=lambda g: g["name"].lower())


@router.get("/api/artists", name="artists_list")
def artists_list(user: User = Depends(require_user_api), db: Session = Depends(get_db)):
    artists = _group_user_songs(db, user, lambda s: s.artist)
    return JSONResponse({"artists": artists})


@router.get("/api/albums", name="albums_list")
def albums_list(user: User = Depends(require_user_api), db: Session = Depends(get_db)):
    albums = _group_user_songs(db, user, lambda s: s.album, skip_empty_key=True)
    return JSONResponse({"albums": albums})


@router.get("/api/songs/download/progress", name="download_progress")
def download_progress(user: User = Depends(require_user_api)):
    path = _jobs_dir() / f"{user.id}.json"
    if not path.exists():
        return JSONResponse({"status": "idle", "progress": 0})
    try:
        return JSONResponse(json.loads(path.read_text()))
    except Exception:
        return JSONResponse({"status": "idle", "progress": 0})


@router.get("/api/stream/{song_id}", name="stream")
def stream(
    song_id: int,
    request: Request,
    user: User = Depends(require_user_api),
    db: Session = Depends(get_db),
):
    song = db.scalar(select(Song).where(Song.id == song_id, or_(Song.user_id == user.id, Song.is_shared.is_(True))))
    if song is None:
        return JSONResponse({"error": "No encontrada"}, status_code=404)

    path = Path(song.file_path)
    if not path.exists():
        return JSONResponse({"error": "Archivo no encontrado"}, status_code=404)

    file_size = path.stat().st_size
    range_header = request.headers.get("range")

    if range_header:
        match = RANGE_RE.match(range_header)
        if match:
            start_s, end_s = match.groups()
            start = int(start_s) if start_s else 0
            end = int(end_s) if end_s else file_size - 1
            end = min(end, file_size - 1)
            if start > end or start >= file_size:
                return Response(status_code=416, headers={"Content-Range": f"bytes */{file_size}"})
            length = end - start + 1
            with open(path, "rb") as f:
                f.seek(start)
                data = f.read(length)
            return Response(
                content=data,
                status_code=206,
                media_type="audio/mpeg",
                headers={
                    "Content-Range": f"bytes {start}-{end}/{file_size}",
                    "Accept-Ranges": "bytes",
                    "Content-Length": str(length),
                },
            )

    with open(path, "rb") as f:
        data = f.read()
    return Response(
        content=data,
        media_type="audio/mpeg",
        headers={"Accept-Ranges": "bytes", "Content-Length": str(file_size)},
    )


@router.get("/api/songs/{song_id}/download", name="song_file_download")
def song_file_download(
    song_id: int,
    user: User = Depends(require_user_api),
    db: Session = Depends(get_db),
):
    song = db.scalar(select(Song).where(Song.id == song_id, Song.user_id == user.id))
    if song is None:
        return JSONResponse({"error": "No encontrada"}, status_code=404)

    path = Path(song.file_path)
    if not path.exists():
        return JSONResponse({"error": "Archivo no encontrado"}, status_code=404)

    fname = _safe_filename(f"{song.artist} - {song.title}") + ".mp3"
    return FileResponse(path=str(path), media_type="audio/mpeg", filename=fname)


class DownloadRequest(BaseModel):
    url: str = ""


@router.post("/api/songs/download", name="download", dependencies=[Depends(require_csrf_header)])
def download(
    request: Request,
    payload: DownloadRequest,
    user: User = Depends(require_user_api),
    db: Session = Depends(get_db),
):
    url = (payload.url or "").strip()
    if not _is_youtube_url(url):
        return JSONResponse({"error": "URL de YouTube no válida"}, status_code=400)

    try:
        import yt_dlp
    except ImportError:
        return JSONResponse({"error": "yt-dlp no está instalado en el servidor"}, status_code=500)

    try:
        with yt_dlp.YoutubeDL({"quiet": True, "no_warnings": True, "skip_download": True}) as probe:
            info = probe.extract_info(url, download=False)
    except Exception as exc:
        return JSONResponse({"error": f"No se pudo leer el vídeo: {exc}"}, status_code=400)

    yid = info.get("id")
    if not yid:
        return JSONResponse({"error": "No se pudo identificar el vídeo"}, status_code=400)
    existing = db.scalar(select(Song).where(Song.user_id == user.id, Song.youtube_id == yid))
    if existing is not None:
        return JSONResponse({"error": "Esta canción ya está en tu biblioteca"}, status_code=400)

    out_dir = config.MUSIC_UPLOADS_ROOT / "songs"
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{user.id}_{yid}"

    _write_progress(user.id, {"status": "starting", "progress": 0})

    def _progress_hook(d: dict) -> None:
        if d["status"] == "downloading":
            total = d.get("total_bytes") or d.get("total_bytes_estimate") or 0
            downloaded = d.get("downloaded_bytes") or 0
            pct = int(downloaded / total * 85) if total else 0
            _write_progress(user.id, {"status": "downloading", "progress": pct})
        elif d["status"] == "finished":
            _write_progress(user.id, {"status": "processing", "progress": 90})

    opts = {
        "format": "bestaudio/best",
        "outtmpl": str(out_dir / f"{stem}.%(ext)s"),
        "postprocessors": [{"key": "FFmpegExtractAudio", "preferredcodec": "mp3", "preferredquality": "192"}],
        "quiet": True,
        "no_warnings": True,
        "progress_hooks": [_progress_hook],
    }
    try:
        with yt_dlp.YoutubeDL(opts) as ydl:
            info = ydl.extract_info(url, download=True)
    except Exception as exc:
        _write_progress(user.id, {"status": "error", "progress": 0})
        return JSONResponse({"error": f"Error al descargar: {exc}"}, status_code=500)

    _write_progress(user.id, {"status": "analyzing", "progress": 95})

    mp3_path = str(out_dir / f"{stem}.mp3")
    bpm = _detect_bpm(mp3_path)

    song = Song(
        user_id=user.id,
        title=info.get("title", "Unknown"),
        artist=info.get("uploader", "Unknown Artist"),
        album=info.get("album") or "",
        youtube_url=url,
        youtube_id=yid,
        file_path=mp3_path,
        thumbnail=info.get("thumbnail", ""),
        duration=info.get("duration") or 0,
        bpm=bpm,
    )
    db.add(song)
    db.commit()
    db.refresh(song)
    _write_progress(user.id, {"status": "done", "progress": 100})
    return JSONResponse({"success": True, "song": _serialize(song)})


@router.post("/api/songs/{song_id}/delete", name="delete_song", dependencies=[Depends(require_csrf_header)])
def delete_song(
    song_id: int,
    user: User = Depends(require_user_api),
    db: Session = Depends(get_db),
):
    song = db.scalar(select(Song).where(Song.id == song_id, Song.user_id == user.id))
    if song is None:
        return JSONResponse({"error": "No encontrada"}, status_code=404)
    try:
        Path(song.file_path).unlink(missing_ok=True)
    except OSError as exc:
        log.warning("delete_song: failed to unlink %s: %s", song.file_path, exc)
    db.delete(song)
    db.commit()
    return JSONResponse({"success": True})


@router.post("/api/songs/{song_id}/favorite", name="toggle_favorite", dependencies=[Depends(require_csrf_header)])
def toggle_favorite(
    song_id: int,
    user: User = Depends(require_user_api),
    db: Session = Depends(get_db),
):
    song = db.scalar(select(Song).where(Song.id == song_id, Song.user_id == user.id))
    if song is None:
        return JSONResponse({"error": "No encontrada"}, status_code=404)
    song.is_favorite = not song.is_favorite
    db.commit()
    return JSONResponse({"success": True, "is_favorite": song.is_favorite})


@router.post("/api/songs/{song_id}/play", name="register_play", dependencies=[Depends(require_csrf_header)])
def register_play(
    song_id: int,
    user: User = Depends(require_user_api),
    db: Session = Depends(get_db),
):
    song = db.scalar(select(Song).where(Song.id == song_id, or_(Song.user_id == user.id, Song.is_shared.is_(True))))
    if song is not None:
        song.plays += 1
        db.commit()
    return JSONResponse({"success": True})


@router.post("/api/songs/{song_id}/share", name="toggle_share", dependencies=[Depends(require_csrf_header)])
def toggle_share(
    song_id: int,
    user: User = Depends(require_user_api),
    db: Session = Depends(get_db),
):
    song = db.scalar(select(Song).where(Song.id == song_id, Song.user_id == user.id))
    if song is None:
        return JSONResponse({"error": "No encontrada"}, status_code=404)
    song.is_shared = not song.is_shared
    db.commit()
    return JSONResponse({"success": True, "is_shared": song.is_shared})


@router.get("/api/community/songs", name="community_songs")
def community_songs(user: User = Depends(require_user_api), db: Session = Depends(get_db)):
    rows = db.execute(
        select(Song, User.username)
        .join(User, User.id == Song.user_id)
        .where(Song.is_shared.is_(True), Song.user_id != user.id)
        .order_by(Song.created_at.desc())
    ).all()
    return JSONResponse({"songs": [_serialize(s, owner=username) for s, username in rows]})


# ── Playlists API ──────────────────────────────────────────────────────────

class PlaylistCreate(BaseModel):
    name: str = ""


class PlaylistAddSong(BaseModel):
    song_id: int


@router.get("/api/playlists", name="playlists_list")
def playlists_list(user: User = Depends(require_user_api), db: Session = Depends(get_db)):
    playlists = db.scalars(
        select(Playlist)
        .where(Playlist.user_id == user.id)
        .options(selectinload(Playlist.entries).selectinload(PlaylistSong.song))
        .order_by(Playlist.created_at.desc())
    ).all()
    result = []
    for pl in playlists:
        thumbnail = next(
            (e.song.thumbnail for e in pl.entries if e.song and e.song.thumbnail), ""
        )
        result.append({
            "id": pl.id,
            "name": pl.name,
            "count": len(pl.entries),
            "thumbnail": thumbnail,
        })
    return JSONResponse({"playlists": result})


@router.post("/api/playlists", name="playlist_create", dependencies=[Depends(require_csrf_header)])
def playlist_create(
    payload: PlaylistCreate,
    user: User = Depends(require_user_api),
    db: Session = Depends(get_db),
):
    name = (payload.name or "").strip()
    if not name:
        return JSONResponse({"error": "El nombre no puede estar vacío"}, status_code=400)
    pl = Playlist(user_id=user.id, name=name)
    db.add(pl)
    db.commit()
    db.refresh(pl)
    return JSONResponse({"success": True, "playlist": {"id": pl.id, "name": pl.name, "count": 0, "thumbnail": ""}})


@router.get("/api/playlists/{playlist_id}/songs", name="playlist_songs")
def playlist_songs(
    playlist_id: int,
    user: User = Depends(require_user_api),
    db: Session = Depends(get_db),
):
    pl = db.scalar(
        select(Playlist)
        .where(Playlist.id == playlist_id, Playlist.user_id == user.id)
        .options(selectinload(Playlist.entries).selectinload(PlaylistSong.song))
    )
    if pl is None:
        return JSONResponse({"error": "Lista no encontrada"}, status_code=404)
    songs = [_serialize(e.song) for e in pl.entries if e.song]
    return JSONResponse({"playlist": {"id": pl.id, "name": pl.name}, "songs": songs})


@router.post("/api/playlists/{playlist_id}/songs", name="playlist_add_song", dependencies=[Depends(require_csrf_header)])
def playlist_add_song(
    playlist_id: int,
    payload: PlaylistAddSong,
    user: User = Depends(require_user_api),
    db: Session = Depends(get_db),
):
    pl = db.scalar(select(Playlist).where(Playlist.id == playlist_id, Playlist.user_id == user.id))
    if pl is None:
        return JSONResponse({"error": "Lista no encontrada"}, status_code=404)

    song = db.scalar(select(Song).where(Song.id == payload.song_id, Song.user_id == user.id))
    if song is None:
        return JSONResponse({"error": "Canción no encontrada"}, status_code=404)

    existing = db.scalar(
        select(PlaylistSong).where(
            and_(PlaylistSong.playlist_id == playlist_id, PlaylistSong.song_id == payload.song_id)
        )
    )
    if existing:
        return JSONResponse({"error": "Ya está en esta lista"}, status_code=400)

    count = len(db.scalars(select(PlaylistSong).where(PlaylistSong.playlist_id == playlist_id)).all())
    entry = PlaylistSong(playlist_id=playlist_id, song_id=payload.song_id, position=count)
    db.add(entry)
    db.commit()
    return JSONResponse({"success": True})


@router.post("/api/playlists/{playlist_id}/songs/{song_id}/remove", name="playlist_remove_song", dependencies=[Depends(require_csrf_header)])
def playlist_remove_song(
    playlist_id: int,
    song_id: int,
    user: User = Depends(require_user_api),
    db: Session = Depends(get_db),
):
    pl = db.scalar(select(Playlist).where(Playlist.id == playlist_id, Playlist.user_id == user.id))
    if pl is None:
        return JSONResponse({"error": "Lista no encontrada"}, status_code=404)
    entry = db.scalar(
        select(PlaylistSong).where(
            and_(PlaylistSong.playlist_id == playlist_id, PlaylistSong.song_id == song_id)
        )
    )
    if entry:
        db.delete(entry)
        db.commit()
    return JSONResponse({"success": True})


@router.post("/api/playlists/{playlist_id}/delete", name="playlist_delete", dependencies=[Depends(require_csrf_header)])
def playlist_delete(
    playlist_id: int,
    user: User = Depends(require_user_api),
    db: Session = Depends(get_db),
):
    pl = db.scalar(select(Playlist).where(Playlist.id == playlist_id, Playlist.user_id == user.id))
    if pl is None:
        return JSONResponse({"error": "Lista no encontrada"}, status_code=404)
    db.delete(pl)
    db.commit()
    return JSONResponse({"success": True})


@router.get("/api/playlists/{playlist_id}/download", name="playlist_download")
def playlist_download(
    playlist_id: int,
    user: User = Depends(require_user_api),
    db: Session = Depends(get_db),
):
    pl = db.scalar(
        select(Playlist)
        .where(Playlist.id == playlist_id, Playlist.user_id == user.id)
        .options(selectinload(Playlist.entries).selectinload(PlaylistSong.song))
    )
    if pl is None:
        return JSONResponse({"error": "Lista no encontrada"}, status_code=404)

    songs = [e.song for e in pl.entries if e.song]
    if not songs:
        return JSONResponse({"error": "La lista está vacía"}, status_code=400)

    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_STORED) as zf:
        for i, song in enumerate(songs, 1):
            path = Path(song.file_path)
            if path.exists():
                fname = _safe_filename(f"{i:02d}. {song.artist} - {song.title}") + ".mp3"
                zf.write(str(path), fname)
    buffer.seek(0)

    zip_name = _safe_filename(pl.name) + ".zip"
    return StreamingResponse(
        buffer,
        media_type="application/zip",
        headers={"Content-Disposition": f'attachment; filename="{zip_name}"'},
    )

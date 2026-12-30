"""Read-only inventories. A failed traversal raises instead of returning a partial snapshot."""

from collections import deque
from dataclasses import dataclass
import io
import mimetypes
import os
from pathlib import Path
import stat


GOOGLE_DOC = "application/vnd.google-apps.document"
FOLDER = "application/vnd.google-apps.folder"
SHORTCUT = "application/vnd.google-apps.shortcut"
DOCX = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
DEFAULT_MAX_BYTES = 32 * 1024 * 1024
DEFAULT_MAX_FOLDERS = 10_000
DRIVE_SCOPE = "https://www.googleapis.com/auth/drive.readonly"


class FileTooLarge(ValueError):
    """The source exceeds this connector's document size limit."""


@dataclass(frozen=True)
class SourceFile:
    doc_id: str
    file_name: str
    path: str
    mime_type: str
    revision: str
    source: str


def _restricted(name):
    return name.strip().casefold() == "restricted"


def _local_identity(info):
    birth = getattr(info, "st_birthtime_ns", getattr(info, "st_birthtime", ""))
    return f"local:{info.st_dev}:{info.st_ino}:{birth}"


def _local_revision(info):
    return f"{info.st_size}:{info.st_mtime_ns}:{info.st_ctime_ns}"


class LocalConnector:
    def __init__(self, root: Path, *, max_bytes=DEFAULT_MAX_BYTES, max_folders=DEFAULT_MAX_FOLDERS):
        self.root = Path(root).resolve()
        self.max_bytes = max_bytes
        self.max_folders = max_folders

    def list_files(self) -> list[SourceFile]:
        if not self.root.is_dir():
            raise NotADirectoryError(str(self.root))
        if _restricted(self.root.name):
            return []
        queue = [self.root]
        files = []
        seen = set()
        folders = 0
        while queue:
            directory = queue.pop()
            folders += 1
            if folders > self.max_folders:
                raise OSError("Folder traversal limit exceeded")
            for path in sorted(directory.iterdir()):
                if path.name.startswith("."):
                    continue
                info = path.lstat()
                if stat.S_ISDIR(info.st_mode):
                    if not _restricted(path.name):
                        queue.append(path)
                elif stat.S_ISREG(info.st_mode):
                    identity = _local_identity(info)
                    if identity in seen:  # A hard link shares the same document.
                        continue
                    seen.add(identity)
                    mime = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
                    files.append(SourceFile(identity, path.name, path.relative_to(self.root).as_posix(),
                                            mime, _local_revision(info), "local"))
        return sorted(files, key=lambda item: item.path)

    def read(self, file: SourceFile) -> bytes:
        path = self.root / file.path
        if (path.resolve() != path or not path.is_relative_to(self.root)
                or any(_restricted(part) for part in (self.root.name, *Path(file.path).parts[:-1]))):
            raise PermissionError("Path outside local inventory")
        with path.open("rb") as stream:
            info = os.fstat(stream.fileno())
            if (_local_identity(info), _local_revision(info)) != (file.doc_id, file.revision):
                raise OSError("File changed after inventory")
            if info.st_size > self.max_bytes:
                raise FileTooLarge("File exceeds size limit")
            data = stream.read(self.max_bytes + 1)
            if len(data) > self.max_bytes:
                raise FileTooLarge("File exceeds size limit")
            if _local_revision(os.fstat(stream.fileno())) != file.revision:
                raise OSError("File changed during read")
            return data


class DriveConnector:
    def __init__(self, folder_id: str, *, service=None, max_bytes=DEFAULT_MAX_BYTES,
                 max_folders=DEFAULT_MAX_FOLDERS):
        if not folder_id:
            raise ValueError("Drive folder ID is required")
        if service is None:
            import google.auth
            from googleapiclient.discovery import build

            credentials, _ = google.auth.default(scopes=[DRIVE_SCOPE])
            service = build("drive", "v3", credentials=credentials, cache_discovery=False)
        self.api = service.files()
        self.folder_id = folder_id
        self.max_bytes = max_bytes
        self.max_folders = max_folders
        self._listed = {}

    def list_files(self) -> list[SourceFile]:
        self._listed.clear()
        root = self.api.get(fileId=self.folder_id, fields="id,name,mimeType,trashed,driveId",
                            supportsAllDrives=True).execute(num_retries=3)
        if root["mimeType"] != FOLDER or root.get("trashed"):
            raise OSError("Drive root is not an active folder")
        if _restricted(root["name"]):
            return []
        corpus = {"corpora": "drive", "driveId": root["driveId"]} if root.get("driveId") else {}
        queue = deque([(root["id"], "")])
        seen_folders = {root["id"]}
        inventory = {}
        while queue:
            if len(seen_folders) > self.max_folders:
                raise OSError("Folder traversal limit exceeded")
            parent, prefix = queue.popleft()
            parent_query = parent.replace("\\", "\\\\").replace("'", "\\'")
            token = None
            tokens = set()
            while True:
                page = self.api.list(
                    q=f"'{parent_query}' in parents and trashed = false", spaces="drive",
                    fields="nextPageToken,incompleteSearch,files(id,name,mimeType,version,size)",
                    pageSize=1000, pageToken=token, supportsAllDrives=True,
                    includeItemsFromAllDrives=True, **corpus
                ).execute(num_retries=3)
                if page.get("incompleteSearch"):
                    raise OSError("Drive returned an incomplete inventory")
                for obj in page.get("files", []):
                    name, mime, identity = obj["name"], obj["mimeType"], obj["id"]
                    path = prefix + name.replace("%", "%25").replace("/", "%2F")
                    if mime == FOLDER:
                        if not _restricted(name) and identity not in seen_folders:
                            seen_folders.add(identity)
                            queue.append((identity, path + "/"))
                    elif mime != SHORTCUT:
                        item = SourceFile(identity, name, path, mime, str(obj["version"]), "gdrive")
                        inventory[identity] = (item, int(obj.get("size", 0)))
                token = page.get("nextPageToken")
                if not token:
                    break
                if token in tokens:
                    raise OSError("Drive repeated a pagination token")
                tokens.add(token)
        self._listed = inventory
        return sorted((item for item, _ in inventory.values()), key=lambda item: (item.path, item.doc_id))

    def read(self, file: SourceFile) -> bytes:
        item, size = self._listed.get(file.doc_id, (None, 0))
        if item != file:
            raise PermissionError("File outside the completed Drive inventory")
        if size > self.max_bytes:
            raise FileTooLarge("File exceeds size limit")
        if file.mime_type == GOOGLE_DOC:
            # Drive limits export_media responses to 10 MiB.
            data = self.api.export_media(fileId=file.doc_id, mimeType=DOCX).execute(num_retries=3)
            if len(data) > self.max_bytes:
                raise FileTooLarge("File exceeds size limit")
        else:
            from googleapiclient.http import MediaIoBaseDownload

            buffer = io.BytesIO()
            request = self.api.get_media(fileId=file.doc_id, supportsAllDrives=True)
            downloader = MediaIoBaseDownload(buffer, request, chunksize=min(1024 * 1024, self.max_bytes + 1))
            done = False
            while not done:
                _, done = downloader.next_chunk(num_retries=3)
                if buffer.tell() > self.max_bytes:
                    raise FileTooLarge("File exceeds size limit")
            data = buffer.getvalue()
        latest = self.api.get(fileId=file.doc_id, fields="version,trashed",
                              supportsAllDrives=True).execute(num_retries=3)
        if latest.get("trashed") or str(latest["version"]) != file.revision:
            raise OSError("Drive file changed after inventory")
        return data

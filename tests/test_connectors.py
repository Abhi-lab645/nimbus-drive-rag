from unittest.mock import MagicMock

import pytest

from connectors import DriveConnector, FileTooLarge, LocalConnector

FOLDER = "application/vnd.google-apps.folder"
DOCUMENT = "application/vnd.google-apps.document"


def entry(id, name, mime):
    return dict(id=id, name=name, mimeType=mime, version="1")


def test_local_inventory_refresh(tmp_path):
    source = tmp_path / "policy.txt"
    source.write_bytes(b"old")
    restricted = tmp_path / "rESTricted"
    restricted.mkdir()
    (restricted / "secret.txt").write_bytes(b"private")
    (tmp_path / "link").symlink_to(restricted)
    connector = LocalConnector(tmp_path)
    first, = connector.list_files()
    source.rename(tmp_path / "handbook.txt")
    second, = connector.list_files()
    assert second.doc_id == first.doc_id
    assert second.path == second.file_name == "handbook.txt"
    assert connector.read(second) == b"old"
    (tmp_path / second.path).write_bytes(b"new content")
    with pytest.raises(OSError):
        connector.read(second)
    third, = connector.list_files()
    assert third.revision != second.revision


def test_paginated_drive_inventory_and_export():
    service = MagicMock()
    api = service.files.return_value
    api.get.return_value.execute.return_value = entry("root", "Policies", FOLDER)
    api.list.return_value.execute.side_effect = [
        {"files": [entry("f", "Public", FOLDER)], "nextPageToken": "two"},
        {"files": [entry("x", "RESTRICTED", FOLDER),
                   entry("s", "link", "application/vnd.google-apps.shortcut")]},
        {"files": [entry("d", "Travel", DOCUMENT)]}
    ]
    api.export_media.return_value.execute.return_value = b"office"
    connector = DriveConnector("root", service=service)
    item, = connector.list_files()
    assert (item.doc_id, item.path, item.mime_type) == ("d", "Public/Travel", DOCUMENT)
    assert item.source == "gdrive"
    api.get.return_value.execute.return_value = entry("d", "Travel", DOCUMENT)
    assert connector.read(item) == b"office"
    assert api.export_media.call_args.kwargs["mimeType"].endswith("wordprocessingml.document")


def test_incomplete_listing_aborts():
    service = MagicMock()
    api = service.files.return_value
    api.get.return_value.execute.return_value = entry("root", "Policies", FOLDER)
    api.list.return_value.execute.return_value = {"incompleteSearch": True, "files": []}
    with pytest.raises(OSError, match="incomplete"):
        DriveConnector("root", service=service).list_files()


def test_size_limit(tmp_path):
    (tmp_path / "sample.txt").write_bytes(b"large")
    connector = LocalConnector(tmp_path, max_bytes=2)
    with pytest.raises(FileTooLarge, match="size limit"):
        connector.read(connector.list_files()[0])


def test_drive_media_download_uses_revision_from_listing():
    from httplib2 import Response

    service = MagicMock()
    api = service.files.return_value
    api.get.return_value.execute.side_effect = [
        entry("root", "Policies", FOLDER), {"version": "2"},
    ]
    api.list.return_value.execute.return_value = {
        "files": [entry("pdf", "policy.pdf", "application/pdf")]
    }
    request = api.get_media.return_value
    request.uri = "https://example.invalid/file"
    request.headers = {}
    request._universe_domain = "googleapis.com"
    request.http.request.credentials.universe_domain = "googleapis.com"
    request.http.request.return_value = (
        Response({"status": "200", "content-length": "3"}), b"pdf"
    )
    connector = DriveConnector("root", service=service)
    item, = connector.list_files()
    with pytest.raises(OSError, match="changed"):
        connector.read(item)


def test_empty_drive_folder_response():
    service = MagicMock()
    api = service.files.return_value
    api.get.return_value.execute.return_value = entry("root", "Empty", FOLDER)
    api.list.return_value.execute.return_value = {}
    assert DriveConnector("root", service=service).list_files() == []

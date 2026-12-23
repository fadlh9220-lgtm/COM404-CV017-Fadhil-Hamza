"""Fetch the authors' original TrashNet archive (no account required)."""
from pathlib import Path
from urllib.request import urlretrieve
from zipfile import ZipFile
import hashlib

URL = "https://huggingface.co/datasets/garythung/trashnet/resolve/main/dataset-resized.zip"
archive = Path("dataset-resized.zip")
if not archive.exists():
    urlretrieve(URL, archive)
print("SHA256:", hashlib.sha256(archive.read_bytes()).hexdigest())
with ZipFile(archive) as z:
    for member in z.infolist():
        path = Path(member.filename)
        if path.parts and path.parts[0] == "dataset-resized" and path.suffix.lower() == ".jpg":
            if ".." in path.parts or path.is_absolute():
                raise ValueError("Unsafe archive path")
            z.extract(member)
print("Dataset extracted to dataset-resized/")

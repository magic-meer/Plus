import json
from dataclasses import asdict, dataclass


@dataclass
class Doc:
    id: str
    text: str
    source: str


@dataclass
class FileEntry:
    name: str
    sha256: str
    n_bytes: int


@dataclass
class Manifest:
    files: list[FileEntry]
    total_bytes: int

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False, sort_keys=True)

    @classmethod
    def from_json(cls, s: str) -> "Manifest":
        raw = json.loads(s)
        return cls([FileEntry(**f) for f in raw["files"]], raw["total_bytes"])

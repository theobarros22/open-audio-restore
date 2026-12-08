"""Versioned project persistence and source WAV verification for open-audio-restore."""
from __future__ import annotations

from dataclasses import dataclass, field, replace
import hashlib
import ctypes
import json
import os
from pathlib import Path, PureWindowsPath
import tempfile

from oar.audio_io import probe
from oar.profile import NoiseProfile
from oar.spectral import SourceFingerprint
from oar.timeline import Marker, Region, SampleSpan

PROJECT_SCHEMA_VERSION = 1
MAX_PROJECT_BYTES = 16 * 1024 * 1024
MAX_PROJECT_DEPTH = 32
MAX_OPERATIONS = 1000
MAX_MARKERS_REGIONS = 10000


class SourceSelectionRequired(ValueError):
    """The project source requires an explicit selection before it can be accessed."""


_FORBIDDEN_EXPORT_KEYS = frozenset(
    {"output_path", "output_paths", "export_path", "export_paths"}
)


def _validate_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer.")
    return value


def _validate_non_negative_int(value: object, name: str) -> int:
    number = _validate_int(value, name)
    if number < 0:
        raise ValueError(f"{name} must be a non-negative integer.")
    return number


def _assert_no_forbidden_export_keys(obj: object) -> None:
    pending = [(obj, 0)]
    while pending:
        item, depth = pending.pop()
        if isinstance(item, (dict, list, tuple)):
            if depth > MAX_PROJECT_DEPTH:
                raise ValueError("Project nesting depth exceeds limit.")
            if isinstance(item, dict):
                if _FORBIDDEN_EXPORT_KEYS.intersection(item):
                    raise ValueError("Project files must not contain export paths.")
                pending.extend((v, depth + 1) for v in item.values())
            else:
                pending.extend((v, depth + 1) for v in item)


def _default_fingerprint() -> SourceFingerprint:
    return SourceFingerprint(path="", size=0, mtime_ns=0)


@dataclass(frozen=True)
class Project:
    """Versioned restoration project referencing an immutable source WAV."""

    schema_version: int = PROJECT_SCHEMA_VERSION
    source_path: str = ""
    source_fingerprint: SourceFingerprint = field(default_factory=_default_fingerprint)
    rate_hz: int = 0
    channels: int = 0
    frames: int = 0
    selections: tuple[SampleSpan, ...] = ()
    profiles: dict[str, NoiseProfile] = field(default_factory=dict)
    operations: tuple[dict, ...] = ()
    renders: tuple[dict, ...] = ()
    markers: tuple[Marker, ...] = ()
    regions: tuple[Region, ...] = ()
    revision_id: int = field(default=1, compare=False)
    source_sha256: str | None = None

    def __post_init__(self) -> None:
        version = _validate_int(self.schema_version, "schema_version")
        if version != PROJECT_SCHEMA_VERSION:
            raise ValueError(
                f"Unsupported project schema_version {version}; "
                f"expected {PROJECT_SCHEMA_VERSION}."
            )
        if not isinstance(self.source_path, str):
            raise ValueError("source_path must be a string.")
        if not isinstance(self.source_fingerprint, SourceFingerprint):
            raise ValueError("source_fingerprint must be a SourceFingerprint.")
        _validate_non_negative_int(self.rate_hz, "rate_hz")
        _validate_non_negative_int(self.channels, "channels")
        _validate_non_negative_int(self.frames, "frames")
        if _validate_int(self.revision_id, "revision_id") <= 0:
            raise ValueError("revision_id must be a positive integer.")
        if self.source_sha256 is not None and (
            not isinstance(self.source_sha256, str)
            or len(self.source_sha256) != 64
            or any(c not in '0123456789abcdef' for c in self.source_sha256)
        ):
            raise ValueError("source_sha256 must be a lowercase SHA-256 hash or None.")
        if not isinstance(self.selections, tuple) or any(
            not isinstance(span, SampleSpan) for span in self.selections
        ):
            raise ValueError("selections must be a tuple of SampleSpan objects.")
        if not isinstance(self.profiles, dict) or any(
            not isinstance(key, str) or not isinstance(value, NoiseProfile)
            for key, value in self.profiles.items()
        ):
            raise ValueError("profiles must be a dict mapping str to NoiseProfile.")
        if not isinstance(self.operations, tuple) or any(
            not isinstance(item, dict) for item in self.operations
        ):
            raise ValueError("operations must be a tuple of dictionaries.")
        if not isinstance(self.renders, tuple) or any(
            not isinstance(item, dict) for item in self.renders
        ):
            raise ValueError("renders must be a tuple of dictionaries.")
        if not isinstance(self.markers, tuple) or any(
            not isinstance(item, Marker) for item in self.markers
        ):
            raise ValueError("markers must be a tuple of Marker objects.")
        if not isinstance(self.regions, tuple) or any(
            not isinstance(item, Region) for item in self.regions
        ):
            raise ValueError("regions must be a tuple of Region objects.")
        if len(self.operations) > MAX_OPERATIONS:
            raise ValueError("Too many operations in project.")
        if len(self.markers) + len(self.regions) > MAX_MARKERS_REGIONS:
            raise ValueError("Too many markers and regions in project.")

        seen_marker_ids: set[str] = set()
        for marker in self.markers:
            if marker.id in seen_marker_ids:
                raise ValueError(f"Duplicate marker id: {marker.id!r}.")
            seen_marker_ids.add(marker.id)

        seen_region_ids: set[str] = set()
        for region in self.regions:
            if region.id in seen_region_ids:
                raise ValueError(f"Duplicate region id: {region.id!r}.")
            seen_region_ids.add(region.id)

        if self.frames > 0:
            total_channels = self.channels if self.channels > 0 else None
            for marker in self.markers:
                marker.validate_for(self.frames)
            for region in self.regions:
                region.validate_for(self.frames, total_channels=total_channels)

        _assert_no_forbidden_export_keys(self.operations)
        _assert_no_forbidden_export_keys(self.renders)

    def with_region_added(self, region: Region) -> Project:
        """Return a new Project with the given Region appended."""
        if not isinstance(region, Region):
            raise ValueError("region must be a Region.")
        return replace(
            self,
            profiles=dict(self.profiles),
            regions=self.regions + (region,),
        )

    def with_region_renamed(self, region_id: str, new_label: str) -> Project:
        """Return a new Project with the target Region's label updated."""
        if not isinstance(region_id, str) or not region_id.strip():
            raise ValueError("region_id must be a non-empty string.")
        if not isinstance(new_label, str):
            raise ValueError("new_label must be a string.")
        found = False
        updated: list[Region] = []
        for region in self.regions:
            if region.id == region_id:
                found = True
                updated.append(replace(region, label=new_label))
            else:
                updated.append(region)
        if not found:
            raise ValueError(f"Unknown region id: {region_id!r}.")
        return replace(
            self,
            profiles=dict(self.profiles),
            regions=tuple(updated),
        )

    def with_region_deleted(self, region_id: str) -> Project:
        """Return a new Project with the target Region removed."""
        if not isinstance(region_id, str) or not region_id.strip():
            raise ValueError("region_id must be a non-empty string.")
        remaining = tuple(region for region in self.regions if region.id != region_id)
        if len(remaining) == len(self.regions):
            raise ValueError(f"Unknown region id: {region_id!r}.")
        return replace(
            self,
            profiles=dict(self.profiles),
            regions=remaining,
        )

    def with_marker_added(self, marker: Marker) -> Project:
        """Return a new Project with the given Marker appended."""
        if not isinstance(marker, Marker):
            raise ValueError("marker must be a Marker.")
        return replace(
            self,
            profiles=dict(self.profiles),
            markers=self.markers + (marker,),
        )

    def with_marker_deleted(self, marker_id: str) -> Project:
        """Return a new Project with the target Marker removed."""
        if not isinstance(marker_id, str) or not marker_id.strip():
            raise ValueError("marker_id must be a non-empty string.")
        remaining = tuple(marker for marker in self.markers if marker.id != marker_id)
        if len(remaining) == len(self.markers):
            raise ValueError(f"Unknown marker id: {marker_id!r}.")
        return replace(
            self,
            profiles=dict(self.profiles),
            markers=remaining,
        )

    def to_dict(self) -> dict:
        """Serialize the project to a JSON-compatible dictionary without export paths."""
        _assert_no_forbidden_export_keys(self.operations)
        _assert_no_forbidden_export_keys(self.renders)
        return {
            "schema_version": self.schema_version,
            "revision_id": self.revision_id,
            "source_sha256": self.source_sha256,
            "source_path": self.source_path,
            "source_fingerprint": {
                "path": self.source_fingerprint.path,
                "size": self.source_fingerprint.size,
                "mtime_ns": self.source_fingerprint.mtime_ns,
            },
            "rate_hz": self.rate_hz,
            "channels": self.channels,
            "frames": self.frames,
            "selections": [
                {
                    "start_frame": span.start_frame,
                    "end_frame": span.end_frame,
                }
                for span in self.selections
            ],
            "profiles": {
                profile_id: profile.to_dict()
                for profile_id, profile in self.profiles.items()
            },
            "operations": list(self.operations),
            "renders": list(self.renders),
            "markers": [marker.to_dict() for marker in self.markers],
            "regions": [region.to_dict() for region in self.regions],
        }

    @classmethod
    def from_dict(cls, data: dict) -> Project:
        """Validate and reconstruct a Project from a dictionary."""
        if not isinstance(data, dict):
            raise ValueError("Project data must be a dictionary.")
        _assert_no_forbidden_export_keys(data)
        if isinstance(data.get("operations"), (list, tuple)) and len(data["operations"]) > MAX_OPERATIONS:
            raise ValueError("Too many operations in project.")
        if sum(len(data.get(key, ())) for key in ("markers", "regions")
               if isinstance(data.get(key, ()), (list, tuple))) > MAX_MARKERS_REGIONS:
            raise ValueError("Too many markers and regions in project.")

        schema_version = _validate_int(data.get("schema_version"), "schema_version")
        if schema_version != PROJECT_SCHEMA_VERSION:
            raise ValueError(
                f"Unsupported project schema_version {schema_version}; "
                f"expected {PROJECT_SCHEMA_VERSION}."
            )

        source_path = data.get("source_path", "")
        if not isinstance(source_path, str):
            raise ValueError("source_path must be a string.")

        raw_fp = data.get("source_fingerprint")
        if not isinstance(raw_fp, dict):
            raise ValueError("source_fingerprint must be a dictionary.")
        fp_path = raw_fp.get("path")
        if not isinstance(fp_path, str):
            raise ValueError("source_fingerprint.path must be a string.")
        source_fingerprint = SourceFingerprint(
            path=fp_path,
            size=_validate_non_negative_int(raw_fp.get("size"), "source_fingerprint.size"),
            mtime_ns=_validate_non_negative_int(
                raw_fp.get("mtime_ns"), "source_fingerprint.mtime_ns"
            ),
        )

        rate_hz = _validate_non_negative_int(data.get("rate_hz", 0), "rate_hz")
        channels = _validate_non_negative_int(data.get("channels", 0), "channels")
        frames = _validate_non_negative_int(data.get("frames", 0), "frames")

        raw_selections = data.get("selections", ())
        if not isinstance(raw_selections, (list, tuple)):
            raise ValueError("selections must be a list.")
        selections: list[SampleSpan] = []
        for idx, item in enumerate(raw_selections):
            if not isinstance(item, dict):
                raise ValueError(f"selections[{idx}] must be a dictionary.")
            selections.append(
                SampleSpan(
                    start_frame=_validate_int(
                        item.get("start_frame"), f"selections[{idx}].start_frame"
                    ),
                    end_frame=_validate_int(
                        item.get("end_frame"), f"selections[{idx}].end_frame"
                    ),
                )
            )

        raw_profiles = data.get("profiles", {})
        if not isinstance(raw_profiles, dict):
            raise ValueError("profiles must be a dictionary.")
        profiles: dict[str, NoiseProfile] = {}
        for profile_id, raw_profile in raw_profiles.items():
            if not isinstance(profile_id, str):
                raise ValueError("Profile keys must be strings.")
            profiles[profile_id] = NoiseProfile.from_dict(raw_profile)

        raw_operations = data.get("operations", ())
        if not isinstance(raw_operations, (list, tuple)) or any(
            not isinstance(item, dict) for item in raw_operations
        ):
            raise ValueError("operations must be a list of dictionaries.")

        raw_renders = data.get("renders", ())
        if not isinstance(raw_renders, (list, tuple)) or any(
            not isinstance(item, dict) for item in raw_renders
        ):
            raise ValueError("renders must be a list of dictionaries.")

        raw_markers = data.get("markers", ())
        if not isinstance(raw_markers, (list, tuple)):
            raise ValueError("markers must be a list.")
        markers = tuple(Marker.from_dict(item) for item in raw_markers)

        raw_regions = data.get("regions", ())
        if not isinstance(raw_regions, (list, tuple)):
            raise ValueError("regions must be a list.")
        regions = tuple(Region.from_dict(item) for item in raw_regions)

        return cls(
            schema_version=schema_version,
            source_path=source_path,
            source_fingerprint=source_fingerprint,
            rate_hz=rate_hz,
            channels=channels,
            frames=frames,
            selections=tuple(selections),
            profiles=profiles,
            operations=tuple(raw_operations),
            renders=tuple(raw_renders),
            markers=markers,
            regions=regions,
            revision_id=data.get("revision_id", 1),
            source_sha256=data.get("source_sha256"),
        )


def save_project(path: Path | str, project: Project) -> Path:
    """Atomically save a Project as UTF-8 JSON via temp file + fsync + os.replace."""
    dest = Path(path)
    payload = json.dumps(project.to_dict(), indent=2) + "\n"
    if len(payload.encode("utf-8")) > MAX_PROJECT_BYTES:
        raise ValueError("Project exceeds size limit.")
    dest.parent.mkdir(parents=True, exist_ok=True)

    temp_file = None
    temp_path: Path | None = None
    try:
        temp_file = tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=dest.parent,
            prefix=".oar-proj-",
            suffix=".tmp",
            delete=False,
        )
        temp_path = Path(temp_file.name)
        temp_file.write(payload)
        temp_file.flush()
        os.fsync(temp_file.fileno())
        temp_file.close()
        temp_file = None
        os.replace(temp_path, dest)
        temp_path = None
        return dest
    except BaseException:
        if temp_file is not None:
            try:
                temp_file.close()
            except Exception:
                pass
        if temp_path is not None:
            try:
                temp_path.unlink(missing_ok=True)
            except OSError:
                pass
        raise


def load_project(path: Path | str) -> Project:
    """Load and validate a Project from a UTF-8 JSON file."""
    source = Path(path)
    with source.open("rb") as stream:
        payload = stream.read(MAX_PROJECT_BYTES + 1)
    if len(payload) > MAX_PROJECT_BYTES:
        raise ValueError("Project exceeds size limit.")
    try:
        data = json.loads(payload.decode("utf-8"))
    except RecursionError as error:
        raise ValueError("Project nesting depth exceeds limit.") from error
    return Project.from_dict(data)


def _is_remote_drive(path: Path) -> bool:
    if os.name != "nt":
        return False
    anchor = path.absolute().anchor
    if not anchor:
        return False
    return ctypes.windll.kernel32.GetDriveTypeW(str(anchor)) == 4


def _has_link_component(path: Path) -> bool:
    absolute = path.absolute()
    parts = list(reversed((absolute, *absolute.parents)))
    return any(os.path.islink(part) or os.path.isjunction(part) for part in parts)


def resolve_project_source(
    project: Project,
    candidate_path: Path | str | None = None,
) -> Path:
    """Resolve and verify the project's source WAV (or a manually relinked candidate)."""
    raw_target = candidate_path if candidate_path is not None else project.source_path
    raw = str(raw_target).replace('/', '\\')
    if raw.startswith(('\\\\.\\', '\\\\?\\', '\\??\\')):
        raise ValueError("Device namespace paths are not allowed.")
    if '://' in str(raw_target):
        raise ValueError("URL paths are not allowed.")
    windows_path = PureWindowsPath(raw)
    if windows_path.drive and not windows_path.root:
        raise ValueError("Drive-relative paths are not allowed.")
    for component in windows_path.parts[1:] if windows_path.anchor else windows_path.parts:
        stem = component.rstrip(' .').split('.', 1)[0].upper()
        if stem in {'CON', 'PRN', 'AUX', 'NUL'} or stem in {f'{prefix}{n}' for prefix in ('COM', 'LPT') for n in '123456789¹²³'}:
            raise ValueError("Device path is not allowed.")
    if candidate_path is None and raw.startswith('\\\\'):
        raise SourceSelectionRequired("Remote network source must be selected explicitly.")
    target = Path(raw_target)
    if candidate_path is None and _is_remote_drive(target):
        raise SourceSelectionRequired("Remote network source must be selected explicitly.")
    if candidate_path is None and _has_link_component(target):
        raise SourceSelectionRequired("Linked source must be selected explicitly.")
    if not str(raw_target) or not target.is_file():
        raise FileNotFoundError(f"Source WAV not found: {target}")

    info = probe(target)
    fp = SourceFingerprint.from_path(target)

    if candidate_path is None:
        if fp != project.source_fingerprint:
            raise ValueError("Source WAV changed on disk since project was saved.")
    else:
        if project.source_sha256 is None:
            raise ValueError("Cannot relink legacy project without a verified source hash.")
        if (fp.size, info.rate_hz, info.channels, info.frames) != (
            project.source_fingerprint.size,
            project.rate_hz,
            project.channels,
            project.frames,
        ):
            raise ValueError(
                "Relinked WAV does not match project source fingerprint/format."
            )

    if project.source_sha256 is not None:
        with target.open('rb') as stream:
            digest = hashlib.file_digest(stream, 'sha256').hexdigest()
        if digest != project.source_sha256:
            raise ValueError("Source WAV hash does not match project source.")
        if SourceFingerprint.from_path(target) != fp:
            raise ValueError("Source WAV changed during hash verification.")

    return target.resolve()

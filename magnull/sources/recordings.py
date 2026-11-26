"""Public RF recordings MAG_NULL can replay, and their SigMF metadata.

A recording is real RF captured earlier by someone else's receiver. It goes
through the same replay source -> spectrum -> CFAR -> bursts -> contacts path as
live IQ. Everything stated about a recording here is quoted from the dataset's
own record; nothing about the drone's radio protocol is claimed.

Files live in data/recordings/ (gitignored) and are fetched with
`python -m scripts.fetch_recording`. Each one is stored as a SigMF pair:
  <name>.sigmf-data  the original bytes, unchanged
  <name>.sigmf-meta  JSON: datatype, sample rate, centre frequency, licence,
                     authors, citation, source URL, checksum
SigMF (https://github.com/sigmf/SigMF) is the open standard for recorded IQ.
The Tampere files are already raw interleaved int16 I/Q, which SigMF calls
"ci16_le", so "converting" them only means writing the metadata file.
"""

import json
from dataclasses import dataclass
from pathlib import Path

RECORDINGS_DIR = Path("recordings")       # relative to the data directory


@dataclass(frozen=True)
class Recording:
    id: str
    name: str                 # SigMF basename inside data/recordings/
    title: str                # short label for the console
    description: str          # only what the dataset itself says
    url: str
    size_bytes: int
    md5: str
    datatype: str             # SigMF datatype of the stored samples
    sample_rate_hz: float
    centre_freq_hz: float
    duration_s: float
    dataset_title: str
    authors: tuple[str, ...]
    year: int
    doi: str
    licence: str
    licence_url: str

    @property
    def citation(self) -> str:
        """CC BY 4.0 attribution: authors, title, publisher, year, DOI, licence."""
        return (f"{', '.join(self.authors)}. \"{self.dataset_title}\". Zenodo, {self.year}. "
                f"https://doi.org/{self.doi}. Licensed under {self.licence}.")

    def data_path(self, data_dir: Path) -> Path:
        return data_dir / RECORDINGS_DIR / f"{self.name}.sigmf-data"

    def meta_path(self, data_dir: Path) -> Path:
        return data_dir / RECORDINGS_DIR / f"{self.name}.sigmf-meta"

    def sigmf_meta(self) -> dict:
        """SigMF 1.0 metadata for this recording (core fields + a magnull namespace)."""
        return {
            "global": {
                "core:datatype": self.datatype,
                "core:sample_rate": self.sample_rate_hz,
                "core:version": "1.0.0",
                "core:description": self.description,
                "core:author": ", ".join(self.authors),
                "core:license": self.licence_url,
                "core:dataset": f"{self.name}.sigmf-data",
                "magnull:source_url": self.url,
                "magnull:md5": self.md5,
                "magnull:size_bytes": self.size_bytes,
                "magnull:dataset_title": self.dataset_title,
                "magnull:doi": self.doi,
                "magnull:licence": self.licence,
                "magnull:citation": self.citation,
            },
            "captures": [{"core:sample_start": 0, "core:frequency": self.centre_freq_hz}],
            "annotations": [],
        }


# Zenodo record 4264467, v1.0.1 (https://zenodo.org/records/4264467). Size, MD5,
# sample format (16-bit signed little-endian interleaved I/Q), 120 MHz sampling at
# 2.44 GHz, 1 s per 2.4 GHz file, anechoic chamber, and the control/video split for
# the Parrot Mambo are all from that record.
TAMPERE_MAMBO_CONTROL = Recording(
    id="tampere_mambo_control_2g",
    name="tampere_parrot_mambo_control_2G",
    title="Public drone recording — Tampere, Parrot Mambo control link (2.4 GHz)",
    description=("Control-link recording of a Parrot Mambo drone, 2.4 GHz band, made in an "
                 "anechoic chamber at Tampere University (dataset file "
                 "Parrot_mambo_control_2G.bin)."),
    url="https://zenodo.org/api/records/4264467/files/Parrot_mambo_control_2G.bin/content",
    size_bytes=480_000_000,
    md5="235009c8257190ab341715fa5bc28c8c",
    datatype="ci16_le",
    sample_rate_hz=120e6,
    centre_freq_hz=2.44e9,
    duration_s=1.0,
    dataset_title="Radio-Frequency Control and Video Signal Recordings of Drones",
    authors=("Miika Vuorenmaa", "Jaakko Marin", "Mikko Heino", "Matias Turunen",
             "Taneli Riihonen"),
    year=2020,
    doi="10.5281/zenodo.4264467",
    licence="CC BY 4.0",
    licence_url="https://creativecommons.org/licenses/by/4.0/",
)

RECORDINGS = {r.id: r for r in (TAMPERE_MAMBO_CONTROL,)}


def write_sigmf_meta(rec: Recording, data_dir: Path) -> Path:
    """Write the .sigmf-meta sidecar next to the data file and return its path."""
    path = rec.meta_path(data_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(rec.sigmf_meta(), indent=2), encoding="utf-8")
    return path


def read_sigmf_meta(meta_path: Path) -> dict:
    """The fields the replay source needs from a .sigmf-meta file."""
    meta = json.loads(Path(meta_path).read_text(encoding="utf-8"))
    g, cap = meta["global"], (meta.get("captures") or [{}])[0]
    return dict(datatype=g["core:datatype"], sample_rate_hz=float(g["core:sample_rate"]),
                centre_freq_hz=float(cap.get("core:frequency", 0.0)),
                citation=g.get("magnull:citation"), description=g.get("core:description", ""))

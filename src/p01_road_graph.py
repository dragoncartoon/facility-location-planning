"""Đọc mạng đường từ tệp cục bộ và chuẩn hóa trọng số định tuyến."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import networkx as nx
import osmnx as ox


def read_road_graph(path: Path) -> nx.MultiDiGraph:
    if path.suffix.lower() not in {".graphml", ".pbf"}:
        raise ValueError("Mạng đường phải là tệp GraphML hoặc OSM PBF.")
    if not path.is_file():
        raise FileNotFoundError("Thiếu tệp mạng đường được khai báo trong paths.graph.")
    if path.suffix.lower() == ".graphml":
        return ox.load_graphml(path)

    osmium = shutil.which("osmium")
    if osmium is None:
        raise RuntimeError("Cần cài osmium để đọc OSM PBF.")
    with TemporaryDirectory() as directory:
        xml_path = Path(directory) / "road_network.osm"
        try:
            subprocess.run(
                [osmium, "cat", str(path), "-o", str(xml_path)],
                check=True,
                capture_output=True,
            )
        except subprocess.CalledProcessError:
            raise RuntimeError("Không chuyển được tệp OSM PBF sang OSM XML.") from None
        return ox.graph_from_xml(xml_path, simplify=True, retain_all=True)

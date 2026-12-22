"""Download the original UCI Superconductivty Data and verify its version."""
from pathlib import Path
from hashlib import sha256
from io import BytesIO
from urllib.request import urlopen
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
URL = "https://archive.ics.uci.edu/static/public/464/superconductivty+data.zip"
EXPECTED = {
    "train.csv": "4dfb6e3a1f6ffd969e5a5e42f093c4800d1e2a6c8b1e309f8fcd9f23d86952f3",
    "unique_m.csv": "b68ae6b55ea8581eff8b1ffba073a899db7e2d2f7f3b781bb0802f643f51e5f7",
}

def main():
    DATA.mkdir(exist_ok=True)
    missing = []
    for filename, expected in EXPECTED.items():
        path = DATA / filename
        if not path.exists():
            missing.append(filename)
        elif sha256(path.read_bytes()).hexdigest() != expected:
            raise RuntimeError(f"{path} differs from the expected UCI data. Move it aside and rerun.")
    if not missing:
        print("UCI original data verified.")
        return
    print("Downloading UCI Superconductivty Data ...", flush=True)
    with urlopen(URL, timeout=120) as response:
        archive = BytesIO(response.read())
    with ZipFile(archive) as source:
        pending = {}
        for filename in missing:
            # The official archive contains the two original CSV files.
            matches = [name for name in source.namelist() if Path(name).name == filename]
            if len(matches) != 1:
                raise RuntimeError(f"Expected one {filename} in the UCI archive.")
            content = source.read(matches[0])
            if sha256(content).hexdigest() != EXPECTED[filename]:
                raise RuntimeError(f"SHA-256 verification failed for {filename}.")
            pending[filename] = content
        for filename, content in pending.items():
            target = DATA / filename
            temporary = target.with_suffix(".csv.part")
            temporary.write_bytes(content)
            temporary.replace(target)
    print("UCI original data downloaded and verified.")

if __name__ == "__main__":
    main()

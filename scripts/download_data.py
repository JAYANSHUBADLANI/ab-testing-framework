"""Download the Hillstrom email experiment to data/hillstrom.csv."""
import hashlib
import urllib.request
from pathlib import Path

URL = (
    "http://www.minethatdata.com/"
    "Kevin_Hillstrom_MineThatData_E-MailAnalytics_DataMiningChallenge_2008.03.20.csv"
)
SHA256 = "0e5893329d8b93cefecc571777672028290ab69865718020c78c7284f291aece"
DEST = Path(__file__).resolve().parents[1] / "data" / "hillstrom.csv"


def main() -> None:
    if DEST.exists():
        content = DEST.read_bytes()
    else:
        with urllib.request.urlopen(URL, timeout=60) as response:
            content = response.read()
    if hashlib.sha256(content).hexdigest() != SHA256:
        raise SystemExit("Checksum mismatch: the file differs from the one used in the notebooks.")
    DEST.parent.mkdir(exist_ok=True)
    DEST.write_bytes(content)
    print(f"Ready: data/{DEST.name} ({len(content):,} bytes)")


if __name__ == "__main__":
    main()

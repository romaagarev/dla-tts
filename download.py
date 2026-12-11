import argparse
import json
import shutil
from pathlib import Path
from urllib.parse import urlencode, urlparse
from urllib.request import urlopen
from zipfile import ZipFile

def download(url, output):
    host = urlparse(url).hostname or ""
    if host in ("yadi.sk", "disk.yandex.ru", "disk.360.yandex.ru", "disk.yandex.com"):
        api = "https://cloud-api.yandex.net/v1/disk/public/resources/download?"
        with urlopen(api + urlencode({"public_key": url}), timeout=60) as response:
            url = json.load(response)["href"]
    output.parent.mkdir(parents=True, exist_ok=True)
    with urlopen(url, timeout=60) as response, output.open("wb") as file:
        shutil.copyfileobj(response, file)
    return output


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("resource", choices=("checkpoint", "dataset"))
    parser.add_argument("--url", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.resource == "dataset":
        archive = download(args.url, args.output / "dataset.zip")
        with ZipFile(archive) as file:
            file.extractall(args.output)
    else:
        download(args.url, args.output)
    print(args.output)


if __name__ == "__main__":
    main()

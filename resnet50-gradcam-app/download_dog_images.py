"""Download up to N images per breed from the Dog CEO API (https://dog.ceo/dog-api/)
into images/<breed>/<i>.jpg, for the first N_BREEDS breeds (alphabetical, sub-breeds
flattened as "breed-subbreed"). Uses a thread pool since this is I/O-bound.
"""
import json
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

API_BASE = "https://dog.ceo/api"
OUT_DIR = Path(__file__).parent / "images"
N_BREEDS = 100
IMAGES_PER_BREED = 100
MAX_WORKERS = 20


def get_breed_list():
    with urllib.request.urlopen(f"{API_BASE}/breeds/list/all", timeout=10) as resp:
        data = json.load(resp)["message"]
    flat = []
    for breed, subs in sorted(data.items()):
        if subs:
            for sub in sorted(subs):
                flat.append((breed, sub))
        else:
            flat.append((breed, None))
    return flat


def breed_path(breed, sub):
    return f"{breed}/{sub}" if sub else breed


def breed_name(breed, sub):
    return f"{breed}-{sub}" if sub else breed


def list_image_urls(breed, sub):
    url = f"{API_BASE}/breed/{breed_path(breed, sub)}/images"
    with urllib.request.urlopen(url, timeout=15) as resp:
        data = json.load(resp)
    return data["message"]


def download_image(url, dest, retries=3):
    if dest.exists():
        return "skipped"
    for attempt in range(1, retries + 1):
        try:
            with urllib.request.urlopen(url, timeout=15) as resp:
                dest.write_bytes(resp.read())
            return "ok"
        except Exception as e:
            if attempt == retries:
                return f"failed: {e}"


def process_breed(breed, sub):
    name = breed_name(breed, sub)
    breed_dir = OUT_DIR / name
    breed_dir.mkdir(parents=True, exist_ok=True)
    try:
        urls = list_image_urls(breed, sub)
    except Exception as e:
        return name, 0, 0, f"list failed: {e}"

    urls = urls[:IMAGES_PER_BREED]
    ok = 0
    failed = 0
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as pool:
        futures = {}
        for i, url in enumerate(urls, 1):
            ext = Path(url).suffix or ".jpg"
            dest = breed_dir / f"{i:03d}{ext}"
            futures[pool.submit(download_image, url, dest)] = dest
        for fut in as_completed(futures):
            status = fut.result()
            if status == "ok" or status == "skipped":
                ok += 1
            else:
                failed += 1
    return name, ok, len(urls), None


def main():
    OUT_DIR.mkdir(exist_ok=True)
    breeds = get_breed_list()[:N_BREEDS]
    print(f"Downloading up to {IMAGES_PER_BREED} images each for {len(breeds)} breeds into {OUT_DIR}")

    total_ok = 0
    total_wanted = 0
    breed_errors = []
    for i, (breed, sub) in enumerate(breeds, 1):
        name, ok, wanted, err = process_breed(breed, sub)
        total_ok += ok
        total_wanted += wanted
        if err:
            breed_errors.append((name, err))
            print(f"[{i}/{len(breeds)}] {name}: ERROR {err}")
        else:
            print(f"[{i}/{len(breeds)}] {name}: {ok}/{wanted} images")

    print(f"\nDone. total images downloaded/present: {total_ok} (across {len(breeds)} breeds, target {total_wanted})")
    if breed_errors:
        print("Breeds with list errors:", breed_errors)


if __name__ == "__main__":
    main()

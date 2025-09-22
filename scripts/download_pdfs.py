# File: scripts/download_pdfs.py
import os
import requests
from bs4 import BeautifulSoup

# Directory where PDFs will be saved
PDF_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "../data/pdfs"))
os.makedirs(PDF_DIR, exist_ok=True)

# Senate Hansard page containing Urdu debates
URL = "https://senate.gov.pk/en/debates.php?id=-1?id=-1&catid=186&subcatid=15&cattitle=Hansard"

def download_pdfs(limit=2):
    print("Fetching page:", URL)

    resp = requests.get(URL)
    resp.raise_for_status()

    soup = BeautifulSoup(resp.text, "html.parser")
    links = soup.find_all("a", href=True)

    count = 0
    for link in links:
        href = link["href"]
        if href.lower().endswith(".pdf"):
            # Build absolute link
            if not href.startswith("http"):
                pdf_url = "https://senate.gov.pk/" + href.lstrip("/")
            else:
                pdf_url = href

            filename = os.path.join(PDF_DIR, os.path.basename(pdf_url))

            if os.path.exists(filename):
                print("Already downloaded:", filename)
                continue

            print(" Downloading:", pdf_url)
            try:
                r = requests.get(pdf_url, stream=True)
                r.raise_for_status()
                with open(filename, "wb") as f:
                    for chunk in r.iter_content(1024):
                        f.write(chunk)
                count += 1
            except Exception as e:
                print(" Failed to download:", pdf_url, "| Error:", e)

            if count >= limit:
                break

    print("Downloaded", count, "PDF(s) to:", PDF_DIR)


if __name__ == "__main__":
    download_pdfs(limit=2)

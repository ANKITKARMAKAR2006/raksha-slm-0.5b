
import os
import re
import csv
import time
import hashlib
import urllib3
import requests
import pymupdf
from bs4 import BeautifulSoup
from urllib.parse import urljoin
from datetime import datetime, timezone

urllib3.disable_warnings()
os.makedirs("raw_docs", exist_ok=True)
os.makedirs("data", exist_ok=True)

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
}
PROVENANCE_FILE = "data/DATA_PROVENANCE.csv"

# Official MoD directory pages where live PDFs are hosted
MOD_PAGES = [
    "https://www.mod.gov.in/dod/en/defence-acquisition-procedure",
    "https://www.mod.gov.in/dod/en/annual-report",
    "https://www.mod.gov.in/documents/reports",
    "https://www.mod.gov.in/"
]

def clean_page_text(raw_text):
    cleaned_lines = []
    for line in raw_text.splitlines():
        s = line.strip()
        if not s:
            continue
        if re.fullmatch(r"[\divxlcdmIVXLCDM\-–—pagePage\s\.]+", s) and len(s) < 15:
            continue
        if re.match(r"^(defence acquisition procedure|ministry of defence|annual report|chapter\s+\d+)\s*$", s, re.I):
            continue
        if s.count("|") > 3 or s.count("...") > 2:
            continue
        cleaned_lines.append(s)

    text = " ".join(cleaned_lines)
    text = re.sub(r"(\w+)-\s+(\w+)", r"\1\2", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

def extract_clean_pdf(pdf_path):
    doc = pymupdf.open(pdf_path)
    paragraphs = []
    for page in doc:
        rect = page.rect
        clip = pymupdf.Rect(rect.x0, rect.y0 + rect.height * 0.07, rect.x1, rect.y1 - rect.height * 0.07)
        cleaned = clean_page_text(page.get_text("text", clip=clip))
        if len(cleaned) > 120:
            paragraphs.append(cleaned)
    return paragraphs

def discover_mod_pdfs():
    found_pdfs = {}
    for page_url in MOD_PAGES:
        try:
            r = requests.get(page_url, headers=HEADERS, timeout=20, verify=False)
            if r.status_code != 200:
                continue
            soup = BeautifulSoup(r.text, "html.parser")
            for a in soup.find_all("a", href=True):
                href = a["href"].strip()
                if ".pdf" in href.lower():
                    full_url = urljoin(page_url, href)
                    title = a.get_text(" ", strip=True) or os.path.basename(href)
                    if any(k in (title + href).lower() for k in ["dap", "annual", "report", "acquisition", "policy", "mod", "defence"]):
                        found_pdfs[full_url] = title[:120]
        except Exception as e:
            print(f"Note scanning {page_url}: {e}")
    return found_pdfs

def fetch_pib_bulk(max_releases=150):
    """Scans recent MoD PRID ranges on pib.gov.in to collect clean HTML releases."""
    releases = []
    # Check PRIDs around verified 2024-2026 Ministry of Defence releases
    candidate_ranges = [
        range(2246100, 2246200),
        range(2234400, 2234500),
        range(2227700, 2227820),
        range(2222550, 2222660),
        range(2215850, 2215930),
        range(2191900, 2191980),
        range(2184600, 2184680),
        range(2176640, 2176710),
    ]
    for r_range in candidate_ranges:
        for prid in r_range:
            if len(releases) >= max_releases:
                return releases
            url = f"https://www.pib.gov.in/PressReleasePage.aspx?PRID={prid}&reg=3&lang=2"
            try:
                r = requests.get(url, headers=HEADERS, timeout=8)
                if r.status_code == 200 and "Ministry of Defence" in r.text:
                    soup = BeautifulSoup(r.text, "html.parser")
                    txt = soup.get_text(" ", strip=True)
                    start = txt.find("Ministry of Defence")
                    end = txt.find("Visitor Counter")
                    if start != -1:
                        txt = txt[start : end if end != -1 else len(txt)]
                        txt = re.sub(r"\s+", " ", txt).strip()
                        if len(txt) > 500:
                            releases.append((url, txt))
            except Exception:
                pass
    return releases

def main():
    provenance = []
    all_paragraphs = []
    seen_hashes = set()

    print("Scanning mod.gov.in for live Defence PDFs...")
    pdf_links = discover_mod_pdfs()
    print(f"Found {len(pdf_links)} candidate PDF links on mod.gov.in.")

    for idx, (url, title) in enumerate(list(pdf_links.items())[:8], start=1):
        src_id = f"MOD_PDF_{idx:02d}"
        pdf_path = f"raw_docs/{src_id}.pdf"
        ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
        print(f"Downloading [{src_id}] {title}...")
        try:
            r = requests.get(url, headers=HEADERS, timeout=45, verify=False)
            if r.status_code == 200 and len(r.content) > 50000:
                with open(pdf_path, "wb") as f:
                    f.write(r.content)
                paras = extract_clean_pdf(pdf_path)
                unique_paras = []
                for p in paras:
                    h = hashlib.sha256(p.encode("utf-8")).hexdigest()
                    if h not in seen_hashes:
                        seen_hashes.add(h)
                        unique_paras.append(p)
                all_paragraphs.extend(unique_paras)
                chars = sum(len(p) for p in unique_paras)
                print(f"  -> Cleaned {len(unique_paras)} pages ({chars:,} chars)")
                provenance.append({
                    "source_id": src_id, "title": title, "url": url,
                    "downloaded_utc": ts, "licence": "Government Open Data License - India (GODL)",
                    "status": "SUCCESS", "clean_chars": chars
                })
        except Exception as e:
            print(f"  -> Failed: {e}")

    print("Collecting PIB Ministry of Defence press releases (this takes ~60s)...")
    pib_items = fetch_pib_bulk(max_releases=150)
    ts_pib = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    pib_chars = 0
    for url, p in pib_items:
        h = hashlib.sha256(p.encode("utf-8")).hexdigest()
        if h not in seen_hashes:
            seen_hashes.add(h)
            all_paragraphs.append(p)
            pib_chars += len(p)

    provenance.append({
        "source_id": "PIB_MOD_BULK", "title": f"PIB Ministry of Defence Releases ({len(pib_items)} items)",
        "url": "https://www.pib.gov.in/", "downloaded_utc": ts_pib,
        "licence": "Government Open Data License - India (GODL)",
        "status": "SUCCESS", "clean_chars": pib_chars
    })

    with open(PROVENANCE_FILE, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["source_id", "title", "url", "downloaded_utc", "licence", "status", "clean_chars"])
        writer.writeheader()
        writer.writerows(provenance)

    corpus_file = "data/clean_defence_corpus.txt"
    with open(corpus_file, "w", encoding="utf-8") as f:
        f.write("\n\n".join(all_paragraphs))

    size_mb = os.path.getsize(corpus_file) / (1024 * 1024)
    print(f"\nDONE! Total clean corpus: {size_mb:.2f} MB across {len(all_paragraphs)} clean passages.")

if __name__ == "__main__":
    main()

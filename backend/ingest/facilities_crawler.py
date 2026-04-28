import argparse
import json
import os
import re
import time
from collections import deque
from urllib.parse import urljoin, urlparse

import requests
from bs4 import BeautifulSoup

BASE_URL = "https://www.nitp.ac.in/Facilities"
ALLOWED_PREFIX = "/Facilities"
BACKEND_ROOT = os.path.dirname(os.path.dirname(__file__))
DEFAULT_OUTPUT = os.path.join(BACKEND_ROOT, "knowledge", "facilities_chunks.jsonl")


def normalize_space(text):
    return re.sub(r"\s+", " ", (text or "")).strip()


def is_facilities_url(url):
    parsed = urlparse(url)
    return parsed.netloc == "www.nitp.ac.in" and parsed.path.startswith(ALLOWED_PREFIX)


def derive_facility_slug(url):
    path_parts = [part for part in urlparse(url).path.split("/") if part]
    if len(path_parts) <= 1:
        return "facilities"
    return path_parts[1]


def extract_links(soup, current_url):
    links = set()
    for anchor in soup.find_all("a", href=True):
        href = anchor.get("href", "").strip()
        if not href or href.startswith("#"):
            continue
        absolute = urljoin(current_url, href).split("#")[0]
        if is_facilities_url(absolute):
            links.add(absolute)
    return links


def extract_table_records(url, root, title):
    records = []
    for table in root.find_all("table"):
        headers = []
        header_row = table.find("tr")
        if header_row:
            headers = [
                normalize_space(cell.get_text(" ", strip=True))
                for cell in header_row.find_all(["th", "td"])
            ]
            headers = [header for header in headers if header]

        rows = table.find_all("tr")
        for row in rows[1:] if len(rows) > 1 else rows:
            cells = [
                normalize_space(cell.get_text(" ", strip=True))
                for cell in row.find_all(["th", "td"])
            ]
            cells = [cell for cell in cells if cell]
            if not cells:
                continue

            if headers and len(headers) == len(cells):
                text = " | ".join(f"{header}: {cell}" for header, cell in zip(headers, cells))
            else:
                text = " | ".join(cells)

            if len(text) < 8:
                continue

            records.append(
                {
                    "url": url,
                    "title": title,
                    "heading": "Table Row",
                    "text": text,
                    "facility_slug": derive_facility_slug(url),
                }
            )
    return records


def extract_link_records(url, root, title):
    records = []
    for anchor in root.find_all("a", href=True):
        href = urljoin(url, anchor.get("href", "").strip()).split("#")[0]
        label = normalize_space(anchor.get_text(" ", strip=True))
        if not label or len(label) < 3:
            continue
        if href == url or href.startswith("javascript:"):
            continue
        records.append(
            {
                "url": url,
                "title": title,
                "heading": "Related Link",
                "text": f"Link label: {label} | Link: {href}",
                "facility_slug": derive_facility_slug(url),
            }
        )
    return records


def extract_facility_records(url, html):
    soup = BeautifulSoup(html, "html.parser")

    for tag in soup(["script", "style", "noscript", "svg", "footer"]):
        tag.decompose()

    title = normalize_space(soup.title.text if soup.title else "")
    root = soup.find("main") or soup.find("article") or soup.body
    if root is None:
        return []

    records = []
    records.extend(extract_table_records(url, root, title))
    records.extend(extract_link_records(url, root, title))

    current_heading = "Page"
    buffer = []
    for tag in root.find_all(["h1", "h2", "h3", "h4", "p", "li", "td", "th"]):
        text = normalize_space(tag.get_text(" ", strip=True))
        if not text:
            continue

        if tag.name in {"h1", "h2", "h3", "h4"}:
            if buffer:
                records.append(
                    {
                        "url": url,
                        "title": title,
                        "heading": current_heading,
                        "text": " ".join(buffer),
                        "facility_slug": derive_facility_slug(url),
                    }
                )
                buffer = []
            current_heading = text
            continue

        if len(text) < 15:
            continue

        lower_text = text.lower()
        noisy_fragments = [
            "loading weather data",
            "visitors:",
            "copyright",
            "quick links",
            "developed & maintained",
            "partner resources",
        ]
        if any(fragment in lower_text for fragment in noisy_fragments):
            continue

        buffer.append(text)
        if sum(len(item) for item in buffer) >= 1200:
            records.append(
                {
                    "url": url,
                    "title": title,
                    "heading": current_heading,
                    "text": " ".join(buffer),
                    "facility_slug": derive_facility_slug(url),
                }
            )
            buffer = []

    if buffer:
        records.append(
            {
                "url": url,
                "title": title,
                "heading": current_heading,
                "text": " ".join(buffer),
                "facility_slug": derive_facility_slug(url),
            }
        )

    cleaned = []
    seen = set()
    for record in records:
        text = normalize_space(record.get("text", ""))
        if len(text) < 8:
            continue
        key = (record.get("url"), record.get("heading"), text)
        if key in seen:
            continue
        seen.add(key)
        record["text"] = text
        record["facility_slug"] = record.get("facility_slug") or derive_facility_slug(record["url"])
        record["page_type"] = "facility"
        cleaned.append(record)

    return cleaned


def crawl_facilities_pages(max_pages=80, sleep_seconds=0.15, timeout=20):
    session = requests.Session()
    session.headers.update({"User-Agent": "NITPFacilitiesCrawler/1.0"})

    queue = deque([BASE_URL])
    seen_urls = set()
    all_records = []

    while queue and len(seen_urls) < max_pages:
        url = queue.popleft()
        if url in seen_urls:
            continue
        seen_urls.add(url)

        try:
            response = session.get(url, timeout=timeout)
            if response.status_code != 200:
                continue
            content_type = (response.headers.get("content-type") or "").lower()
            if "text/html" not in content_type:
                continue
            html = response.text
        except requests.RequestException:
            continue

        all_records.extend(extract_facility_records(url, html))

        soup = BeautifulSoup(html, "html.parser")
        for next_url in sorted(extract_links(soup, url)):
            if next_url not in seen_urls:
                queue.append(next_url)

        time.sleep(sleep_seconds)

    return all_records, seen_urls


def save_chunks_jsonl(records, output_path=DEFAULT_OUTPUT):
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as handle:
        for index, record in enumerate(records):
            item = dict(record)
            item["chunk_id"] = f"facility-{index + 1}"
            handle.write(json.dumps(item, ensure_ascii=False) + "\n")


def run(output_path=DEFAULT_OUTPUT, max_pages=80):
    records, urls = crawl_facilities_pages(max_pages=max_pages)
    save_chunks_jsonl(records, output_path)
    print(f"Crawled URLs: {len(urls)}")
    print(f"Saved chunks: {len(records)}")
    print(f"Output file: {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default=DEFAULT_OUTPUT)
    parser.add_argument("--max-pages", type=int, default=80)
    args = parser.parse_args()
    run(output_path=args.output, max_pages=args.max_pages)

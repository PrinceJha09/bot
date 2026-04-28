import io
import json
import os
import re
import time
import argparse
from collections import deque
from urllib.parse import urljoin, urlparse

import requests
from bs4 import BeautifulSoup

try:
    from pypdf import PdfReader
except ImportError:  # optional at import time
    PdfReader = None

BASE_URL = "https://www.nitp.ac.in/Department"
ALLOWED_PREFIX = "/Department"
BACKEND_ROOT = os.path.dirname(os.path.dirname(__file__))
DEFAULT_OUTPUT = os.path.join(BACKEND_ROOT, "knowledge", "department_chunks.jsonl")

PDF_ROW_CACHE = {}
FETCH_PDF_ROWS = True
COMMON_DEPARTMENT_SECTION_SLUGS = [
    "about",
    "mission",
    "po",
    "faculty",
    "staff",
    "researchStudents",
    "journal",
    "conference",
    "patents",
    "projects",
    "timeTable",
    "acadProgram",
    "labs",
    "syllabus",
]


def normalize_space(text):
    return re.sub(r"\s+", " ", (text or "")).strip()


def is_department_url(url):
    parsed = urlparse(url)
    return parsed.netloc == "www.nitp.ac.in" and parsed.path.startswith(ALLOWED_PREFIX)


def derive_dept_code(url):
    path_parts = [p for p in urlparse(url).path.split("/") if p]
    return path_parts[1].upper() if len(path_parts) > 1 else "GENERAL"


def derive_page_type(url):
    path_parts = [p for p in urlparse(url).path.split("/") if p]
    return path_parts[2] if len(path_parts) > 2 else "overview"


def derive_program_slug(url):
    path_parts = [p for p in urlparse(url).path.split("/") if p]
    if len(path_parts) > 3 and path_parts[2].lower() == "syllabus":
        return path_parts[3].lower()
    return ""


def extract_links(soup, current_url, allowed_prefixes=None):
    links = set()
    for a in soup.find_all("a", href=True):
        href = a.get("href", "").strip()
        if not href or href.startswith("#"):
            continue
        absolute = urljoin(current_url, href)
        absolute = absolute.split("#")[0]
        if is_department_url(absolute):
            if allowed_prefixes and not any(urlparse(absolute).path.startswith(prefix) for prefix in allowed_prefixes):
                continue
            links.add(absolute)
    return links


def discover_department_section_urls(dept_code, timeout=20):
    dept_code = (dept_code or "").upper().strip()
    if not dept_code:
        return []

    overview_url = f"https://www.nitp.ac.in/Department/{dept_code}"
    session = requests.Session()
    session.headers.update({"User-Agent": "NITPDepartmentCrawler/2.0"})

    try:
        res = session.get(overview_url, timeout=timeout)
        if res.status_code != 200:
            return []
        content_type = (res.headers.get("content-type") or "").lower()
        if "text/html" not in content_type:
            return []
    except requests.RequestException:
        return []

    soup = BeautifulSoup(res.text, "html.parser")
    allowed_prefixes = [f"/Department/{dept_code}"]
    discovered = extract_links(soup, overview_url, allowed_prefixes=allowed_prefixes)

    ordered_urls = [overview_url]
    seen = {overview_url}
    for url in sorted(discovered):
        if url not in seen:
            seen.add(url)
            ordered_urls.append(url)
    return ordered_urls


def extract_table_records(url, soup, title):
    records = []
    tables = soup.find_all("table")

    for table in tables:
        headers = []
        header_row = table.find("tr")
        if header_row:
            headers = [
                normalize_space(cell.get_text(" ", strip=True))
                for cell in header_row.find_all(["th", "td"])
            ]
            headers = [h for h in headers if h]

        for row in table.find_all("tr")[1:]:
            cells = [
                normalize_space(cell.get_text(" ", strip=True))
                for cell in row.find_all(["th", "td"])
            ]
            cells = [c for c in cells if c]
            if not cells:
                continue

            if headers and len(headers) == len(cells):
                row_map = dict(zip(headers, cells))
                sem = row_map.get("Sem / Electives") or row_map.get("Sem") or row_map.get("Semester")
                code = row_map.get("Course Code") or row_map.get("Code")
                course_title = row_map.get("Course Title") or row_map.get("Title")
                l = row_map.get("L")
                t = row_map.get("T")
                p = row_map.get("P")
                credits = row_map.get("Credits")

                parts = []
                if sem:
                    parts.append(f"Semester: {sem}")
                if code:
                    parts.append(f"Course Code: {code}")
                if course_title:
                    parts.append(f"Course: {course_title}")
                if l is not None and t is not None and p is not None:
                    parts.append(f"L-T-P: {l}-{t}-{p}")
                if credits:
                    parts.append(f"Credits: {credits}")

                text = " | ".join(parts) if parts else " | ".join(cells)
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
                    "program_slug": derive_program_slug(url),
                }
            )

    return records


def _get_col_span(class_list):
    for cls in class_list or []:
        if cls.startswith("col-span-"):
            part = cls.replace("col-span-", "").strip()
            if part.isdigit():
                return int(part)
    return 0


def extract_syllabus_grid_records(url, soup, title):
    if "/syllabus/" not in url:
        return []

    grid_cells = []
    for tag in soup.find_all(["div", "a"]):
        classes = tag.get("class") or []
        span = _get_col_span(classes)
        if span <= 0:
            continue
        text = normalize_space(tag.get_text(" ", strip=True))
        if not text:
            continue
        grid_cells.append((span, text))

    if not grid_cells:
        return []

    rows = []
    row = []
    span_sum = 0
    for span, text in grid_cells:
        row.append(text)
        span_sum += span
        if span_sum >= 12:
            rows.append(row)
            row = []
            span_sum = 0
    if row:
        rows.append(row)

    course_code_re = re.compile(r"^[A-Z]{2,}[0-9]{4,}$")
    records = []

    for r in rows:
        if len(r) < 7:
            continue

        code_idx = -1
        for i, cell in enumerate(r):
            if course_code_re.match(cell.replace(" ", "")):
                code_idx = i
                break
        if code_idx == -1:
            continue

        sem = r[code_idx - 1] if code_idx - 1 >= 0 else ""
        code = r[code_idx]
        course_title = r[code_idx + 1] if code_idx + 1 < len(r) else ""
        l = r[code_idx + 2] if code_idx + 2 < len(r) else ""
        t = r[code_idx + 3] if code_idx + 3 < len(r) else ""
        p = r[code_idx + 4] if code_idx + 4 < len(r) else ""
        credits = r[code_idx + 5] if code_idx + 5 < len(r) else ""

        parts = []
        if sem:
            parts.append(f"Semester: {sem}")
        parts.append(f"Course Code: {code}")
        if course_title:
            parts.append(f"Course: {course_title}")
        if l and t and p:
            if not (l.isdigit() and t.isdigit() and p.isdigit()):
                continue
            parts.append(f"L-T-P: {l}-{t}-{p}")
        if credits:
            if not re.match(r"^[0-9]+$", credits):
                continue
            parts.append(f"Credits: {credits}")

        text = " | ".join(parts)
        if len(text) < 16:
            continue

        records.append(
            {
                "url": url,
                "title": title,
                "heading": "Syllabus Row",
                "text": text,
                "program_slug": derive_program_slug(url),
            }
        )

    return records


def google_drive_id(file_url):
    m = re.search(r"/file/d/([^/]+)", file_url)
    if not m:
        return None
    return m.group(1)


def parse_semester_heading(line):
    text = line.upper()
    roman_map = {
        "I": 1,
        "II": 2,
        "III": 3,
        "IV": 4,
        "V": 5,
        "VI": 6,
        "VII": 7,
        "VIII": 8,
    }

    m_num = re.search(r"(\d+)\s*(ST|ND|RD|TH)?\s*SEMESTER", text)
    if m_num:
        try:
            return int(m_num.group(1))
        except ValueError:
            return None

    m_roman = re.search(r"\b(FIRST|SECOND|THIRD|FOURTH|FIFTH|SIXTH|SEVENTH|EIGHTH)\s+SEMESTER\b", text)
    if m_roman:
        word = m_roman.group(1)
        word_map = {
            "FIRST": 1,
            "SECOND": 2,
            "THIRD": 3,
            "FOURTH": 4,
            "FIFTH": 5,
            "SIXTH": 6,
            "SEVENTH": 7,
            "EIGHTH": 8,
        }
        return word_map.get(word)

    m_dash_roman = re.search(r"SEMESTER\s*[-:]\s*(I|II|III|IV|V|VI|VII|VIII)\b", text)
    if m_dash_roman:
        return roman_map.get(m_dash_roman.group(1))

    return None


def parse_syllabus_rows_from_pdf_text(text, doc_url, dept_code):
    lines = []
    for raw in (text or "").splitlines():
        line = normalize_space(raw)
        if not line:
            continue
        lines.append(line)

    rows = []
    current_sem = None
    code_re = re.compile(r"\b([A-Z]{2,6}\d{5,7}[A-Za-zxX]*)\b")
    tail_re = re.compile(
        r"^(?P<title>.+?)\s+(?P<L>\d)\s+(?P<T>\d)\s+(?P<P>\d)\s+(?P<C>\d)(?:\s+[A-Z][A-Za-z\.\- ]*)?$"
    )

    i = 0
    while i < len(lines):
        line = lines[i]

        sem = parse_semester_heading(line)
        if sem:
            current_sem = sem
            i += 1
            continue

        if any(x in line.upper() for x in ["TOTAL CREDIT", "MOOC", "OPEN ELECTIVE"]):
            i += 1
            continue

        m_code = code_re.search(line)
        if not m_code:
            i += 1
            continue

        code = m_code.group(1)
        rest = normalize_space(line[m_code.end():])

        candidate = rest
        consumed_next = False

        if not re.search(r"\b\d\s+\d\s+\d\s+\d\b", candidate) and i + 1 < len(lines):
            nxt = lines[i + 1]
            if not code_re.search(nxt):
                candidate = normalize_space(candidate + " " + nxt)
                consumed_next = True

        m_tail = tail_re.search(candidate)
        if m_tail and current_sem:
            title = normalize_space(m_tail.group("title"))
            l = m_tail.group("L")
            t = m_tail.group("T")
            p = m_tail.group("P")
            c = m_tail.group("C")

            if title and len(title) > 2:
                rows.append(
                    {
                        "url": doc_url,
                        "heading": "Syllabus Row",
                        "text": f"Semester: {current_sem} | Course Code: {code} | Course: {title} | L-T-P: {l}-{t}-{p} | Credits: {c}",
                        "dept": dept_code,
                        "page_type": "syllabus_doc",
                        "program_slug": derive_program_slug(doc_url),
                    }
                )

        i += 2 if consumed_next else 1

    return rows


def fetch_pdf_rows(file_url, dept_code):
    if not FETCH_PDF_ROWS:
        return []

    if PdfReader is None:
        return []

    file_id = google_drive_id(file_url)
    cache_key = file_id or file_url
    if cache_key in PDF_ROW_CACHE:
        return PDF_ROW_CACHE[cache_key]

    download_url = file_url
    if file_id:
        download_url = f"https://drive.google.com/uc?export=download&id={file_id}"

    try:
        res = requests.get(download_url, timeout=45)
        if res.status_code != 200:
            PDF_ROW_CACHE[cache_key] = []
            return []

        reader = PdfReader(io.BytesIO(res.content))
        pages = reader.pages[:40]
        text = "\n".join((p.extract_text() or "") for p in pages)
    except Exception:
        PDF_ROW_CACHE[cache_key] = []
        return []

    rows = parse_syllabus_rows_from_pdf_text(text, file_url, dept_code)
    PDF_ROW_CACHE[cache_key] = rows
    return rows


def extract_syllabus_document_records(page_url, soup, title):
    page_type = derive_page_type(page_url)
    if page_type not in {"syllabus", "acadProgram"} and "/syllabus/" not in page_url:
        return []

    dept_code = derive_dept_code(page_url)
    records = []

    include_keywords = [
        "syllabus",
        "curriculum",
        "course structure",
        "b.tech",
        "btech",
        "m.tech",
        "mtech",
        "mca",
        "phd",
        "dual",
        "semester",
        "program",
    ]
    exclude_keywords = [
        "pan/gst",
        "organization chart",
        "academic calendar",
        "tender",
        "recruitment",
    ]

    for a in soup.find_all("a", href=True):
        href = urljoin(page_url, a.get("href", "").strip()).split("#")[0]
        href_low = href.lower()

        is_drive = "drive.google.com/file/d/" in href_low
        is_pdf = href_low.endswith(".pdf")
        if not (is_drive or is_pdf):
            continue

        anchor_text = normalize_space(a.get_text(" ", strip=True))
        parent_text = normalize_space(a.parent.get_text(" ", strip=True)) if a.parent else ""
        context_text = normalize_space((anchor_text + " " + parent_text).strip())
        context_low = context_text.lower()

        if any(x in context_low for x in exclude_keywords):
            continue
        if not any(x in context_low for x in include_keywords):
            continue

        records.append(
            {
                "url": page_url,
                "title": title,
                "heading": "Syllabus Document",
                "text": f"Label: {anchor_text or 'View'} | Context: {context_text} | Document: {href}",
                "dept": dept_code,
                "page_type": "syllabus_doc",
                "program_slug": derive_program_slug(page_url),
            }
        )

        pdf_rows = fetch_pdf_rows(href, dept_code)
        for row in pdf_rows:
            records.append(
                {
                    "url": row["url"],
                    "title": title,
                    "heading": row["heading"],
                    "text": row["text"],
                    "dept": dept_code,
                    "page_type": "syllabus_doc",
                    "program_slug": row.get("program_slug") or derive_program_slug(row["url"]),
                }
            )

    return records


def extract_section_records(url, html):
    soup = BeautifulSoup(html, "html.parser")

    for tag in soup(["script", "style", "noscript", "svg", "footer"]):
        tag.decompose()

    title = normalize_space(soup.title.text if soup.title else "")

    content_root = soup.find("main") or soup.find("article") or soup.body
    if content_root is None:
        return []

    records = []
    records.extend(extract_table_records(url, content_root, title))
    records.extend(extract_syllabus_grid_records(url, content_root, title))
    records.extend(extract_syllabus_document_records(url, content_root, title))

    current_heading = "Page"
    buffer = []

    for tag in content_root.find_all(["h1", "h2", "h3", "h4", "p", "li", "td", "th"]):
        text = normalize_space(tag.get_text(" ", strip=True))
        if not text:
            continue

        if tag.name in {"h1", "h2", "h3", "h4"}:
            if buffer:
                chunk_text = " ".join(buffer)
                records.append(
                    {
                        "url": url,
                        "title": title,
                        "heading": current_heading,
                        "text": chunk_text,
                    }
                )
                buffer = []
            current_heading = text
            continue

        if len(text) < 20:
            continue

        lower_text = text.lower()
        noisy_fragments = [
            "about your department",
            "department menu",
            "research students",
            "journal conference patents projects",
            "people faculty staff",
        ]
        if any(f in lower_text for f in noisy_fragments):
            continue

        buffer.append(text)

        if sum(len(x) for x in buffer) >= 1200:
            chunk_text = " ".join(buffer)
            records.append(
                {
                    "url": url,
                    "title": title,
                    "heading": current_heading,
                    "text": chunk_text,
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
            }
        )

    cleaned = []
    seen = set()
    for record in records:
        key = (record["url"], record["heading"], record["text"])
        if key in seen:
            continue
        seen.add(key)

        dept_code = record.get("dept") or derive_dept_code(record["url"])
        page_type = record.get("page_type") or derive_page_type(record["url"])
        program_slug = record.get("program_slug") or derive_program_slug(record["url"])

        record["dept"] = dept_code
        record["page_type"] = page_type
        record["program_slug"] = program_slug
        cleaned.append(record)

    return cleaned


def crawl_department_pages(max_pages=400, sleep_seconds=0.15, timeout=20, seed_urls=None, allowed_prefixes=None):
    session = requests.Session()
    session.headers.update({"User-Agent": "NITPDepartmentCrawler/2.0"})

    queue = deque(seed_urls or [BASE_URL])
    seen_urls = set()
    all_records = []

    while queue and len(seen_urls) < max_pages:
        url = queue.popleft()
        if url in seen_urls:
            continue
        seen_urls.add(url)

        try:
            res = session.get(url, timeout=timeout)
            if res.status_code != 200:
                continue
            content_type = (res.headers.get("content-type") or "").lower()
            if "text/html" not in content_type:
                continue
            html = res.text
        except requests.RequestException:
            continue

        records = extract_section_records(url, html)
        all_records.extend(records)

        soup = BeautifulSoup(html, "html.parser")
        for next_url in sorted(extract_links(soup, url, allowed_prefixes=allowed_prefixes)):
            if next_url not in seen_urls:
                queue.append(next_url)

        time.sleep(sleep_seconds)

    return all_records, seen_urls


def build_department_seed_urls(dept_code, syllabus_only=False):
    dept_code = (dept_code or "").upper().strip()
    base = f"https://www.nitp.ac.in/Department/{dept_code}"

    if syllabus_only:
        return [
            f"{base}/acadProgram",
            f"{base}/syllabus",
        ]

    discovered_urls = discover_department_section_urls(dept_code)
    if discovered_urls:
        return discovered_urls

    fallback_urls = [base]
    for slug in COMMON_DEPARTMENT_SECTION_SLUGS:
        fallback_urls.append(f"{base}/{slug}")
    return fallback_urls


def build_allowed_prefixes(dept_code, syllabus_only=False):
    dept_code = (dept_code or "").upper().strip()
    base_prefix = f"/Department/{dept_code}"

    if syllabus_only:
        return [
            f"{base_prefix}/acadProgram",
            f"{base_prefix}/syllabus",
        ]

    return [base_prefix]


def save_chunks_jsonl(records, output_path=DEFAULT_OUTPUT):
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        for idx, record in enumerate(records):
            item = dict(record)
            item["chunk_id"] = f"dept-{idx + 1}"
            f.write(json.dumps(item, ensure_ascii=False) + "\n")


def run(output_path=DEFAULT_OUTPUT, dept_code=None, syllabus_only=False, max_pages=400, fetch_pdf_rows=True):
    global FETCH_PDF_ROWS
    FETCH_PDF_ROWS = fetch_pdf_rows

    seed_urls = None
    allowed_prefixes = None

    if dept_code:
        seed_urls = build_department_seed_urls(dept_code, syllabus_only=syllabus_only)
        allowed_prefixes = build_allowed_prefixes(dept_code, syllabus_only=syllabus_only)

    records, urls = crawl_department_pages(
        max_pages=max_pages,
        seed_urls=seed_urls,
        allowed_prefixes=allowed_prefixes,
    )
    save_chunks_jsonl(records, output_path)

    print(f"Crawled URLs: {len(urls)}")
    print(f"Saved chunks: {len(records)}")
    print(f"Output file: {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default=DEFAULT_OUTPUT)
    parser.add_argument("--dept", default="")
    parser.add_argument("--syllabus-only", action="store_true")
    parser.add_argument("--max-pages", type=int, default=400)
    parser.add_argument("--skip-pdf-rows", action="store_true")
    args = parser.parse_args()

    run(
        output_path=args.output,
        dept_code=args.dept or None,
        syllabus_only=args.syllabus_only,
        max_pages=args.max_pages,
        fetch_pdf_rows=not args.skip_pdf_rows,
    )

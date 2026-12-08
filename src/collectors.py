from datetime import datetime, timedelta, timezone
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
import re
from threading import Lock
import time
from typing import Any, Optional
from urllib.parse import quote_plus, urlparse

from bs4 import BeautifulSoup
from dateutil import parser as date_parser
from ddgs import DDGS
import feedparser
from pypdf import PdfReader
from trafilatura import extract

from src.config import get_logger, settings
from src.schemas import RawArticle, RegionType
from src.security import (
    canonicalize_url,
    fetch_safe_public_url,
    is_allowed_by_robots,
    is_safe_public_url,
    resolve_safe_public_url,
)

logger = get_logger(__name__)

_REGION_LOCALE: dict[str, tuple[str, str, str]] = {
    "US": ("en-US", "US", "US:en"),
    "KSA": ("en-SA", "SA", "SA:en"),
    "UAE": ("en-AE", "AE", "AE:en"),
    "India": ("en-IN", "IN", "IN:en"),
    "Japan": ("en-JP", "JP", "JP:en"),
}

_DDGS_REGION: dict[str, str] = {
    "US": "us-en",
    "KSA": "sa-en",
    "UAE": "ae-en",
    "India": "in-en",
    "Japan": "jp-en",
}
_HOST_LOCKS: dict[str, Lock] = {}
_HOST_LOCKS_GUARD = Lock()


def _host_lock(url: str) -> Lock:
    host = (urlparse(url).hostname or "").lower()
    with _HOST_LOCKS_GUARD:
        return _HOST_LOCKS.setdefault(host, Lock())


def _strip_html(raw_html: str) -> str:
    if not raw_html:
        return ""
    text = BeautifulSoup(raw_html, "html.parser").get_text(" ", strip=True)
    return re.sub(r"\s+", " ", text).strip()


def _parse_iso_date(raw_date: Optional[str]) -> str:
    today_str = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    if not raw_date:
        return ""
    try:
        dt = date_parser.parse(str(raw_date).strip())
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        else:
            dt = dt.astimezone(timezone.utc)
        parsed_str = dt.strftime("%Y-%m-%d")
        if parsed_str > today_str:
            return ""
        return parsed_str
    except Exception:
        return ""


def _build_google_rss_url(query: str, region: str) -> str:
    hl, gl, ceid = _REGION_LOCALE.get(region, ("en-US", "US", "US:en"))
    encoded_q = quote_plus(query)
    return f"https://news.google.com/rss/search?q={encoded_q}&hl={hl}&gl={gl}&ceid={ceid}"


def fetch_google_news_rss(
    competitor: dict[str, Any],
    since_date: Optional[str] = None,
    lookback_days: int = settings.baseline_lookback_days,
    max_items: int = 8,
) -> list[RawArticle]:
    """Fetches competitor news items from Google News RSS filtered by date."""
    company = competitor["name"]
    region: RegionType = competitor["region"]  # type: ignore[assignment]
    query = competitor.get("rss_query") or f'"{company}" consulting OR advisory OR strategy'

    cutoff_date = (
        since_date
        if since_date
        else (datetime.now(timezone.utc) - timedelta(days=lookback_days)).strftime("%Y-%m-%d")
    )
    rss_url = _build_google_rss_url(query, region)
    articles: list[RawArticle] = []

    try:
        feed = feedparser.parse(rss_url)
        for entry in getattr(feed, "entries", [])[: max_items * 2]:
            link = (getattr(entry, "link", "") or "").strip()
            title = _strip_html(getattr(entry, "title", "") or "")
            summary = _strip_html(getattr(entry, "summary", "") or "")
            raw_published = (
                getattr(entry, "published", None)
                or getattr(entry, "updated", None)
                or None
            )
            pub_date = _parse_iso_date(raw_published)

            if not link or not title:
                continue
            if pub_date and pub_date < cutoff_date:
                continue

            articles.append(
                RawArticle(
                    company=company,
                    region=region,
                    title=title,
                    snippet=summary[:1200] if summary else title,
                    source_url=link,
                    published_date=pub_date,
                    source_type="rss",
                )
            )
            if len(articles) >= max_items:
                break

        logger.info(
            "Google RSS fetched %d articles for company=%s region=%s (cutoff=%s)",
            len(articles),
            company,
            region,
            cutoff_date,
        )
    except Exception:
        logger.exception("Google News RSS failed for company=%s region=%s", company, region)

    return articles


def fetch_ddgs_news(
    competitor: dict[str, Any],
    since_date: Optional[str] = None,
    lookback_days: int = settings.baseline_lookback_days,
    max_items: int = 5,
) -> list[RawArticle]:
    """Fetches supplemental competitor news via DuckDuckGo (ddgs)."""
    company = competitor["name"]
    region: RegionType = competitor["region"]  # type: ignore[assignment]
    ddgs_reg = _DDGS_REGION.get(region, "wt-wt")
    cutoff_date = (
        since_date
        if since_date
        else (datetime.now(timezone.utc) - timedelta(days=lookback_days)).strftime("%Y-%m-%d")
    )

    timelimit = "m" if lookback_days <= 35 else None
    query = f'"{company}" (consulting OR advisory OR M&A OR strategy OR partner)'
    articles: list[RawArticle] = []

    try:
        raw_results = DDGS().news(
            query=query,
            region=ddgs_reg,
            safesearch="moderate",
            timelimit=timelimit,
            max_results=max_items * 2,
        )
        for item in raw_results or []:
            link = (item.get("url") or item.get("href") or "").strip()
            title = _strip_html(item.get("title") or "")
            body = _strip_html(item.get("body") or item.get("excerpt") or "")
            pub_date = _parse_iso_date(item.get("date"))

            if not link or not title:
                continue
            if pub_date and pub_date < cutoff_date:
                continue

            articles.append(
                RawArticle(
                    company=company,
                    region=region,
                    title=title,
                    snippet=body[:1200] if body else title,
                    source_url=link,
                    published_date=pub_date,
                    source_type="search",
                )
            )
            if len(articles) >= max_items:
                break

        logger.info(
            "DDGS news fetched %d articles for company=%s region=%s (cutoff=%s)",
            len(articles),
            company,
            region,
            cutoff_date,
        )
    except Exception:
        logger.exception("DDGS news search failed for company=%s region=%s", company, region)

    return articles


def fetch_safe_webpage_text(url: str, max_chars: int = 4000) -> str:
    """Safely fetches and extracts main text from a public URL after SSRF & robots checks."""
    text, _, _ = _fetch_public_article_text(url, max_chars=max_chars)
    return text


def _fetch_public_article_text(url: str, max_chars: int) -> tuple[str, str, str]:
    if not is_safe_public_url(url):
        return "", "", "BLOCKED_UNSAFE_URL"

    try:
        resolved_url = resolve_safe_public_url(url)
        if not resolved_url:
            return "", "", "RESOLUTION_FAILED"
        if not is_allowed_by_robots(resolved_url):
            return "", resolved_url, "ROBOTS_DENIED"

        with _host_lock(resolved_url):
            if settings.scrape_delay_sec > 0:
                time.sleep(settings.scrape_delay_sec)
            downloaded, final_url = fetch_safe_public_url(
                resolved_url,
                validate_url=is_allowed_by_robots,
            )
        if not downloaded:
            return "", final_url or resolved_url, "FETCH_FAILED"
        if final_url and not is_safe_public_url(final_url):
            return "", final_url, "BLOCKED_UNSAFE_REDIRECT"

        text = extract(downloaded, include_comments=False, include_tables=True) or ""
        cleaned = re.sub(r"\s+", " ", text).strip()[:max_chars]
        if not cleaned:
            return "", final_url or resolved_url, "NO_TEXT_EXTRACTED"
        return cleaned, final_url or resolved_url, "FULL_TEXT"
    except Exception:
        logger.exception("Webpage extraction failed for url=%s", url)
        return "", "", "EXTRACTION_FAILED"


def fetch_aranca_growth_page(url: str = "https://www.aranca.com/growth-advisory.php") -> Optional[str]:
    """Scrapes Aranca's live Growth Advisory page text safely."""
    extracted = fetch_safe_webpage_text(url, max_chars=6000)
    if extracted:
        logger.info("Extracted %d characters from live Aranca Growth Advisory page", len(extracted))
        return extracted
    logger.warning("Live Aranca page extraction returned empty; caller will use profile JSON fallback")
    return None


def extract_uploaded_document_text(file_name: str, file_bytes: bytes, max_chars: int = 8000) -> str:
    """Validates and extracts text from uploaded PDF, TXT, or MD documents."""
    if not file_bytes:
        raise ValueError("Uploaded file is empty.")
    if len(file_bytes) > settings.max_upload_bytes:
        raise ValueError(f"File exceeds maximum allowed size ({settings.max_upload_bytes // (1024 * 1024)} MB).")

    lower_name = file_name.lower()
    if lower_name.endswith(".pdf"):
        if not file_bytes.startswith(b"%PDF-"):
            raise ValueError("Invalid PDF header.")
        reader = PdfReader(BytesIO(file_bytes))
        pages_text = [(page.extract_text() or "") for page in reader.pages]
        text = "\n".join(pages_text)
    elif lower_name.endswith((".txt", ".md")):
        text = file_bytes.decode("utf-8", errors="replace")
    else:
        raise ValueError("Unsupported file type. Please upload a .pdf, .txt, or .md file.")

    cleaned = re.sub(r"\s+", " ", text).strip()
    if not cleaned:
        raise ValueError("No readable text could be extracted from the uploaded file.")

    logger.info("Extracted %d chars from uploaded file=%s", min(len(cleaned), max_chars), file_name)
    return cleaned[:max_chars]


def collect_competitor_articles(
    competitors: list[dict[str, Any]],
    since_date: Optional[str] = None,
    lookback_days: int = settings.baseline_lookback_days,
    max_articles: int = settings.max_articles_per_run,
) -> list[RawArticle]:
    """Collects candidate articles across active competitors using RSS and DDGS."""
    collected: list[RawArticle] = []
    seen_links: set[str] = set()

    feed_jobs = []
    with ThreadPoolExecutor(max_workers=max(1, settings.feed_fetch_workers)) as executor:
        for competitor_index, comp in enumerate(competitors):
            feed_jobs.append(
                (
                    competitor_index,
                    "rss",
                    comp,
                    executor.submit(
                        fetch_google_news_rss,
                        competitor=comp,
                        since_date=since_date,
                        lookback_days=lookback_days,
                        max_items=6,
                    ),
                )
            )
            feed_jobs.append(
                (
                    competitor_index,
                    "search",
                    comp,
                    executor.submit(
                        fetch_ddgs_news,
                        competitor=comp,
                        since_date=since_date,
                        lookback_days=lookback_days,
                        max_items=4,
                    ),
                )
            )

        feed_results: dict[tuple[int, str], list[RawArticle]] = {}
        for competitor_index, source_kind, _, future in feed_jobs:
            try:
                feed_results[(competitor_index, source_kind)] = future.result()
            except Exception:
                logger.exception("Unexpected %s feed failure competitor_index=%d", source_kind, competitor_index)
                feed_results[(competitor_index, source_kind)] = []

    for competitor_index, comp in enumerate(competitors):
        if len(collected) >= max_articles:
            logger.warning("Reached max_articles_per_run cap (%d); stopping collection.", max_articles)
            break
        rss_items = feed_results.get((competitor_index, "rss"), [])
        ddgs_items = feed_results.get((competitor_index, "search"), [])
        comp_items: list[RawArticle] = []
        for item in rss_items + ddgs_items:
            canonical_url = canonicalize_url(item.source_url)
            if not canonical_url or canonical_url in seen_links:
                continue
            seen_links.add(canonical_url)
            comp_items.append(item)
            if len(collected) + len(comp_items) >= max_articles:
                break

        collected.extend(comp_items)

    logger.info("Total raw candidate articles collected this run: %d", len(collected))
    return collected


def enrich_relevant_articles(
    gated_articles: list[tuple[RawArticle, int, bool]],
    max_fetches: int = settings.max_article_fetches_per_run,
    per_competitor_cap: int = settings.max_article_fetches_per_competitor,
) -> tuple[list[tuple[RawArticle, int, bool]], dict[str, int]]:
    """Fetches full text only for relevant articles under bounded per-run/per-company limits."""
    selected: list[tuple[RawArticle, int, bool]] = []
    counts_by_company: dict[str, int] = {}
    skipped_by_cap = 0
    fetch_slots_used = 0

    for candidate in gated_articles:
        article = candidate[0]
        company_key = article.company.casefold()
        if fetch_slots_used >= max_fetches or counts_by_company.get(company_key, 0) >= per_competitor_cap:
            skipped_by_cap += 1
            selected.append(
                (
                    article.model_copy(
                        update={
                            "original_url": article.original_url or article.source_url,
                            "extraction_status": "CAP_REACHED",
                        }
                    ),
                    candidate[1],
                    candidate[2],
                )
            )
            continue
        fetch_slots_used += 1
        counts_by_company[company_key] = counts_by_company.get(company_key, 0) + 1
        selected.append(candidate)

    fetchable = [
        (idx, item)
        for idx, (item, _, _) in enumerate(selected)
        if item.extraction_status == "PENDING"
    ]

    def fetch_one(item: RawArticle) -> RawArticle:
        text, publisher_url, status = _fetch_public_article_text(
            item.source_url,
            max_chars=settings.max_article_text_chars,
        )
        return item.model_copy(
            update={
                "original_url": item.source_url,
                "publisher_url": publisher_url or item.source_url,
                "full_text": text or None,
                "snippet": text if text else item.snippet,
                "extraction_status": status,
            }
        )

    fetched_count = 0
    with ThreadPoolExecutor(max_workers=max(1, settings.article_fetch_workers)) as executor:
        futures = {idx: executor.submit(fetch_one, item) for idx, item in fetchable}
        for idx, future in futures.items():
            item, score, gate_succeeded = selected[idx]
            try:
                selected[idx] = (future.result(), score, gate_succeeded)
                if selected[idx][0].full_text:
                    fetched_count += 1
            except Exception:
                logger.exception("Unexpected concurrent article fetch failure url=%s", item.source_url)
                selected[idx] = (
                    item.model_copy(update={"extraction_status": "FETCH_FAILED"}),
                    score,
                    gate_succeeded,
                )

    logger.info(
        "Article enrichment complete: candidates=%d fetched=%d cap_fallback=%d",
        len(selected),
        fetched_count,
        skipped_by_cap,
    )
    return selected, {
        "fetch_attempted": len(fetchable),
        "fetch_succeeded": fetched_count,
        "cap_fallback": skipped_by_cap,
    }
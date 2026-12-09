import html
import re
from datetime import datetime, timedelta, timezone
from time import sleep
from typing import Any
from urllib.parse import quote

import requests
from loguru import logger

from .base import BaseRetriever, register_retriever
from ..protocol import Paper


@register_retriever("chemrxiv")
class ChemrxivRetriever(BaseRetriever):
    """Retrieve recent chemRxiv preprints via the Crossref REST API.

    chemRxiv moved from Cambridge Open Engage to Wiley's Research Exchange platform
    in January 2026; the old ``public-api`` is gone and the new site sits behind
    Cloudflare bot protection. Every chemRxiv preprint is registered with Crossref
    under the ACS prefix ``10.26434`` within minutes of posting, with title,
    abstract, authors, affiliations and links, so Crossref is used as the source.

    chemRxiv publishes continuously rather than in daily batches, so this retriever
    keeps every record whose Crossref ``created`` timestamp (the deposit time, which
    coincides with posting) falls within the last ``lookback_hours`` hours. Crossref
    does not expose chemRxiv subject categories, so there is no category filter;
    chemRxiv volume is small (a few dozen preprints per day) and the reranker does
    the selection.
    """

    api_url = "https://api.crossref.org/prefixes/10.26434/works"
    page_size = 100
    max_pages = 20
    lookback_hours = 24
    request_headers = {
        "User-Agent": "zotero-arxiv-daily (https://github.com/TideDra/zotero-arxiv-daily)",
        "Accept": "application/json",
    }
    _version_suffix = re.compile(r"[/-]v(\d+)$", re.IGNORECASE)
    _tag = re.compile(r"<[^>]+>")

    def _get_json(self, params: dict[str, Any]) -> dict[str, Any]:
        retry_num = 10
        delay_time = 10
        for i in range(retry_num):
            try:
                response = requests.get(
                    self.api_url,
                    params=params,
                    headers=self.request_headers,
                    timeout=60,
                )
                response.raise_for_status()
                return response.json()
            except Exception as exc:
                if i == retry_num - 1:
                    raise
                logger.warning(f"Failed to retrieve papers: {exc}. Retry in {delay_time} seconds.")
                sleep(delay_time)

    @staticmethod
    def _parse_date(value: str | None) -> datetime | None:
        if not value:
            return None
        try:
            parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
        except ValueError:
            return None
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        return parsed

    def _is_new_version(self, doi: str) -> bool:
        match = self._version_suffix.search(doi)
        return match is not None and int(match.group(1)) > 1

    def _retrieve_raw_papers(self) -> list[dict[str, Any]]:
        cutoff = datetime.now(timezone.utc) - timedelta(hours=self.lookback_hours)
        include_new_versions = bool(getattr(self.retriever_config, "include_new_versions", False))

        collection = []
        for page in range(self.max_pages):
            result = self._get_json(
                {
                    "filter": f"type:posted-content,from-created-date:{cutoff.date().isoformat()}",
                    "sort": "created",
                    "order": "desc",
                    "rows": self.page_size,
                    "offset": page * self.page_size,
                }
            )
            items = result.get("message", {}).get("items", [])
            if not items:
                break
            reached_cutoff = False
            for item in items:
                created = self._parse_date(item.get("created", {}).get("date-time"))
                if created is None:
                    logger.warning(f"Skipping chemRxiv record without a valid created date: {item.get('DOI')}")
                    continue
                if created < cutoff:
                    reached_cutoff = True
                    break
                if not include_new_versions and self._is_new_version(item.get("DOI", "")):
                    continue
                collection.append(item)
            if reached_cutoff or len(items) < self.page_size:
                break

        if len(collection) == 0:
            logger.warning(f"No chemRxiv paper found in the last {self.lookback_hours} hours.")
        if self.config.executor.debug:
            collection = collection[:10]
        return collection

    @classmethod
    def _clean_text(cls, text: str | None) -> str:
        if not text:
            return ""
        text = cls._tag.sub(" ", text)
        text = html.unescape(text)
        return re.sub(r"\s+", " ", text).strip()

    @staticmethod
    def _author_name(author: dict[str, Any]) -> str:
        if author.get("name"):
            return author["name"].strip()
        return f"{author.get('given', '')} {author.get('family', '')}".strip()

    def convert_to_paper(self, raw_paper: dict[str, Any]) -> Paper | None:
        doi = raw_paper["DOI"]
        titles = raw_paper.get("title") or []
        title = self._clean_text(titles[0] if titles else "")
        if not title:
            return None
        authors = [self._author_name(a) for a in raw_paper.get("author", [])]
        authors = [a for a in authors if a]
        abstract = self._clean_text(raw_paper.get("abstract"))
        url = (raw_paper.get("resource") or {}).get("primary", {}).get("URL") or f"https://doi.org/{doi}"
        pdf_url = f"https://chemrxiv.org/doi/pdf/{doi}"
        full_text = None  # chemrxiv.org sits behind Cloudflare; do not scrape the PDF
        return Paper(
            source=self.name,
            title=title,
            authors=authors,
            abstract=abstract,
            url=url,
            pdf_url=pdf_url,
            full_text=full_text,
        )


@register_retriever("crossref")
class CrossrefJournalRetriever(BaseRetriever):
    """Search recent journal deposits for the three research topics."""

    api_url = "https://api.crossref.org/works"
    local_timezone = timezone(timedelta(hours=8))
    searches = {
        "icing": (
            "anti icing deicing aircraft wind turbine ice accretion ice detection",
            "aircraft icing sensor ice detection monitoring ice adhesion electrothermal deicing",
        ),
        "electronic_glass": (
            "electronic grade woven glass fibre cloth glass fabric printed circuit copper clad laminate",
            "glass fiber fabric yarn low dielectric glass cloth high frequency electronic substrate",
        ),
        "graphene": (
            "graphene electrothermal Joule heating deicing conductive films coatings composites",
            "graphene conductive textile yarn strain pressure temperature sensor flexible composite",
        ),
    }
    icing = re.compile(
        r"\b(?:anti[\s-]?icing|de[\s-]?icing|icephobic|ice (?:accretion|adhesion|detection|monitoring|sensing)|icing (?:detection|monitoring|sensor\w*)|(?:aircraft|wing|blade) icing)\b",
        re.IGNORECASE,
    )
    glass = re.compile(r"\b(?:glass[\s-]*(?:fib(?:er|re)s?|cloth|fabric|yarn|filament)|fibreglass|fiberglass)\b", re.IGNORECASE)
    electronics = re.compile(
        r"\b(?:printed circuit|copper[\s-]?clad|electronic[\s-]+grad\w*|electronic glass|electronic cloth|electronic packaging|low[\s-]+(?:dielectric|permittivity)|dielectric loss|pcb)\b",
        re.IGNORECASE,
    )
    graphene = re.compile(r"\b(?:graphene|rgo)\b", re.IGNORECASE)
    graphene_application = re.compile(
        r"\b(?:electrothermal|joule heat\w*|electrical heat\w*|conductive[\s-]+(?:film|textile|yarn|composite|fiber|fibre)\w*|(?:strain|pressure|temperature|ice|icing) sens\w*|de[\s-]?icing|anti[\s-]?icing)\b",
        re.IGNORECASE,
    )

    @classmethod
    def _matches_topic(cls, topic: str, text: str) -> bool:
        text = re.sub(r"[\u2010-\u2015]", "-", text)
        if topic == "icing":
            return bool(cls.icing.search(text))
        if topic == "electronic_glass":
            return bool(cls.glass.search(text) and cls.electronics.search(text))
        return bool(cls.graphene.search(text) and cls.graphene_application.search(text))

    def _retrieve_raw_papers(self) -> list[dict[str, Any]]:
        now = datetime.now(self.local_timezone)
        midnight = now.replace(hour=0, minute=0, second=0, microsecond=0)
        debug = self.config.executor.debug
        end = now if debug else midnight
        start = (midnight - timedelta(days=7 if debug else 1)).astimezone(timezone.utc)
        end_date = end.astimezone(timezone.utc).date()
        date_filter = f"type:journal-article,from-created-date:{start.date()},until-created-date:{end_date}"
        seen = set()
        papers = []
        successful_searches = 0
        for topic, queries in self.searches.items():
            topic_papers = []
            limit = 1 if debug else 8
            for query in queries:
                try:
                    response = requests.get(
                        self.api_url,
                        params={
                            "filter": date_filter,
                            "query.bibliographic": query,
                            "rows": 35,
                            "select": "DOI,title,abstract,author,created",
                        },
                        headers=ChemrxivRetriever.request_headers,
                        timeout=25,
                    )
                    response.raise_for_status()
                    items = response.json()["message"]["items"]
                except (requests.RequestException, ValueError, KeyError) as exc:
                    logger.warning(f"Crossref search failed for {topic}: {exc}")
                    continue
                successful_searches += 1
                for item in items:
                    doi = (item.get("DOI") or "").strip().lower()
                    created = ChemrxivRetriever._parse_date(item.get("created", {}).get("date-time"))
                    if not doi or doi in seen or created is None or not start <= created < end:
                        continue
                    titles = item.get("title") or []
                    title = ChemrxivRetriever._clean_text(titles[0] if titles else "")
                    abstract = ChemrxivRetriever._clean_text(item.get("abstract"))
                    if not title or not abstract or not self._matches_topic(topic, f"{title} {abstract}"):
                        continue
                    seen.add(doi)
                    topic_papers.append(item)
                    if len(topic_papers) >= limit:
                        break
                if len(topic_papers) >= limit:
                    break
            logger.info(f"Crossref matched {len(topic_papers)} papers for {topic}")
            papers.extend(topic_papers)
        if not successful_searches:
            raise RuntimeError("All Crossref topic searches failed")
        return papers

    def convert_to_paper(self, raw_paper: dict[str, Any]) -> Paper:
        return Paper(
            source=self.name,
            title=ChemrxivRetriever._clean_text(raw_paper["title"][0]),
            authors=[
                name for author in raw_paper.get("author", [])
                if (name := ChemrxivRetriever._author_name(author))
            ],
            abstract=ChemrxivRetriever._clean_text(raw_paper["abstract"]),
            url=f"https://doi.org/{quote(raw_paper['DOI'], safe='/')}",
        )

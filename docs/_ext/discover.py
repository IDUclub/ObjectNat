"""Files and tags that help search engines and AI assistants find the right page and the current function names.

For every page: ``<title>``, description, Open Graph tags and links to the other language. The title and the
description come from the ``.. meta::`` directive of the page (``:title:`` and ``:description:``, translated like
other text); a page without it, such as a notebook, is described by its first paragraph.

For the site, written next to the English pages: ``sitemap.xml`` with both languages, ``llms.txt`` (tasks and
functions, https://llmstxt.org) and ``llms-full.txt`` (all method pages with signatures and docstrings), and
redirects from the addresses of removed pages.
"""

import inspect
import json
import re
from html import escape, unescape
from pathlib import Path

from docutils import nodes
from sphinx.util import logging

import objectnat

logger = logging.getLogger(__name__)

SITE = "https://iduclub.github.io/ObjectNat/"
SOURCE = "https://github.com/IDUclub/ObjectNat"
IMAGE = "https://raw.githubusercontent.com/IDUclub/ObjectNat/assets/accessibility_isochrones_stepped_v4.png"
DESCRIPTION_LENGTH = 300
# public token of Google Search Console for the property SITE; without the tag the ownership is lost
GOOGLE_VERIFICATION = "0Uep6Vr3I-8r7WTz3JTBorFfsgREcQXDZejmQYR4mqw"

# address of a removed page -> page that replaces it
REDIRECTS = {
    "migration_1_to_2": "renamed",
    "methods/clustering": "renamed",
    "methods/examples/clustering": "methods/examples/index",
    "methods/examples/calculate_adjacency_matrix": "methods/examples/calculate_od_matrix",
    "usage/clustering": "renamed",
    "usage/coverage": "methods/coverage",
    "usage/isochrones": "methods/isochrones",
    "usage/noise": "methods/noise",
    "usage/provision": "methods/provision",
    "usage/visibility": "methods/visibility",
}


def page_url(pagename: str, language: str) -> str:
    path = "" if pagename == "index" else f"{pagename}.html"
    return f"{SITE}{'ru/' if language == 'ru' else ''}{path}"


def shorten(text: str) -> str:
    """The first whole sentences of a text that fit into a description."""
    text = " ".join(text.split())
    if text[-1:] not in ".!?":  # the paragraph introduces a list: drop its unfinished last sentence
        whole, end, _ = text.rpartition(". ")
        text = whole + "." if end else text.rstrip(":") + "."
    if len(text) <= DESCRIPTION_LENGTH:
        return text
    head = text[:DESCRIPTION_LENGTH]
    end = max(head.rfind(". "), head.rfind("; "))
    return head[: end + 1].rstrip(";") if end > 80 else head.rsplit(" ", 1)[0] + "…"


def describe(doctree) -> dict:
    """Title and description of a page: its meta directive or its first paragraph."""
    meta = {node["name"]: node["content"] for node in doctree.findall(nodes.meta) if "name" in node}
    if "description" not in meta:
        paragraphs = (p for p in doctree.findall(nodes.paragraph) if isinstance(p.parent, nodes.section))
        paragraph = next((p for p in paragraphs if not any(p.findall(nodes.image))), None)  # not a badge
        if paragraph is not None:
            meta["description"] = shorten(paragraph.astext())
            meta["generated"] = True
    return meta


def software(description: str) -> str:
    """schema.org description of the library for the main page."""
    data = {
        "@context": "https://schema.org",
        "@type": "SoftwareSourceCode",
        "name": "ObjectNat",
        "description": description,
        "url": SITE,
        "codeRepository": SOURCE,
        "programmingLanguage": "Python",
        "license": "https://opensource.org/licenses/BSD-3-Clause",
        "version": objectnat.__version__,
        "sameAs": ["https://pypi.org/project/objectnat/"],
    }
    return f'<script type="application/ld+json">{json.dumps(data, ensure_ascii=False)}</script>'


def set_base_url(_app, config):
    config.html_baseurl = page_url("index", config.language)


def add_tags(app, pagename, _templatename, context, doctree):
    if doctree is None:  # search, index and source pages
        return
    meta = describe(doctree)
    language = app.config.language
    title = meta.get("title") or unescape(re.sub("<[^>]+>", "", context.get("title", "")))
    description = meta.get("description", "")
    images = [node["uri"] for node in doctree.findall(nodes.image)]
    images = [uri for uri in images if uri.startswith("http") and not uri.endswith(".svg") and "shields.io" not in uri]
    image = images[0] if images else IMAGE
    context["pageurl"] = page_url(pagename, language)  # canonical address
    context["search_title"] = title if "ObjectNat" in title else f"{title} - ObjectNat"  # _templates/page.html

    tags = []
    if meta.get("generated"):
        tags.append(f'<meta name="description" content="{escape(description)}">')
    properties = {
        "og:type": "website",
        "og:site_name": "ObjectNat",
        "og:title": title,
        "og:description": description,
        "og:url": page_url(pagename, language),
        "og:image": image,
        "og:locale": "ru_RU" if language == "ru" else "en_US",
    }
    tags += [f'<meta property="{name}" content="{escape(value)}">' for name, value in properties.items() if value]
    tags.append('<meta name="twitter:card" content="summary_large_image">')
    for code in ("en", "ru"):
        tags.append(f'<link rel="alternate" hreflang="{code}" href="{page_url(pagename, code)}">')
    tags.append(f'<link rel="alternate" hreflang="x-default" href="{page_url(pagename, "en")}">')
    if pagename == "index":
        tags.append(f'<meta name="google-site-verification" content="{GOOGLE_VERIFICATION}">')
        tags.append(software(description))
    context["metatags"] = context.get("metatags", "") + "\n" + "\n".join(tags) + "\n"


def write_sitemap(out: Path, pages: list[str]) -> None:
    entries = []
    for page in pages:
        links = "".join(
            f'\n    <xhtml:link rel="alternate" hreflang="{code}" href="{page_url(page, code)}"/>'
            for code in ("en", "ru")
        )
        for code in ("en", "ru"):
            entries.append(f"  <url>\n    <loc>{page_url(page, code)}</loc>{links}\n  </url>")
    text = (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9" xmlns:xhtml="http://www.w3.org/1999/xhtml">\n'
        + "\n".join(entries)
        + "\n</urlset>\n"
    )
    (out / "sitemap.xml").write_text(text, encoding="utf-8")


def write_redirects(out: Path, pages: list[str]) -> None:
    for old, new in REDIRECTS.items():
        if new not in pages:
            logger.warning("redirect from %s leads to the missing page %s", old, new)
        target = page_url(new, "en")
        file = out / f"{old}.html"
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text(
            f'<!doctype html>\n<html lang="en">\n<head>\n<meta charset="utf-8">\n<title>Moved</title>\n'
            f'<link rel="canonical" href="{target}">\n<meta http-equiv="refresh" content="0; url={target}">\n'
            f'</head>\n<body><p>This page has moved to <a href="{target}">{target}</a>.</p></body>\n</html>\n',
            encoding="utf-8",
        )


def signature(name: str, value) -> str:
    try:
        text = str(inspect.signature(value))
    except (TypeError, ValueError):
        text = "(...)"
    return f"objectnat.{name}{text}"


def api_text(name: str) -> str:
    """Signature and docstring of a public object as Markdown."""
    value = getattr(objectnat, name)
    parts = [f"#### {name}\n\n```python\n{signature(name, value)}\n```\n\n{inspect.getdoc(value) or ''}"]
    if inspect.isclass(value):
        for member, item in vars(value).items():
            if member.startswith("_") or not (callable(item) or isinstance(item, (property, classmethod))):
                continue
            line = (inspect.getdoc(getattr(value, member)) or "").split("\n\n")[0]
            parts.append(f"- `{name}.{member}`: {' '.join(line.split())}")
    return "\n".join(parts)


def write_llms(app, out: Path, pages: list[str]) -> None:
    source = Path(app.srcdir)
    intro = (source / "llms.md").read_text(encoding="utf-8")
    public = {n for n in vars(objectnat) if n not in ("config", "methods") and not n.startswith("_")}
    public = {n for n in public if inspect.isclass(getattr(objectnat, n)) or callable(getattr(objectnat, n))}
    public = {n for n in public if not (inspect.isclass(v := getattr(objectnat, n)) and issubclass(v, Exception))}
    table = intro.split("## Tasks and functions")[1].split("\n## ")[0]
    named = set(re.findall(r"`(\w+)`", table))
    if named != public:
        logger.warning("llms.md: missing functions %s, unknown names %s", public - named, named - public)

    titles, descriptions = app.env.titles, {}
    for page in pages:
        descriptions[page] = describe(app.env.get_doctree(page)).get("description", "")

    def listing(prefix: str, skip=()) -> str:
        chosen = [p for p in pages if p.startswith(prefix) and p.count("/") == prefix.count("/") and p not in skip]
        return "\n".join(f"- [{titles[p].astext()}]({page_url(p, 'en')}): {descriptions[p]}" for p in chosen)

    text = (
        intro.replace("{version}", objectnat.__version__)
        .replace("{methods}", listing("methods/"))
        .replace("{examples}", listing("methods/examples/", skip=("methods/examples/index",)))
    )
    (out / "llms.txt").write_text(text, encoding="utf-8")

    full = [text]
    for page in pages:
        file = source / f"{page}.rst"
        if page == "index" or page.startswith("methods/examples") or not file.exists():
            continue
        body = file.read_text(encoding="utf-8")
        body = re.sub(r"^\.\. (?:meta|figure)::.*\n(?:[ \t]+.*\n|\n(?=[ \t]))*", "", body, flags=re.M)
        body = re.sub(
            r"^\.\. auto(?:function|class):: objectnat\.(\w+)\n(?:[ \t]+.*\n)*",
            lambda match: api_text(match.group(1)) + "\n",
            body,
            flags=re.M,
        )
        full.append(f"<!-- {page_url(page, 'en')} -->\n\n{body.strip()}\n")
    (out / "llms-full.txt").write_text("\n\n".join(full), encoding="utf-8")


def write_files(app, exception):
    if exception or app.builder.name != "html" or app.config.language != "en":
        return
    out = Path(app.outdir)
    pages = sorted(app.env.found_docs, key=lambda page: (page != "index", page))
    write_sitemap(out, pages)
    write_redirects(out, pages)
    write_llms(app, out, pages)


def setup(app):
    app.connect("config-inited", set_base_url)
    app.connect("html-page-context", add_tags)
    app.connect("build-finished", write_files)
    return {"version": "1", "parallel_read_safe": True, "parallel_write_safe": True}

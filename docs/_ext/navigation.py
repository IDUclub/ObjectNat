"""Header menu and language switch of the Shibuya theme.

The menu repeats the toctrees of the main page: entries of a toctree without a caption are plain links, a toctree
with a caption becomes a drop-down list. The titles come from the pages, so the Russian site gets a Russian menu
without a second list of names.
"""

from sphinx import addnodes


def menu(app) -> list[dict]:
    links = []
    for toctree in app.env.get_doctree(app.config.root_doc).findall(addnodes.toctree):
        pages = [
            {"title": title or app.env.titles[page].astext(), "url": page}
            for title, page in toctree["entries"]
            if page in app.env.titles
        ]
        links += [{"title": toctree["caption"], "children": pages}] if toctree.get("caption") else pages
    return links


def add_navigation(app, pagename, _templatename, context, _doctree):
    if not hasattr(app.env, "header_menu"):
        app.env.header_menu = menu(app)
    context["theme_nav_links"] = app.env.header_menu
    # the English site is the root of the output, the Russian one its ru/ subdirectory
    up = "../" * pagename.count("/")
    english, russian = (f"{up}../", up) if app.config.language == "ru" else (up, f"{up}ru/")
    context["languages"] = [("English", f"{english}%s.html", "en"), ("Русский", f"{russian}%s.html", "ru")]


def forget_menu(_app, env, _docnames):
    if hasattr(env, "header_menu"):
        del env.header_menu


def setup(app):
    app.connect("env-before-read-docs", forget_menu)
    app.connect("html-page-context", add_navigation)
    return {"version": "1", "parallel_read_safe": True, "parallel_write_safe": True}

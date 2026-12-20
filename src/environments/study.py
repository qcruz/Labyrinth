"""Shared reading room for library, web and Wikipedia pages."""
import http.client
import time
import random

from src.tools import public_search, study_library


class ReadingRoom:
    def __init__(self, catalog, online):
        self.catalog = catalog
        self.remaining = 8.0 if online else 0.
        self.calls = 4
        self.results = {}

    def remote(self, io, fn, *args):
        if not self.calls or self.remaining < .1:
            io["network"] = "offline_or_limit"
            return
        self.calls -= 1
        start = time.monotonic()
        try:
            with public_search.deadline(min(2., self.remaining)):
                result = fn(*args, min(2.,self.remaining))
            io["network"] = "ok" if result else "empty"
            return result
        except (OSError, ValueError, KeyError, IndexError, TypeError, AttributeError,
                RecursionError, AssertionError, http.client.HTTPException):
            io["network"] = "unavailable"
        finally:
            self.remaining -= time.monotonic()-start

    def submit(self, env, info, query):
        io = env._visit_io
        query = next((t for t in self.results if t.casefold()==query.casefold()),query)
        if self.results and (not query or query in self.results):
            if query:
                title = query
            elif env._pending_answers:
                _, title = env._select_option(info)
                info.pop("submit_data",None)
            else:
                title = ""
            if title not in self.results:
                env._load_environment_options()
                return env._activate_tool_output(["select","result"])
            source, tokens, url = self.results[title]
            if url:
                tokens = self.remote(io, public_search.read, url)
            if not tokens:
                env._load_environment_options()
                io["lookup"] = "failed"
                return env._activate_tool_output(["page","unavailable"])
            io.update(lookup="opened",page_title=title,page_url=url,source_type=source,
                      document=study_library.identity(title,tokens),passage_start=0)
            env._reading_tokens = tokens
            env._reading_offset = 0
            env._document = io["document"]
            self.results = {}
            env._content_options = []
            env._pending_answers = None
            env.string_buffer = []
            env._buffer_history = []
            io["response"] = " ".join(tokens[:15])
            if env._wm is not None:
                from src.world_model.byte_test import learn_input
                learn_input(env._wm, tokens[:15])
            if url or env._current_page=="web":
                env.present_web(" ".join(tokens).encode("utf8"),refresh=False)
            return env._activate_tool_output(tokens[:15])

        page = env._current_page
        local = self.catalog
        if page == "wikipedia":
            local = {k:v for k,v in local.items() if v[0]=="wikipedia"}
        online = page in ("web","wikipedia") and query.casefold().startswith("search ")
        term = query[7:].strip() if online else query
        if term.casefold()=="browse":
            hits = random.sample(list(local),min(7,len(local)))
        else:
            hits = study_library.search(local,term)
        self.results = {}
        if online and public_search.valid_query(term):
            links = self.remote(io,public_search.lookup,term,page=="wikipedia") or {}
            self.results.update({t:(page,[],url) for t,url in links.items()})
        elif online:
            io["network"] = "local_only"
        for title in hits:
            if len(self.results)<7:
                self.results.setdefault(title,(*local[title],""))
        io.update(lookup="results" if self.results else "miss",request=term[:128],
                  results=list(self.results))
        env.string_buffer = []
        env._buffer_history = []
        env._content_options = list(self.results)
        env._content_correct_idx = -1
        env._load_environment_options()
        return env._activate_tool_output((" ".join(self.results) or "no results").split())

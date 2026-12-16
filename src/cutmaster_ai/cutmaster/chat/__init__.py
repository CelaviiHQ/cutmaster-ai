"""Cutting from chat (L8-E-033 to 037).

The panel's cut pipeline makes six kinds of LLM call on API keys (director, marker agent,
themes, shot tags, boundary validation, opening detection).  From chat the host's own model
does that thinking and CutMaster supplies the deterministic parts: a paged digest of the
transcript with cut-point evidence (:mod:`digest`), a plan validator (:mod:`plan`), a report
(:mod:`report`) and a review page (:mod:`review`).  :mod:`schema` is the one documented JSON
shape of the plan and the report; :mod:`tools` registers the MCP tools and holds the only
Resolve and Deepgram calls.  Everything else here is pure: no Resolve, no network, no model.
"""

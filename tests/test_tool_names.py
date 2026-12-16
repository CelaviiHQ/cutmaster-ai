"""Tool-name length: the measurement and the guard (L10-S-060).

Measured on 2026-12-16 against the full registry: the longest bare name is 47 characters
(``cutmaster_delete_timeline_marker_by_custom_data``). Composed with the user-registered prefix
``mcp__cutmaster-ai__`` (19) the longest is 66; with the plugin prefix
``mcp__plugin_cutmaster-ai_cutmaster-ai__`` (39) it is 86, which leaves 42 characters of headroom
under Claude Code's documented 128-character limit on the composed name. The 64-character
figure is the plugin directory's rule on the bare tool name; it is not a limit on the composed
name. No tool is renamed for length. If a Claude Code build ever reports an over-length error,
shorten the plugin and server names (``cm``/``cm`` brings the longest composed name to 66).
"""

import asyncio
import os

os.environ.setdefault("CUTMASTER_SURFACE", "full")

BARE_LIMIT = 64
COMPOSED_LIMIT = 128
USER_PREFIX = "mcp__cutmaster-ai__"
PLUGIN_PREFIX = "mcp__plugin_cutmaster-ai_cutmaster-ai__"
#: A new tool must not use up the headroom a name change would need.
MIN_HEADROOM = 30


def _names():
    import cutmaster_ai  # noqa: F401
    from cutmaster_ai.config import mcp

    return sorted(t.name for t in asyncio.run(mcp.list_tools(run_middleware=False)))


def test_bare_names_fit_the_directory_rule():
    long = [n for n in _names() if len(n) > BARE_LIMIT]
    assert not long, long


def test_composed_names_fit_under_both_prefixes():
    for prefix in (USER_PREFIX, PLUGIN_PREFIX):
        long = [n for n in _names() if len(prefix + n) > COMPOSED_LIMIT]
        assert not long, (prefix, long)


def test_the_plugin_form_keeps_headroom():
    longest = max(len(PLUGIN_PREFIX + n) for n in _names())
    assert COMPOSED_LIMIT - longest >= MIN_HEADROOM, f"longest composed name is {longest}"


def test_the_prefixes_are_what_claude_code_builds():
    # mcp__<server>__<tool>, and for a plugin's server mcp__plugin_<plugin>_<server>__<tool>
    assert USER_PREFIX == "mcp__" + "cutmaster-ai" + "__"
    assert PLUGIN_PREFIX == "mcp__plugin_" + "cutmaster-ai" + "_" + "cutmaster-ai" + "__"

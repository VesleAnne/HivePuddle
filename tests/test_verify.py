"""Automatic file checks."""
import asyncio

import pytest
from conftest import needs_browser, needs_node

from hivepuddle.verify import Verifier
from hivepuddle.workspace import Workspace

GOOD_GAME = """<!doctype html>
<html><head><title>Clicker</title><style>body{font-family:sans-serif}</style></head>
<body><canvas id="c" width="300" height="200"></canvas><p id="score">0</p>
<script>
const c = document.getElementById('c'), ctx = c.getContext('2d');
let score = 0, x = 50, y = 50;
function draw() { ctx.clearRect(0, 0, 300, 200); ctx.fillRect(x, y, 30, 30); }
c.addEventListener('click', e => { score++; document.getElementById('score').textContent = score;
  x = Math.random() * 270; y = Math.random() * 170; draw(); });
draw();
</script></body></html>"""


def check(tmp_path, files: dict, target: str, mode="static"):
    ws = Workspace(tmp_path / "ws")
    for path, content in files.items():
        ws.write(path, content)
    verifier = Verifier(ws, mode=mode)

    async def go():
        try:
            return await verifier.check(target)
        finally:
            await verifier.close()

    return asyncio.run(go())


def test_python(tmp_path):
    assert check(tmp_path, {"a.py": "x = 1\n"}, "a.py").ok
    bad = check(tmp_path, {"a.py": "def f(:\n"}, "a.py")
    assert not bad.ok and "a.py:1" in bad.errors[0]


def test_python_is_not_executed(tmp_path):
    marker = tmp_path / "ran"
    assert check(tmp_path, {"a.py": f"open({str(marker)!r}, 'w')\n"}, "a.py").ok
    assert not marker.exists()


def test_json(tmp_path):
    assert check(tmp_path, {"d.json": '{"a": 1}'}, "d.json").ok
    assert not check(tmp_path, {"d.json": '{"a": }'}, "d.json").ok


def test_unknown_type_passes_with_note(tmp_path):
    result = check(tmp_path, {"notes.md": "# hi"}, "notes.md")
    assert result.ok and "no checker" in result.summary()


def test_off(tmp_path):
    assert check(tmp_path, {"a.py": "def f(:"}, "a.py", mode="off").ok


@needs_node
def test_javascript(tmp_path):
    assert check(tmp_path, {"g.js": "let a = 1;"}, "g.js").ok
    bad = check(tmp_path, {"g.js": "let a = ;"}, "g.js")
    assert not bad.ok and "SyntaxError" in bad.summary() and "g.js" in bad.summary()


@needs_node
def test_html_inline_script_syntax(tmp_path):
    assert check(tmp_path, {"index.html": GOOD_GAME}, "index.html").ok
    broken = GOOD_GAME.replace("score++;", "score++ +;")
    result = check(tmp_path, {"index.html": broken}, "index.html")
    assert not result.ok and "<script> #1" in result.summary()


def test_html_missing_and_escaping_references(tmp_path):
    page = ('<link rel="stylesheet" href="style.css"><script src="game.js"></script>'
            '<img src="../secret.png"><script src="https://cdn.example.com/x.js"></script>')
    result = check(tmp_path, {"index.html": page, "style.css": "body{}"}, "index.html")
    text = result.summary()
    assert not result.ok
    assert "missing file: game.js" in text
    assert "outside the workspace" in text
    assert "style.css" not in text and "cdn.example.com" not in text


def test_html_subfolder_reference(tmp_path):
    files = {"web/index.html": '<body><script src="js/app.js"></script></body>', "web/js/app.js": "1;"}
    assert check(tmp_path, files, "web/index.html").ok


@needs_browser
def test_browser_runtime_error(tmp_path):
    page = "<script>window.addEventListener('load', () => { undefinedFunction(); });</script>"
    result = check(tmp_path, {"index.html": page}, "index.html", mode="browser")
    assert not result.ok and "undefinedFunction" in result.summary()


@needs_browser
def test_browser_good_game_and_missing_module(tmp_path):
    assert check(tmp_path, {"index.html": GOOD_GAME}, "index.html", mode="browser").ok
    files = {"index.html": '<script type="module">import {a} from "./lib.js"; console.log(a);</script>'}
    result = check(tmp_path, files, "index.html", mode="browser")
    assert not result.ok and "HTTP 404: lib.js" in result.summary()


@needs_browser
def test_browser_multi_file_module_game(tmp_path):
    files = {"index.html": '<body><script type="module" src="main.js"></script></body>',
             "main.js": 'import {n} from "./lib.js"; document.title = String(n);',
             "lib.js": "export const n = 42;"}
    assert check(tmp_path, files, "index.html", mode="browser").ok


def test_browser_mode_without_playwright_fails_clearly(tmp_path, monkeypatch):
    import builtins
    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name.startswith("playwright"):
            raise ImportError("no playwright")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    strict = check(tmp_path, {"index.html": "<body><p>hi</p></body>"}, "index.html", mode="browser")
    assert not strict.ok and "browser check unavailable" in strict.summary()
    auto = check(tmp_path, {"index.html": "<body><p>hi</p></body>"}, "index.html", mode="auto")
    assert auto.ok and "browser check unavailable" in auto.summary()


@pytest.mark.parametrize("ref", ["#top", "data:image/png;base64,AA", "//cdn.x/y.js", "mailto:a@b"])
def test_non_local_refs_ignored(tmp_path, ref):
    assert check(tmp_path, {"index.html": f'<body><img src="{ref}"></body>'}, "index.html").ok


def test_unclosed_script_fails(tmp_path):
    result = check(tmp_path, {"index.html": "<html><body><script>\nlet a = 1;\n"}, "index.html")
    assert not result.ok and "never closed" in result.summary()


def test_browser_falls_back_to_installed_chrome(tmp_path, monkeypatch):
    """macOS 13: Playwright's own Chromium is unsupported, an installed Chrome still works."""
    import types
    pytest.importorskip("playwright")
    from hivepuddle import verify as v
    calls = []

    class FakeChromium:
        async def launch(self, **kwargs):
            calls.append(kwargs.get("channel"))
            if kwargs.get("channel") != "chrome":
                raise RuntimeError("Playwright does not support chromium on mac13")
            return types.SimpleNamespace(close=lambda: None)

    class FakePW:
        chromium = FakeChromium()

        async def stop(self):
            pass

    class Starter:
        async def start(self):
            return FakePW()

    monkeypatch.setattr("playwright.async_api.async_playwright", lambda: Starter())
    verifier = Verifier(Workspace(tmp_path / "ws"))
    assert asyncio.run(verifier._ensure_browser()) is True
    assert calls == [None, "chrome"] and verifier.browser_name == "chrome"
    verifier._server.shutdown()
    verifier._server.server_close()
    assert v.BROWSER_CHANNELS[:2] == [None, "chrome"]


def test_no_browser_at_all_is_reported(tmp_path, monkeypatch):
    pytest.importorskip("playwright")

    class FailingChromium:
        async def launch(self, **kwargs):
            raise RuntimeError("nope")

    class FakePW:
        chromium = FailingChromium()

        async def stop(self):
            pass

    class Starter:
        async def start(self):
            return FakePW()

    monkeypatch.setattr("playwright.async_api.async_playwright", lambda: Starter())
    verifier = Verifier(Workspace(tmp_path / "ws"))
    assert asyncio.run(verifier._ensure_browser()) is False
    assert "chromium: RuntimeError" in verifier._browser_unavailable
    assert "chrome: RuntimeError" in verifier._browser_unavailable


@needs_browser
def test_missing_favicon_is_not_an_error(tmp_path):
    """Real Chrome asks every page for /favicon.ico; its 404 must not fail the check."""
    page = '<!doctype html><html><head><link rel="icon" href="/favicon.ico"></head><body>ok</body></html>'
    result = check(tmp_path, {"index.html": page}, "index.html", mode="browser")
    assert result.ok, result.summary()


@needs_browser
def test_missing_local_image_still_fails_in_browser(tmp_path):
    page = '<!doctype html><html><body><img src="nope.png"></body></html>'
    result = check(tmp_path, {"index.html": page}, "index.html", mode="browser")
    assert not result.ok and "nope.png" in result.summary()


@needs_browser
def test_chrome_favicon_console_line_is_ignored(tmp_path):
    """The exact line from the 29 Oct run (installed Chrome on macOS 13)."""
    line = "Failed to load resource: the server responded with a status of 404 (File not found)"
    page = f"<!doctype html><html><body><script>console.error({line!r});</script></body></html>"
    result = check(tmp_path, {"index.html": page}, "index.html", mode="browser")
    assert result.ok, result.summary()


@needs_browser
def test_favicon_request_gets_no_404(tmp_path):
    ws = Workspace(tmp_path / "ws")
    ws.write("index.html", "<!doctype html><body>ok</body>")
    verifier = Verifier(ws, mode="browser")

    async def go():
        try:
            await verifier._ensure_browser()
            import urllib.request
            host, port = verifier._server.server_address[:2]
            with urllib.request.urlopen(f"http://{host}:{port}/favicon.ico") as resp:
                return resp.status
        finally:
            await verifier.close()

    assert asyncio.run(go()) == 204

"""Automatic checks for files agents write.

Static checks (always available, no code is executed):
  .py    -> compile()           .json -> json.loads()
  .js    -> node --check        (skipped if Node.js is not installed)
  .html  -> inline <script> blocks through node --check + local file references exist

Browser check (optional, needs `pip install playwright && playwright install chromium`):
  .html  -> served from the workspace over http://127.0.0.1, loaded in headless Chromium;
            uncaught exceptions, console errors and missing local files are reported.
"""
import asyncio
import functools
import json
import os
import re
import shutil
import tempfile
import threading
from dataclasses import dataclass, field
from html.parser import HTMLParser
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path, PurePosixPath
from typing import Literal
from urllib.parse import urlsplit

from hivepuddle.workspace import Workspace, WorkspaceError

VerifyMode = Literal["off", "static", "browser", "auto"]
TEST_TIMEOUT_MS = 20_000
# Browsers to try, in order: None = Playwright's bundled Chromium, then installed browsers.
# HIVE_BROWSER_CHANNEL=chrome forces one channel.
BROWSER_CHANNELS = ([os.environ["HIVE_BROWSER_CHANNEL"]] if os.getenv("HIVE_BROWSER_CHANNEL")
                    else [None, "chrome", "msedge"])
TEST_SUFFIX = ".test.js"
DEFAULT_TEST_PAGE = "index.html"

# Agents write browser tests as the body of an async function. These helpers are in scope.
# They are black-box on purpose: a test can be written from the goal alone, without
# knowing the implementation (clickText finds buttons by their visible label).
_TEST_HARNESS = r"""
async (src) => {
  const failures = []; let passed = 0, total = 0;
  const wait = ms => new Promise(r => setTimeout(r, ms));
  const $ = s => document.querySelector(s);
  const KEYCODES = {ArrowUp: 38, ArrowDown: 40, ArrowLeft: 37, ArrowRight: 39, Enter: 13,
                    ' ': 32, Escape: 27, w: 87, a: 65, s: 83, d: 68, p: 80};
  const press = async key => {
    for (const type of ['keydown', 'keyup']) {
      const ev = new KeyboardEvent(type, {key, bubbles: true, cancelable: true,
        code: key.length === 1 ? 'Key' + key.toUpperCase() : key});
      Object.defineProperty(ev, 'keyCode', {get: () => KEYCODES[key] || 0});
      Object.defineProperty(ev, 'which', {get: () => KEYCODES[key] || 0});
      (document.activeElement || document.body).dispatchEvent(ev);
    }
    await wait(30);
  };
  const click = async sel => {
    const el = $(sel); if (!el) throw new Error('click: no element ' + sel);
    el.click(); await wait(50);
  };
  const clickText = async label => {
    const want = label.trim().toLowerCase();
    const els = [...document.querySelectorAll(
      'button, a, [role=button], input[type=button], input[type=submit]')];
    const el = els.find(e => (e.innerText || e.value || '').trim().toLowerCase() === want)
            || els.find(e => (e.innerText || e.value || '').trim().toLowerCase().includes(want));
    if (!el) throw new Error('clickText: no button labelled "' + label + '"');
    el.click(); await wait(50);
  };
  const text = sel => { const el = $(sel); return el ? el.textContent : null; };
  const bodyText = () => document.body ? document.body.innerText : '';
  const exists = sel => !!$(sel);
  const canvasSnapshot = (sel = 'canvas') => { const c = $(sel); return c ? c.toDataURL() : null; };
  const dialogs = () => [...(window.__swarmDialogs || [])];
  const assert = (cond, msg) => {
    total++; if (cond) passed++; else failures.push(msg || 'assertion failed');
  };
  const AsyncFunction = Object.getPrototypeOf(async function () {}).constructor;
  try {
    const fn = new AsyncFunction('wait', 'press', 'click', 'clickText', 'text', 'bodyText',
                                 'exists', 'canvasSnapshot', 'dialogs', 'assert', '$', src);
    await fn(wait, press, click, clickText, text, bodyText, exists, canvasSnapshot, dialogs, assert, $);
  } catch (e) {
    failures.push('test stopped with an error: ' + (e && e.message ? e.message : e));
  }
  if (total === 0 && failures.length === 0) failures.push('the test made no assert(...) calls');
  return {passed, total, failures};
}
"""

# alert/confirm/prompt would block a headless page; record them instead.
_DIALOG_STUB = """
window.__swarmDialogs = [];
window.alert = m => { window.__swarmDialogs.push(String(m)); };
window.confirm = m => { window.__swarmDialogs.push(String(m)); return true; };
window.prompt = m => { window.__swarmDialogs.push(String(m)); return ''; };
"""


def test_page(source: str) -> str:
    """The page a test file targets: first line `// page: <path>`, else index.html."""
    match = re.match(r"\s*//\s*page:\s*(\S+)", source)
    return match.group(1) if match else DEFAULT_TEST_PAGE


@dataclass
class TestReport:
    test: str
    page: str
    passed: int = 0
    total: int = 0
    failures: list[str] = field(default_factory=list)
    skipped: str | None = None          # why the test could not run

    @property
    def ok(self) -> bool:
        return self.skipped is None and not self.failures

    def summary(self) -> str:
        if self.skipped:
            return f"{self.test} on {self.page}: not run ({self.skipped})"
        head = f"{self.test} on {self.page}: {self.passed}/{self.total} asserts passed"
        return head + ("; failed: " + " | ".join(self.failures) if self.failures else "")

# Text a model writes instead of real content: "/* ... full HTML content ... */",
# "// rest of the code", "<!-- ... -->", "omitted for brevity".
_PLACEHOLDERS = [
    re.compile(r"(/\*|//|<!--|#)\s*\.\.\.\s*(-->|\*/)?\s*$", re.M),
    re.compile(r"\.\.\.\s*(full|rest|remaining|existing|same|previous|other|more|complete)\b"
               r"[^\n]{0,40}\b(code|content|html|css|javascript|js|implementation|logic|here)\b",
               re.I),
    re.compile(r"\b(rest of (the )?(code|file|implementation)|omitted for brevity|"
               r"code goes here|implementation goes here|same as before|unchanged code)\b", re.I),
]


def find_placeholder(source: str) -> str | None:
    """Return the first line that looks like a stand-in for missing content, if any."""
    for pattern in _PLACEHOLDERS:
        match = pattern.search(source)
        if match:
            start = source.rfind("\n", 0, match.start()) + 1
            end = source.find("\n", match.end())
            return source[start:end if end != -1 else None].strip()[:120]
    return None
NODE_TIMEOUT = 15
PAGE_TIMEOUT_MS = 10_000
PAGE_SETTLE_MS = 1_000


@dataclass
class CheckResult:
    ok: bool
    checks: list[str] = field(default_factory=list)   # what actually ran
    errors: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)    # e.g. "node not found, JS not checked"

    def summary(self, limit: int = 600) -> str:
        if self.errors:
            text = "FAILED: " + " | ".join(self.errors)
        elif self.checks:
            text = "passed (" + ", ".join(self.checks) + ")"
        else:
            text = "not checked"
        if self.notes:
            text += "; note: " + "; ".join(self.notes)
        return text if len(text) <= limit else text[:limit] + "…"

    def merge(self, other: "CheckResult") -> "CheckResult":
        self.checks += other.checks
        self.errors += other.errors
        self.notes += other.notes
        self.ok = self.ok and other.ok
        return self


class _HtmlScan(HTMLParser):
    """Collects inline scripts and local resource references from an HTML page."""

    JS_TYPES = {"", "text/javascript", "application/javascript", "module"}

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.scripts: list[tuple[str, int, str]] = []  # (kind, html line, code)
        self.refs: list[str] = []
        self._kind: str | None = None
        self._line = 0
        self._buf: list[str] = []

    def handle_starttag(self, tag, attrs):
        a = {k: (v or "") for k, v in attrs}
        if tag == "script":
            if a.get("src"):
                self.refs.append(a["src"])
                return
            kind = a.get("type", "").strip().lower()
            if kind in self.JS_TYPES:
                self._kind = "module" if kind == "module" else "classic"
                self._line, self._buf = self.getpos()[0], []
        elif tag == "link" and a.get("href") and "stylesheet" in a.get("rel", "").lower():
            self.refs.append(a["href"])
        elif tag in ("img", "audio", "video", "source") and a.get("src"):
            self.refs.append(a["src"])

    def handle_endtag(self, tag):
        if tag == "script" and self._kind:
            self.scripts.append((self._kind, self._line, "".join(self._buf)))
            self._kind = None

    def handle_data(self, data):
        if self._kind:
            self._buf.append(data)

    @property
    def unclosed_script_line(self) -> int | None:
        """HTML line of a <script> that was opened but never closed (an unfinished file)."""
        return self._line if self._kind else None


def _is_local(ref: str) -> bool:
    parts = urlsplit(ref)
    return not (parts.scheme or parts.netloc or ref.startswith("#") or not parts.path)


class _QuietHandler(SimpleHTTPRequestHandler):
    def log_message(self, *args):  # keep the terminal clean
        pass

    def do_GET(self):
        # Browsers ask every site for /favicon.ico; answer "no content" instead of a 404,
        # which Chrome would report as a console error.
        if self.path.split("?")[0] == "/favicon.ico":
            self.send_response(204)
            self.end_headers()
            return
        super().do_GET()


class Verifier:
    def __init__(self, workspace: Workspace, mode: VerifyMode = "auto"):
        self.workspace = workspace
        self.mode = mode
        self.node = shutil.which("node")
        self._pw = None
        self._browser = None
        self._server: ThreadingHTTPServer | None = None
        self._browser_unavailable: str | None = None
        self.browser_name: str | None = None

    # ---------- public ----------
    async def check(self, rel: str) -> CheckResult:
        if self.mode == "off":
            return CheckResult(ok=True, notes=["verification is off"])
        rel = self.workspace.normalize(rel)
        suffix = PurePosixPath(rel).suffix.lower()
        source = self.workspace.read(rel)
        placeholder = find_placeholder(source)
        if placeholder is not None:
            return CheckResult(ok=False, checks=["placeholder scan"],
                               errors=[f"{rel} contains a placeholder instead of real content: "
                                       f"\"{placeholder}\"; write the complete content"])
        if suffix == ".py":
            return self._check_python(rel, source)
        if suffix == ".json":
            return self._check_json(source)
        if rel.endswith(TEST_SUFFIX):
            return await self._check_test_file(rel, source)
        if suffix in (".js", ".mjs", ".cjs"):
            return await self._check_js_file(rel)
        if suffix in (".html", ".htm"):
            result = await self._check_html_static(rel, source)
            if self.mode in ("browser", "auto"):
                result.merge(await self._check_html_browser(rel))
            return result
        return CheckResult(ok=True, notes=[f"no checker for {suffix or 'this file type'}"])

    async def close(self) -> None:
        if self._browser is not None:
            await self._browser.close()
            self._browser = None
        if self._pw is not None:
            await self._pw.stop()
            self._pw = None
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
            self._server = None

    # ---------- static checks ----------
    @staticmethod
    def _check_python(rel: str, source: str) -> CheckResult:
        try:
            compile(source, rel, "exec")
        except SyntaxError as exc:
            return CheckResult(ok=False, checks=["python compile"],
                               errors=[f"{rel}:{exc.lineno}: SyntaxError: {exc.msg}"])
        return CheckResult(ok=True, checks=["python compile"])

    @staticmethod
    def _check_json(source: str) -> CheckResult:
        try:
            json.loads(source)
        except json.JSONDecodeError as exc:
            return CheckResult(ok=False, checks=["json parse"],
                               errors=[f"line {exc.lineno}: {exc.msg}"])
        return CheckResult(ok=True, checks=["json parse"])

    async def _node_check(self, path: Path, label: str) -> str | None:
        """Run `node --check`; return an error message or None."""
        proc = await asyncio.create_subprocess_exec(
            self.node, "--check", str(path),
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
        try:
            _, err = await asyncio.wait_for(proc.communicate(), NODE_TIMEOUT)
        except asyncio.TimeoutError:
            proc.kill()
            return f"{label}: node --check timed out"
        if proc.returncode == 0:
            return None
        lines = [ln for ln in err.decode(errors="replace").splitlines() if ln.strip()]
        where = label
        if lines:   # node may print the resolved path (macOS: /private/var/... for /var/...)
            where = lines[0].replace(str(path.resolve()), label).replace(str(path), label)
        message = next((ln for ln in lines if "Error" in ln), lines[-1] if lines else "error")
        return f"{where} {message}".strip()

    async def _check_test_file(self, rel: str, source: str) -> CheckResult:
        """A test file is the body of an async function: check it parses as one."""
        if not self.node:
            return CheckResult(ok=True, notes=["Node.js not found, test syntax not checked"])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "test.js"
            path.write_text("(async () => {\n" + source + "\n})();\n", encoding="utf-8")
            error = await self._node_check(path, f"{rel} (line numbers +1)")
        return CheckResult(ok=error is None, checks=["test syntax"], errors=[error] if error else [])

    async def browser_available(self) -> bool:
        return self.mode != "off" and await self._ensure_browser()

    async def run_test(self, test_rel: str, page_rel: str) -> TestReport:
        """Run one agent-written test file against one page in a fresh headless page."""
        report = TestReport(test=test_rel, page=page_rel)
        if not await self.browser_available():
            report.skipped = self._browser_unavailable or "browser unavailable"
            return report
        if not self.workspace.exists(page_rel):
            report.skipped = f"{page_rel} does not exist yet"
            return report
        source = self.workspace.read(test_rel)
        host, port = self._server.server_address[:2]
        page = await self._browser.new_page()
        await page.add_init_script(_DIALOG_STUB)
        try:
            await page.goto(f"http://{host}:{port}/{page_rel}", wait_until="load",
                            timeout=PAGE_TIMEOUT_MS)
            result = await asyncio.wait_for(page.evaluate(_TEST_HARNESS, source),
                                            TEST_TIMEOUT_MS / 1000)
            report.passed, report.total = result["passed"], result["total"]
            report.failures = [str(f)[:200] for f in result["failures"]][:10]
        except asyncio.TimeoutError:
            report.failures = [f"test did not finish within {TEST_TIMEOUT_MS // 1000} s"]
        except Exception as exc:
            report.failures = [f"test could not run: {str(exc).splitlines()[0][:200]}"]
        finally:
            await page.close()
        return report

    async def _check_js_file(self, rel: str) -> CheckResult:
        if not self.node:
            return CheckResult(ok=True, notes=["Node.js not found, JavaScript not checked"])
        error = await self._node_check(self.workspace.full_path(rel), rel)
        return CheckResult(ok=error is None, checks=["node --check"],
                           errors=[error] if error else [])

    async def _check_html_static(self, rel: str, source: str) -> CheckResult:
        scan = _HtmlScan()
        try:
            scan.feed(source)
            scan.close()
        except Exception as exc:  # HTMLParser is lenient; this is a safety net
            return CheckResult(ok=False, checks=["html parse"], errors=[f"html parse: {exc}"])
        result = CheckResult(ok=True, checks=["html references"])
        if not re.search(r"<(html|body|!doctype)\b", source, re.I):
            result.ok = False
            result.errors.append(f"{rel} is not an HTML document (no <html>, <body> or <!DOCTYPE>)")
        if scan.unclosed_script_line is not None:
            result.ok = False
            result.errors.append(f"{rel}: <script> opened at line {scan.unclosed_script_line} "
                                 "is never closed (unfinished file?)")

        base = PurePosixPath(rel).parent
        for ref in scan.refs:
            if not _is_local(ref):
                continue
            target = (base / urlsplit(ref).path).as_posix()
            try:
                self.workspace.normalize(target)
            except WorkspaceError:
                result.ok = False
                result.errors.append(f"{rel} references a path outside the workspace: {ref}")
                continue
            if not self.workspace.exists(target):
                result.ok = False
                result.errors.append(f"{rel} references missing file: {ref}")

        if scan.scripts:
            if not self.node:
                result.notes.append("Node.js not found, inline scripts not checked")
            else:
                result.checks.append("inline scripts via node --check")
                with tempfile.TemporaryDirectory() as tmp:
                    for i, (kind, line, code) in enumerate(scan.scripts, 1):
                        path = Path(tmp) / f"inline{i}.{'mjs' if kind == 'module' else 'js'}"
                        path.write_text(code, encoding="utf-8")
                        label = f"{rel} <script> #{i} (starts at HTML line {line}), script line"
                        error = await self._node_check(path, label)
                        if error:
                            result.ok = False
                            result.errors.append(error)
        return result

    # ---------- browser check ----------
    async def _ensure_browser(self) -> bool:
        if self._browser is not None:
            return True
        if self._browser_unavailable:
            return False
        try:
            from playwright.async_api import async_playwright
            self._pw = await async_playwright().start()
        except Exception as exc:
            self._browser_unavailable = f"browser check unavailable ({type(exc).__name__})"
            return False
        # Playwright's own Chromium first; if it is missing or unsupported (e.g. on macOS 13),
        # fall back to a Chrome or Edge already installed on the computer.
        tried = []
        for channel in BROWSER_CHANNELS:
            try:
                self._browser = await self._pw.chromium.launch(**({"channel": channel}
                                                                   if channel else {}))
                self.browser_name = channel or "chromium"
                break
            except Exception as exc:
                tried.append(f"{channel or 'chromium'}: {type(exc).__name__}")
        if self._browser is None:
            self._browser_unavailable = "browser check unavailable (" + "; ".join(tried) + ")"
            await self._pw.stop()
            self._pw = None
            return False
        handler = functools.partial(_QuietHandler, directory=str(self.workspace.root))
        self._server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
        threading.Thread(target=self._server.serve_forever, daemon=True).start()
        return True

    async def _check_html_browser(self, rel: str) -> CheckResult:
        if not await self._ensure_browser():
            note = self._browser_unavailable or "browser check unavailable"
            if self.mode == "browser":
                return CheckResult(ok=False, errors=[note])
            return CheckResult(ok=True, notes=[note])

        host, port = self._server.server_address[:2]
        origin = f"http://{host}:{port}/"
        errors: list[str] = []

        def on_console(msg):
            if msg.type == "error":
                errors.append(f"console.error: {msg.text}")

        def on_response(resp):
            if resp.url.startswith(origin) and resp.status >= 400 \
                    and not resp.url.endswith("/favicon.ico"):
                errors.append(f"HTTP {resp.status}: {resp.url[len(origin):]}")

        page = await self._browser.new_page()
        page.on("pageerror", lambda exc: errors.append(f"uncaught exception: {exc}"))
        page.on("console", on_console)
        page.on("response", on_response)
        try:
            await page.goto(origin + rel, wait_until="load", timeout=PAGE_TIMEOUT_MS)
            await page.wait_for_timeout(PAGE_SETTLE_MS)
        except Exception as exc:
            errors.append(f"page did not load: {str(exc).splitlines()[0]}")
        finally:
            await page.close()

        unique = [e for i, e in enumerate(errors) if e not in errors[:i]]
        # Chrome's "Failed to load resource" console lines carry no file name; missing local
        # files are already reported above as "HTTP 404: <path>", so these lines are dropped.
        unique = [e for e in unique if not e.startswith("console.error: Failed to load resource")]
        return CheckResult(ok=not unique, checks=["headless browser"], errors=unique)

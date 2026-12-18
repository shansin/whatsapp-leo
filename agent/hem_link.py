"""The connection to Hem: Hermes Agent on another machine, over SSH.

Hermes' API server listens on that machine's loopback only, because reaching it
is full control of the agent. This box already holds an SSH login there, so the
API is used through a forwarded socket and files go over the same login. No port
is opened and no second secret is kept here: the API key is read when needed and
held in memory, so rotating it needs nothing done on this side.
"""

import asyncio
import contextlib
import logging
import os
import shlex

import httpx

from config import INSTANCE_GUID, runtime_dir

HEM_SSH_HOST = os.getenv("HEM_SSH_HOST", "sb-linux")
HEM_API_PORT = int(os.getenv("HEM_API_PORT", "8642"))
# Relative to the home directory there. One directory per request, in/ and out/.
HEM_REMOTE_DIR = os.getenv("HEM_REMOTE_DIR", "hermes-session-dir/whatsapp")
CONNECT_SECONDS = float(os.getenv("HEM_CONNECT_SECONDS", "25"))

_SSH = ("ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10",
        "-o", "ServerAliveInterval=15", "-o", "ServerAliveCountMax=3")


# httpx logs a line per request, and a run is polled every second or two. Leo's own
# model calls go through httpx too, so only these are dropped.
logging.getLogger("httpx").addFilter(lambda record: "http://hem/" not in record.getMessage())


class HemUnreachable(Exception):
    """Nothing answered, so nothing was started."""


class HemRefused(Exception):
    """Hermes answered and said no."""

    def __init__(self, status: int, detail: str):
        super().__init__(f"HTTP {status}: {detail[:300]}")
        self.status = status


async def _ssh(command: str, *, stdin=None, stdout=asyncio.subprocess.PIPE, timeout=60) -> bytes:
    """Run one command there. ``command`` must already be quoted for a shell."""
    proc = await asyncio.create_subprocess_exec(
        *_SSH, HEM_SSH_HOST, command,
        stdin=stdin if stdin is not None else asyncio.subprocess.DEVNULL,
        stdout=stdout, stderr=asyncio.subprocess.PIPE,
    )
    try:
        out, err = await asyncio.wait_for(proc.communicate(), timeout)
    except (TimeoutError, asyncio.CancelledError):
        with contextlib.suppress(ProcessLookupError):
            proc.kill()
        await proc.wait()
        raise
    if proc.returncode == 255:  # ssh's own failure, never the command's
        raise HemUnreachable(err.decode(errors="replace").strip()[:300])
    if proc.returncode != 0:
        raise OSError(f"ssh command failed: {err.decode(errors='replace').strip()[:300]}")
    return out or b""


class HemLink:
    """A forwarded socket, opened for the first request and closed after the last."""

    def __init__(self):
        self._users = 0
        self._lock = asyncio.Lock()
        self._proc: asyncio.subprocess.Process | None = None
        self._client: httpx.AsyncClient | None = None
        self._key = ""
        self._socket = os.path.join(runtime_dir(), f"whatsapp-leo-{INSTANCE_GUID}-hem.sock")

    async def __aenter__(self) -> "HemLink":
        async with self._lock:
            self._users += 1
        return self

    async def __aexit__(self, *exc) -> None:
        async with self._lock:
            self._users -= 1
            if not self._users:
                await self._close()

    async def _close(self) -> None:
        client, self._client = self._client, None
        proc, self._proc = self._proc, None
        if client:
            await client.aclose()
        if proc and proc.returncode is None:
            with contextlib.suppress(ProcessLookupError):
                proc.terminate()
            await proc.wait()

    async def _connected(self) -> httpx.AsyncClient:
        """The client, with a tunnel under it that is known to be up."""
        async with self._lock:
            if self._client and self._proc and self._proc.returncode is None:
                return self._client
            await self._close()
            self._proc = await asyncio.create_subprocess_exec(
                *_SSH, "-N", "-o", "ExitOnForwardFailure=yes", "-o", "StreamLocalBindUnlink=yes",
                "-o", "StreamLocalBindMask=0177",
                "-L", f"{self._socket}:127.0.0.1:{HEM_API_PORT}", HEM_SSH_HOST,
                stdin=asyncio.subprocess.DEVNULL, stdout=asyncio.subprocess.DEVNULL,
                stderr=asyncio.subprocess.DEVNULL,
            )
            self._client = httpx.AsyncClient(
                transport=httpx.AsyncHTTPTransport(uds=self._socket),
                base_url="http://hem", timeout=30,
            )
            deadline = asyncio.get_running_loop().time() + CONNECT_SECONDS
            while asyncio.get_running_loop().time() < deadline:
                if self._proc.returncode is not None:
                    break
                with contextlib.suppress(httpx.HTTPError):
                    if (await self._client.get("/health", timeout=5)).status_code == 200:
                        return self._client
                await asyncio.sleep(0.25)
            await self._close()
            raise HemUnreachable("Hermes' API did not answer")

    async def call(self, method: str, path: str, body=None, headers=None) -> dict:
        """One authenticated API call.

        Raises HemUnreachable when there was no answer, which for a POST means
        it may still have arrived: only repeat one that carries an
        Idempotency-Key.
        """
        for attempt in (1, 2):
            client = await self._connected()
            if not self._key:
                self._key = (await _ssh(
                    "sed -n 's/^API_SERVER_KEY=//p' ~/.hermes/.env | tail -n 1"
                )).decode().strip()
            try:
                response = await client.request(
                    method, path, json=body,
                    headers={"Authorization": f"Bearer {self._key}", **(headers or {})},
                )
            except httpx.HTTPError as e:
                raise HemUnreachable(f"{type(e).__name__}: {e}") from e
            if response.status_code == 401 and attempt == 1:
                self._key = ""  # rotated since it was read
                continue
            if response.status_code >= 400:
                raise HemRefused(response.status_code, response.text)
            return response.json()
        raise AssertionError("unreachable")

    # ── Files ────────────────────────────────────────────────────────────────

    async def make_request_dir(self, name: str) -> str:
        """Create a request's in/ and out/ there. Returns its absolute path."""
        out = await _ssh(
            f"umask 077; d=\"$HOME\"/{shlex.quote(HEM_REMOTE_DIR)}/{shlex.quote(name)}; "
            'mkdir -p "$d/in" "$d/out" && printf %s "$d"'
        )
        return out.decode()

    async def put(self, local: str, remote: str) -> None:
        with open(local, "rb") as source:
            await _ssh(f"umask 077; cat > {shlex.quote(remote)}", stdin=source, timeout=300)

    async def list_files(self, remote_dir: str) -> list[tuple[str, int]]:
        """(name, size) of the regular files directly in a directory.

        ``-type f`` is the point: a symlink left there could name any file.
        """
        out = await _ssh(
            f"find {shlex.quote(remote_dir)} -maxdepth 1 -type f ! -name '.*' "
            "-printf '%s %f\\0'"
        )
        files = []
        for entry in out.decode(errors="replace").split("\0"):
            size, _, name = entry.partition(" ")
            if name:
                files.append((name, int(size)))
        return sorted(files)

    async def get(self, remote: str, local: str) -> None:
        with open(local, "wb") as target:
            await _ssh(f"cat {shlex.quote(remote)}", stdout=target, timeout=300)


link = HemLink()

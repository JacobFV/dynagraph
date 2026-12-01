"""Production HTTP/JSON control-plane & telemetry server for MES/SCADA integration."""
from __future__ import annotations

import json
import threading
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Optional

from physmem.memory import PrivilegedInputError
from physmem.schema import Prop, Provenance

from .runtime import FactoryCell
from .safety import SafetyViolationError


class FactoryAPIServer:
    """Thread-safe HTTP/JSON server exposing workcell control, telemetry, and live belief queries.

    Uses Python stdlib `ThreadingHTTPServer` so deployment requires zero extra web dependencies.
    """

    def __init__(self, cell: FactoryCell, host: str = "127.0.0.1", port: int = 8080):
        self.cell = cell
        self.host = host
        self.port = int(port)
        self._lock = threading.RLock()
        self._httpd: Optional[ThreadingHTTPServer] = None
        self._thread: Optional[threading.Thread] = None

    def _make_handler(self):
        server_ref = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return  # keep stdout clean; telemetry logs structured JSONL

            def _send(self, code: int, payload: dict[str, Any]) -> None:
                body = json.dumps(payload, default=str).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def _read_json(self) -> dict[str, Any]:
                length = int(self.headers.get("Content-Length", "0") or 0)
                if length <= 0:
                    return {}
                raw = self.rfile.read(length)
                return json.loads(raw.decode("utf-8"))

            def do_GET(self) -> None:  # noqa: N802
                path = self.path.split("?", 1)[0]
                with server_ref._lock:
                    if path == "/health":
                        h = server_ref.cell.driver.health()
                        ok = h.ok and not server_ref.cell.safety.estop_latched
                        self._send(
                            HTTPStatus.OK if ok else HTTPStatus.SERVICE_UNAVAILABLE,
                            {"ok": ok, "state": server_ref.cell.safety.state.value, "driver": h.__dict__},
                        )
                    elif path == "/status":
                        self._send(HTTPStatus.OK, server_ref.cell.status())
                    elif path == "/belief":
                        self._send(HTTPStatus.OK, server_ref.cell.memory.snapshot())
                    elif path == "/metrics":
                        self._send(HTTPStatus.OK, server_ref.cell.status()["metrics"])
                    elif path == "/audit":
                        self._send(HTTPStatus.OK, {"audit": server_ref.cell.safety.audit[-200:]})
                    else:
                        self._send(HTTPStatus.NOT_FOUND, {"error": f"Unknown endpoint {path}"})

            def do_POST(self) -> None:  # noqa: N802
                path = self.path.split("?", 1)[0]
                try:
                    body = self._read_json()
                except Exception as exc:  # noqa: BLE001
                    self._send(HTTPStatus.BAD_REQUEST, {"error": f"Invalid JSON: {exc}"})
                    return

                with server_ref._lock:
                    try:
                        if path == "/preflight":
                            res = server_ref.cell.preflight()
                            self._send(HTTPStatus.OK if res.ok else HTTPStatus.CONFLICT, res.to_dict())
                        elif path == "/reset":
                            seed = int(body.get("seed", 0))
                            lot_id = body.get("lot_id")
                            info = server_ref.cell.start_job(seed=seed, lot_id=lot_id)
                            self._send(HTTPStatus.OK, info)
                        elif path == "/step":
                            info = server_ref.cell.step_once()
                            self._send(HTTPStatus.OK, info)
                        elif path == "/run_job":
                            seed = int(body.get("seed", 0))
                            lot_id = body.get("lot_id")
                            rec = server_ref.cell.run_job(seed=seed, lot_id=lot_id)
                            self._send(HTTPStatus.OK, rec.to_dict())
                        elif path == "/estop":
                            reason = str(body.get("reason", "api_estop"))
                            source = str(body.get("source", "api"))
                            res = server_ref.cell.trigger_estop(reason, source=source)
                            self._send(HTTPStatus.OK, res)
                        elif path == "/recover":
                            operator = str(body.get("operator", ""))
                            reason = str(body.get("reason", "api_recover"))
                            res = server_ref.cell.recover(operator=operator, reason=reason)
                            self._send(HTTPStatus.OK, res)
                        elif path == "/anchor":
                            entity_id = str(body["entity_id"])
                            prop_name = str(body["property"]).upper()
                            prop = Prop[prop_name]
                            value = tuple(float(x) for x in body["value"])
                            variance = tuple(float(x) for x in body["variance"])
                            prov_name = str(body.get("provenance", "SENSOR")).upper()
                            prov = Provenance[prov_name]
                            res = server_ref.cell.inject_anchor(
                                entity_id,
                                prop,
                                value,
                                variance,
                                source_id=str(body.get("source_id", "api_anchor")),
                                frame_id=str(body.get("frame_id", "world")),
                                provenance=prov,
                                authoritative=bool(body.get("authoritative", False)),
                            )
                            self._send(HTTPStatus.OK, res)
                        else:
                            self._send(HTTPStatus.NOT_FOUND, {"error": f"Unknown endpoint {path}"})
                    except PrivilegedInputError as exc:
                        self._send(HTTPStatus.FORBIDDEN, {"error": str(exc), "code": "PRIVILEGED_INPUT_BLOCKED"})
                    except (SafetyViolationError, RuntimeError) as exc:
                        self._send(HTTPStatus.CONFLICT, {"error": str(exc)})
                    except (KeyError, ValueError) as exc:
                        self._send(HTTPStatus.BAD_REQUEST, {"error": str(exc)})

        return Handler

    def start(self) -> tuple[str, int]:
        self._httpd = ThreadingHTTPServer((self.host, self.port), self._make_handler())
        host, port = self._httpd.server_address[:2]
        self.port = int(port)
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)
        self._thread.start()
        return str(host), int(port)

    def serve_forever(self) -> None:
        self._httpd = ThreadingHTTPServer((self.host, self.port), self._make_handler())
        self.port = int(self._httpd.server_address[1])
        try:
            self._httpd.serve_forever()
        finally:
            self._httpd.server_close()

    def stop(self) -> None:
        if self._httpd is not None:
            self._httpd.shutdown()
            self._httpd.server_close()
            self._httpd = None
        if self._thread is not None:
            self._thread.join(timeout=3.0)
            self._thread = None

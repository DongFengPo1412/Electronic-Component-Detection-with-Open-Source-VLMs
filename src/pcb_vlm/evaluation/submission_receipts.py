"""Durable idempotency for a local demo workspace, including across restarts.

A per-key directory is the exclusive claim. Losing a dispatch response, a torn
file, or a crash between dispatch and acceptance must never free this claim.
This journal provides at-most-once dispatch, not automatic resumption of jobs.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re

from pcb_vlm.evaluation.final_demo_service import DemoError


_KEYS = {
    "/api/jobs": "job_id",
    "/api/jobs/instruct": "job_id",
    "/api/experimental/spatial_job": "job_id",
    "/api/comparisons": "comparison_id",
}


def _digest(value):
    data = json.dumps(value, ensure_ascii=True, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(data.encode("ascii")).hexdigest()


def _uncertain():
    # The client treats 4xx as definitive rejection. This case must remain uncertain.
    return DemoError("提交状态待核对，请查看本地任务历史，勿重复提交。", status_code=503)


def _write_once(path, record):
    # Publish only a fully flushed record. Interrupted files stay in the claimed
    # directory and are never interpreted as permission to redispatch.
    pending = path.with_suffix(".pending")
    with pending.open("x", encoding="utf-8") as handle:
        json.dump({"record": record, "sha256": _digest(record)}, handle, ensure_ascii=True)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(pending, path)


def _read(path):
    try:
        data = json.loads(path.read_bytes())
        record = data["record"]
        if not isinstance(record, dict) or _digest(record) != data["sha256"]:
            raise _uncertain()
        return record
    except (OSError, KeyError, TypeError, ValueError, RecursionError) as exc:
        raise _uncertain() from exc


class SubmissionReceipts:
    def __init__(self, workspace):
        self.root = Path(workspace) / "submission_receipts"

    def _path(self, token):
        if not re.fullmatch(r"[a-f0-9-]{36}", token):
            raise DemoError("无效提交标识", status_code=400)
        return self.root / token

    @staticmethod
    def _lookup(folder, token, expected=None):
        claim = _read(folder / "request.json")
        key = _KEYS.get(claim.get("route")) if isinstance(claim.get("route"), str) else None
        if not key or claim.get("request_id") != token or not isinstance(claim.get("upload_id"), str):
            raise _uncertain()
        if expected is not None and claim != expected:
            raise DemoError("提交标识已绑定其他路由或请求内容。", status_code=409)
        outcome = _read(folder / "outcome.json")
        if outcome.get("claim_sha256") != _digest(claim):
            raise _uncertain()
        if outcome.get("state") == "rejected":
            raise DemoError("该请求已被明确拒绝。", status_code=outcome["status"])
        if outcome.get("state") != "accepted" or not isinstance(outcome.get(key), str) or not outcome[key]:
            raise _uncertain()
        return {"request_id": token, "upload_id": claim["upload_id"], key: outcome[key]}

    def get(self, token):
        folder = self._path(token)
        if not folder.exists():
            raise DemoError("尚无对应提交回执", status_code=404)
        return self._lookup(folder, token)

    def submit(self, token, route, body, dispatch):
        if token is None:
            return dispatch()
        folder = self._path(token)
        key = _KEYS[route]
        try:
            claim = {"request_id": token, "route": route, "upload_id": str(body.get("upload_id") or ""),
                     "body_sha256": _digest(body)}
        except (ValueError, TypeError, RecursionError) as exc:
            raise DemoError("无效提交内容。", status_code=400) from exc
        try:
            self.root.mkdir(exist_ok=True)
            try:
                folder.mkdir()
            except FileExistsError:
                return self._lookup(folder, token, expected=claim)
            _write_once(folder / "request.json", claim)
            outcome = {"claim_sha256": _digest(claim)}
            try:
                result = dispatch()
            except DemoError as exc:
                if 400 <= exc.status_code < 500:
                    _write_once(folder / "outcome.json", dict(outcome, state="rejected", status=exc.status_code))
                raise
            identifier = result.get(key)
            if (not isinstance(identifier, str) or not identifier
                    or result.get("upload_id") != claim["upload_id"]):
                raise _uncertain()
            _write_once(folder / "outcome.json", {**outcome, "state": "accepted", key: identifier})
            return result
        except OSError as exc:
            raise _uncertain() from exc

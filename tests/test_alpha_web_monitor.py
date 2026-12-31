"""Replay server responses with a synthetic clock and no GPU or network."""

from unittest.mock import Mock, call

import pytest

from kyven.alpha_web import monitor
from kyven.cancellation import CancellationToken
from kyven.client import KyvenClient, KyvenClientError
from kyven.errors import ErrorCode, KyvenError

RUN = {"status": "running", "progress": .4, "progress_message": "Sampling"}
DONE = {"status": "succeeded", "result": {"output_count": 9}}
STOPPED = {"status": "cancelled"}


@pytest.fixture
def watch(monkeypatch):
    clock = Mock()
    clock.now = 0

    def tick(delay):
        clock.now += 30  # Each poll represents half a minute.

    clock.monotonic.side_effect = lambda: clock.now
    clock.sleep.side_effect = tick
    monkeypatch.setattr(monitor, "time", clock)
    client = Mock()
    client.submit_ltx_alpha.return_value = "new"
    client.cancel.return_value = RUN
    return {"client": client, "payload": {"seed": 42}, "token": CancellationToken(),
            "stall_minutes": 1, "remote_id": None, "remember": Mock(), "report": Mock()}


def test_remember_before_first_poll_and_reconnect_without_resubmit(watch):
    client = watch["client"]
    events = Mock()
    events.attach_mock(watch["remember"], "remember")
    events.attach_mock(client, "client")
    client.job.side_effect = [KyvenClientError("Disconnected"), RUN, DONE]
    assert monitor.run_remote(**watch) == DONE["result"]
    assert events.mock_calls == [
        call.client.submit_ltx_alpha(watch["payload"]), call.remember("new"),
        call.client.job("new"), call.client.job("new"), call.client.job("new"),
    ]


def test_stall_counts_only_unchanged_running_state_and_waits_for_terminal(watch):
    client = watch["client"]
    watch["remote_id"] = "existing"
    step = {**RUN, "progress_message": "Decoding"}
    client.job.side_effect = [
        *[{"status": "queued"}] * 5, RUN, RUN, step, step, step, step, STOPPED,
    ]
    with pytest.raises(monitor.RetrySmaller, match="without progress"):
        monitor.run_remote(**watch)
    watch["remember"].assert_not_called()
    assert client.mock_calls == [
        *[call.job("existing")] * 10, call.cancel("existing"),
        call.job("existing"), call.job("existing"),
    ]


def test_zero_disables_watchdog(watch):
    watch["stall_minutes"] = 0
    watch["client"].job.side_effect = [RUN] * 10 + [DONE]
    assert monitor.run_remote(**watch) == DONE["result"]
    watch["client"].cancel.assert_not_called()


def test_completion_wins_race_with_watchdog(watch):
    watch["client"].job.side_effect = [RUN] * 3
    watch["client"].cancel.return_value = DONE
    assert monitor.run_remote(**watch) == DONE["result"]


@pytest.mark.parametrize("reason", [
    "CUDA out of memory", "torch.OutOfMemoryError", "The paging file is too small.",
])
def test_only_memory_failures_request_a_smaller_render(watch, reason):
    error = {"message": "Worker failed.", "technical_detail": reason}
    watch["client"].job.return_value = {"status": "failed", "error": error}
    with pytest.raises(monitor.RetrySmaller) as exc:
        monitor.run_remote(**watch)
    assert str(exc.value) == "Worker failed. " + reason


def test_nonretryable_error_preserves_detail_and_action(watch):
    error = {"message": "No model.", "technical_detail": "Adapter missing.",
             "suggested_action": "Open Model Manager."}
    watch["client"].job.return_value = {"status": "failed", "error": error}
    with pytest.raises(ValueError) as exc:
        monitor.run_remote(**watch)
    assert type(exc.value) is ValueError
    assert str(exc.value) == "No model. Adapter missing. Open Model Manager."


def test_lost_submission_is_never_repeated(watch):
    client = watch["client"]
    client.submit_ltx_alpha.side_effect = TimeoutError("Lost response")
    with pytest.raises(monitor.RemoteUncertain, match="Lost response"):
        monitor.run_remote(**watch)
    client.submit_ltx_alpha.assert_called_once()
    watch["remember"].assert_not_called()
    client.job.assert_not_called()


def test_allow_slow_input_scan_only_during_submission(watch, monkeypatch):
    seen = []

    def request(self, method, path, *args, **kwargs):
        seen.append((method, self.timeout_seconds))
        return {"job_id": "long-shot"} if method == "POST" else DONE

    monkeypatch.setattr(KyvenClient, "_request", request)
    watch["client"] = KyvenClient("http://127.0.0.1", "test")
    assert monitor.run_remote(**watch) == DONE["result"]
    assert seen == [("POST", 120), ("GET", 10)]


@pytest.mark.parametrize("failure", [KyvenClientError("HTTP 404"), ConnectionResetError()])
def test_restart_never_replaces_unconfirmed_job(watch, failure):
    watch["remote_id"] = "existing"
    watch["client"].job.side_effect = failure
    with pytest.raises(monitor.RemoteUncertain, match="existing"):
        monitor.run_remote(**watch)
    watch["client"].submit_ltx_alpha.assert_not_called()
    assert 1 <= watch["client"].job.call_count <= 4


def test_manual_cancel_waits_for_server_and_does_not_retry(watch):
    watch["remote_id"] = "existing"
    watch["token"].cancel()
    watch["client"].job.side_effect = [RUN, STOPPED]
    with pytest.raises(KyvenError) as exc:
        monitor.run_remote(**watch)
    assert exc.value.code == ErrorCode.CANCELLED
    assert watch["client"].mock_calls == [
        call.cancel("existing"), call.job("existing"), call.job("existing"),
    ]


@pytest.mark.parametrize("reachable", [False, True])
def test_unconfirmed_cancel_is_bounded_and_never_asks_to_retry(watch, reachable):
    watch["remote_id"] = "existing"
    watch["token"].cancel()
    client = watch["client"]
    if not reachable:
        client.cancel.side_effect = TimeoutError()
    client.job.return_value = RUN
    with pytest.raises(monitor.RemoteUncertain, match="existing"):
        monitor.run_remote(**watch)
    assert 1 <= client.cancel.call_count <= 4
    assert client.job.call_count <= 4

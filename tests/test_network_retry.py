import requests
import pytest

from app.services import network_retry


def test_retry_transient_network_retries_then_succeeds(monkeypatch):
    attempts = []

    def flaky_call():
        attempts.append(len(attempts) + 1)
        if len(attempts) < 3:
            raise requests.exceptions.ConnectionError(
                "Could not resolve host"
            )
        return "connected"

    delays = []
    monkeypatch.setattr(network_retry.time, "sleep", delays.append)

    result = network_retry.retry_transient_network(
        max_attempts=4,
        initial_delay_seconds=1,
        max_delay_seconds=5,
    )(flaky_call)()

    assert result == "connected"
    assert len(attempts) == 3
    assert delays == [1, 2]


def test_retry_does_not_retry_non_transient_errors(monkeypatch):
    attempts = []
    monkeypatch.setattr(network_retry.time, "sleep", lambda _: pytest.fail("sleep"))

    @network_retry.retry_transient_network(max_attempts=4)
    def invalid_call():
        attempts.append(1)
        raise ValueError("invalid input")

    with pytest.raises(ValueError, match="invalid input"):
        invalid_call()

    assert len(attempts) == 1


def test_retry_exhaustion_raises_transient_network_error(monkeypatch):
    attempts = []
    delays = []
    monkeypatch.setattr(network_retry.time, "sleep", delays.append)

    @network_retry.retry_transient_network(
        max_attempts=3,
        initial_delay_seconds=1,
        max_delay_seconds=5,
    )
    def offline_call():
        attempts.append(1)
        raise requests.exceptions.ConnectionError(
            "Failed to resolve host"
        )

    with pytest.raises(
        network_retry.TransientNetworkError,
        match="failed after 3 attempts",
    ):
        offline_call()

    assert len(attempts) == 3
    assert delays == [1, 2]


def test_is_transient_network_error_detects_raster_read_network_failure():
    error = RuntimeError(
        "Read failed. See previous exception for details. "
        "CURL error: Could not resolve host"
    )

    assert network_retry.is_transient_network_error(error)


def test_is_transient_network_error_rejects_data_quality_errors():
    error = RuntimeError(
        "No Landsat pixels passed the clear-land and uncertainty filters."
    )

    assert not network_retry.is_transient_network_error(error)



def test_stac_catalog_open_retries_transient_dns_failure(monkeypatch):
    from app.services import network_retry, satellite_service

    attempts = []
    catalog = object()

    def flaky_open(url):
        attempts.append(url)
        if len(attempts) == 1:
            raise requests.exceptions.ConnectionError(
                "Could not resolve host"
            )
        return catalog

    delays = []
    monkeypatch.setattr(satellite_service.Client, "open", flaky_open)
    monkeypatch.setattr(network_retry.time, "sleep", delays.append)

    assert satellite_service._open_stac_catalog() is catalog
    assert attempts == [satellite_service.CATALOG_URL] * 2
    assert delays == [2]



def test_vegetation_catalog_outage_is_not_multiplied_by_nested_retries(
    monkeypatch,
):
    from app.services import network_retry, satellite_service

    attempts = []
    delays = []

    def offline_open(url):
        attempts.append(url)
        raise requests.exceptions.ConnectionError("Could not resolve host")

    monkeypatch.setattr(satellite_service.Client, "open", offline_open)
    monkeypatch.setattr(network_retry.time, "sleep", delays.append)
    satellite_service.analyze_vegetation.cache_clear()

    try:
        with pytest.raises(
            network_retry.TransientNetworkError,
            match="failed after 4 attempts",
        ):
            satellite_service.analyze_vegetation(
                "Offline Test",
                20.0,
                73.0,
                observation_datetime="2026-11-08T05:00:00Z",
            )

        assert len(attempts) == 4
        assert delays == [2, 4, 8]
    finally:
        satellite_service.analyze_vegetation.cache_clear()



@pytest.mark.parametrize(
    "message",
    [
        "HTTP response code: 503",
        "HTTP response code: 502",
        "HTTP response code: 429",
        "response code 504",
        "HTTP 503",
    ],
)
def test_is_transient_network_error_detects_http_raster_status_messages(message):
    assert network_retry.is_transient_network_error(RuntimeError(message))


def test_is_transient_network_error_does_not_retry_http_403():
    assert not network_retry.is_transient_network_error(
        RuntimeError("HTTP response code: 403")
    )



def test_retry_retries_raster_http_503_then_succeeds(monkeypatch):
    attempts = []
    delays = []
    monkeypatch.setattr(network_retry.time, "sleep", delays.append)

    @network_retry.retry_transient_network(
        max_attempts=4,
        initial_delay_seconds=1,
        max_delay_seconds=5,
    )
    def raster_read():
        attempts.append(1)
        if len(attempts) < 3:
            raise RuntimeError("HTTP response code: 503")
        return "raster data"

    assert raster_read() == "raster data"
    assert len(attempts) == 3
    assert delays == [1, 2]

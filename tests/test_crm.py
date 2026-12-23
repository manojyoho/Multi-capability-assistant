import requests
from unittest.mock import Mock
from app import main


def test_get_customer_details_success(monkeypatch):
    fake_response = Mock()
    fake_response.status_code = 200
    fake_response.json.return_value = {
        "customer_id": 1,
        "name": "Arun",
        "plan": "Basic",
        "city": "Chennai"
    }
    fake_response.raise_for_status.return_value = None

    fake_get = Mock(return_value=fake_response)
    monkeypatch.setattr(main.crm_session, "get", fake_get)

    result = main.get_customer_details(1)

    assert result["customer_id"] == 1
    assert result["name"] == "Arun"
    assert result["plan"] == "Basic"
    fake_get.assert_called_once()


def test_get_customer_details_not_found(monkeypatch):
    fake_response = Mock()
    fake_response.status_code = 404

    fake_get = Mock(return_value=fake_response)
    monkeypatch.setattr(main.crm_session, "get", fake_get)

    result = main.get_customer_details(999)

    assert "error" in result
    assert "not found" in result["error"].lower()


def test_get_customer_details_timeout(monkeypatch):
    fake_get = Mock(side_effect=requests.exceptions.Timeout)
    monkeypatch.setattr(main.crm_session, "get", fake_get)

    result = main.get_customer_details(1)

    assert "error" in result
    assert "timed out" in result["error"].lower()


def test_get_customer_details_service_error(monkeypatch):
    fake_get = Mock(
        side_effect=requests.exceptions.ConnectionError("connection failed")
    )
    monkeypatch.setattr(main.crm_session, "get", fake_get)

    result = main.get_customer_details(1)

    assert "error" in result
    assert "unavailable" in result["error"].lower()

from datetime import date, datetime
from unittest.mock import Mock
from app import main


def make_fake_connection(fetchone_result=None, fetchall_result=None):
    cursor = Mock()
    cursor.fetchone.return_value = fetchone_result
    cursor.fetchall.return_value = fetchall_result if fetchall_result is not None else []
    connection = Mock()
    connection.cursor.return_value = cursor
    return connection, cursor


def test_get_order_status_success(monkeypatch):
    connection, cursor = make_fake_connection(
        fetchone_result=(1042, 1, "Shipped", date(2026, 3, 12), "Out for delivery")
    )
    monkeypatch.setattr(main, "get_db_connection", lambda: connection)

    result = main.get_order_status(1042)

    assert result["order_id"] == 1042
    assert result["status"] == "Shipped"
    assert result["shipped_date"] == "2026-03-12"
    assert result["delivery_status"] == "Out for delivery"
    cursor.execute.assert_called_once()
    assert "%s" in cursor.execute.call_args[0][0]
    assert cursor.execute.call_args[0][1] == (1042,)
    cursor.close.assert_called_once()
    connection.close.assert_called_once()


def test_get_order_status_not_found(monkeypatch):
    connection, cursor = make_fake_connection(fetchone_result=None)
    monkeypatch.setattr(main, "get_db_connection", lambda: connection)

    result = main.get_order_status(999999)

    assert "not found" in result["message"].lower()
    cursor.close.assert_called_once()
    connection.close.assert_called_once()


def test_get_customer_orders_success(monkeypatch):
    connection, cursor = make_fake_connection(
        fetchall_result=[
            (1042, datetime(2026, 3, 10, 10, 0), 1500, "Shipped",
             date(2026, 3, 12), "Out for delivery"),
            (1041, datetime(2026, 3, 9, 9, 0), 800, "Processing",
             None, "Processing")
        ]
    )
    monkeypatch.setattr(main, "get_db_connection", lambda: connection)

    result = main.get_customer_orders(1)

    assert result["customer_id"] == 1
    assert len(result["orders"]) == 2
    assert result["orders"][0]["order_id"] == 1042
    assert result["orders"][0]["amount"] == 1500.0
    assert cursor.execute.call_args[0][1] == (1,)
    cursor.close.assert_called_once()
    connection.close.assert_called_once()


def test_get_customer_orders_empty(monkeypatch):
    connection, cursor = make_fake_connection(fetchall_result=[])
    monkeypatch.setattr(main, "get_db_connection", lambda: connection)

    result = main.get_customer_orders(999)

    assert "no orders found" in result["message"].lower()
    cursor.close.assert_called_once()
    connection.close.assert_called_once()

"""Fix 1 + Fix 3: invoice tools no longer crash and use parameterized SQL."""
from types import SimpleNamespace

from agents.music_store.invoice_agent import (
    get_employee_by_invoice_and_customer,
    get_invoices_by_customer_sorted_by_date,
    get_invoices_sorted_by_unit_price,
)


def runtime_for(customer_id):
    """A stand-in for LangGraph's ToolRuntime: the tools only read runtime.state."""
    return SimpleNamespace(state={"customer_id": customer_id})


def test_invoices_by_date():
    result = get_invoices_by_customer_sorted_by_date.func(runtime_for(5))
    assert result.startswith("[(")
    assert "Prague" in result  # customer 5 lives in Prague


def test_unit_price_tool_no_longer_crashes():
    """Fix 1: this tool used customer_id before defining it and crashed every time."""
    result = get_invoices_sorted_by_unit_price.func(runtime_for(5))
    assert result.startswith("[(")


def test_customer_id_injection_returns_nothing():
    """Fix 3: a malicious customer_id can no longer read every customer's invoices."""
    assert get_invoices_by_customer_sorted_by_date.func(runtime_for("5 OR 1=1")) == ""


def test_support_rep_for_own_invoice():
    first_invoice_id = int(get_invoices_by_customer_sorted_by_date.func(runtime_for(5)).split("(")[1].split(",")[0])
    result = get_employee_by_invoice_and_customer.func(runtime_for(5), first_invoice_id)
    assert "FirstName" in result


def test_support_rep_for_someone_elses_invoice_is_refused():
    other_invoice_id = int(get_invoices_by_customer_sorted_by_date.func(runtime_for(1)).split("(")[1].split(",")[0])
    result = get_employee_by_invoice_and_customer.func(runtime_for(5), other_invoice_id)
    assert result.startswith("No employee found")

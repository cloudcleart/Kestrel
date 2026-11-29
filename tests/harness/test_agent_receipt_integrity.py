"""Receipt integrity and append-once regression checks."""

import pytest

from tiny_llm.harness import AgentError, EffectReceipt, ReceiptStore


def test_receipt_arguments_are_defensive_copies(tmp_path):
    arguments = {"argv": ["validator", "--check"]}
    receipt = EffectReceipt("call", "run_command", arguments, "ok", "status: 0")
    digest = receipt.receipt_id
    arguments["argv"].append("external")
    receipt.arguments["argv"].append("external")
    receipt.to_dict()["arguments"]["argv"].append("external")
    assert receipt.arguments == {"argv": ["validator", "--check"]}
    assert receipt.receipt_id == digest
    path = tmp_path / "receipts.jsonl"
    store = ReceiptStore(path)
    store.put(receipt)
    store.put(receipt)
    assert len(path.read_text().splitlines()) == 1
    reopened = ReceiptStore(path)
    assert reopened.get("call") == receipt
    with pytest.raises(AgentError, match="already used"):
        reopened.put(EffectReceipt("call", "run_command", {}, "error", "failed"))
    assert len(path.read_text().splitlines()) == 1

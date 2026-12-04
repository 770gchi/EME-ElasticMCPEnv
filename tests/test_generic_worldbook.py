from copy import deepcopy

from hybrid_mcp_rl.worldbook.induction import InducedWorldbook, InductionConfig, InductionExample


def order_state(order_id: str, status: str, *, address: str = "old"):
    return {
        "domain": "retail",
        "orders": {order_id: {"order_id": order_id, "status": status, "address": address}},
        "users": {},
        "products": {},
    }


def example(evidence: str, order_id: str, status: str, *, allowed: bool) -> InductionExample:
    before = order_state(order_id, status)
    after = deepcopy(before)
    if allowed:
        after["orders"][order_id]["address"] = "new"
    return InductionExample(
        evidence,
        "change_address",
        {"order_id": order_id, "new_address": "new"},
        before,
        after,
        allowed,
        {"order": after["orders"][order_id]} if allowed else {},
        None if allowed else {"code": "invalid_state", "message": "Only pending orders can change"},
    )


def test_induced_worldbook_generalizes_status_rule_to_unseen_entity_and_renders_state():
    book = InducedWorldbook(
        [
            example("p1", "o1", "pending", allowed=True),
            example("p2", "o2", "pending", allowed=True),
            example("d1", "o3", "delivered", allowed=False),
            example("d2", "o4", "delivered", allowed=False),
        ]
    )

    prediction = book.predict("change_address", {"order_id": "new-order", "new_address": "new"}, order_state("new-order", "pending"))

    assert prediction.supported and prediction.ok
    assert prediction.state_after["orders"]["new-order"]["address"] == "new"
    assert prediction.data["order"]["order_id"] == "new-order"
    assert prediction.confidence == 1.0
    assert {"p1", "p2"} <= set(prediction.evidence_ids)


def test_induced_worldbook_returns_learned_denial_without_mutation():
    book = InducedWorldbook(
        [
            example("p1", "o1", "pending", allowed=True),
            example("p2", "o2", "pending", allowed=True),
            example("d1", "o3", "delivered", allowed=False),
            example("d2", "o4", "delivered", allowed=False),
        ]
    )
    before = order_state("new-order", "delivered")

    prediction = book.predict("change_address", {"order_id": "new-order", "new_address": "new"}, before)

    assert prediction.supported and not prediction.ok
    assert prediction.error == {"code": "invalid_state", "message": "Only pending orders can change"}
    assert prediction.state_after == before


def test_induced_worldbook_requires_support_and_abstains_on_unseen_tool():
    book = InducedWorldbook([example("single", "o1", "pending", allowed=True)], InductionConfig(min_support=2))

    assert not book.rules
    assert book.predict("change_address", {"order_id": "o2", "new_address": "new"}, order_state("o2", "pending")).reason == "no_matching_rule"
    assert book.predict("unknown", {}, {}).reason == "no_matching_rule"


def test_numeric_induction_represents_disjoint_denials_and_bounded_success_interval():
    examples = []
    for index, amount in enumerate((-5.0, 0.0, 1.0, 25.0, 50.0, 51.0, 100.0)):
        allowed = 0.0 < amount <= 50.0
        examples.append(
            InductionExample(
                f"amount-{index}",
                "bounded_action",
                {"amount": amount},
                {},
                {},
                allowed,
                {"accepted": True} if allowed else {},
                None if allowed else {"code": "out_of_range"},
            )
        )

    book = InducedWorldbook(examples)

    expected = ((-1.0, False), (10.0, True), (50.0, True), (75.0, False))
    for amount, allowed in expected:
        prediction = book.predict("bounded_action", {"amount": amount}, {})
        assert prediction.supported
        assert prediction.ok is allowed
        assert prediction.confidence == 1.0

    success_rule = next(rule for rule in book.rules if rule.ok)
    assert len(success_rule.conditions) == 2
    report_rule = next(rule for rule in book.report()["rules"] if rule["ok"])
    assert [condition["path"] for condition in report_rule["conditions"]] == [
        "arguments.amount",
        "arguments.amount",
    ]


def test_induction_uses_minimal_discriminative_conditions_and_ignores_nested_ids():
    pending_one = example("p1", "o1", "pending", allowed=True)
    pending_two = example("p2", "o2", "pending", allowed=True)
    denied_one = example("d1", "o3", "delivered", allowed=False)
    denied_two = example("d2", "o4", "delivered", allowed=False)
    enriched = []
    for index, item in enumerate((pending_one, pending_two, denied_one, denied_two)):
        before = deepcopy(item.state_before)
        after = deepcopy(item.state_after)
        user = {"payment_methods": {f"credit_card_{index}": {"id": f"credit_card_{index}", "brand": "visa"}}}
        before["users"][f"u{index}"] = user
        after["users"][f"u{index}"] = deepcopy(user)
        enriched.append(InductionExample(item.evidence_id, item.tool_name, item.arguments, before, after, item.ok, item.data, item.error))

    book = InducedWorldbook(enriched)

    condition_paths = {path for rule in book.rules for path, _ in rule.conditions}
    assert condition_paths == {"entity.orders|order_id|status"}


def test_induction_does_not_claim_support_for_unrenderable_variable_response():
    examples = [
        InductionExample("e1", "lookup", {"email": "a@example.com"}, {}, {}, True, {"result": "user-a"}),
        InductionExample("e2", "lookup", {"email": "b@example.com"}, {}, {}, True, {"result": "user-b"}),
    ]

    book = InducedWorldbook(examples)

    assert not book.rules
    assert book.predict("lookup", {"email": "c@example.com"}, {}).reason == "no_matching_rule"


def test_optional_argument_shape_is_used_instead_of_location_literal():
    examples = []
    for index, (city, address2) in enumerate((("Austin", None), ("Dallas", None), ("Miami", "Unit 2"), ("Boston", "Unit 3"))):
        before = order_state(f"o{index}", "pending")
        after = deepcopy(before)
        arguments = {"order_id": f"o{index}", "city": city}
        if address2 is not None:
            arguments["address2"] = address2
            after["orders"][f"o{index}"]["address2"] = address2
        examples.append(InductionExample(f"e{index}", "modify", arguments, before, after, True, {}))

    book = InducedWorldbook(examples)

    paths = {path for rule in book.rules for path, _ in rule.conditions}
    assert "arguments.__present__.address2" in paths
    assert "arguments.city" not in paths


def test_target_entity_presence_is_preferred_for_read_success_and_failure():
    found = []
    for index in range(2):
        before = order_state(f"o{index}", "pending")
        found.append(InductionExample(f"found-{index}", "get_order", {"order_id": f"o{index}"}, before, before, True, before["orders"][f"o{index}"]))
    missing = [
        InductionExample(f"missing-{index}", "get_order", {"order_id": f"missing-{index}"}, {"orders": {}}, {"orders": {}}, False, {}, {"code": "not_found"})
        for index in range(2)
    ]

    book = InducedWorldbook([*found, *missing])

    successful = next(rule for rule in book.rules if rule.ok)
    assert successful.conditions == (("entity.__present__.orders|order_id", True),)


def test_wildcard_state_effect_targets_argument_entity_among_multiple_entities():
    book = InducedWorldbook(
        [
            example("p1", "o1", "pending", allowed=True),
            example("p2", "o2", "pending", allowed=True),
        ]
    )
    before = order_state("target", "pending")
    before["orders"]["untouched"] = {"order_id": "untouched", "status": "pending", "address": "keep"}

    prediction = book.predict("change_address", {"order_id": "target", "new_address": "new"}, before)

    assert prediction.supported and prediction.ok
    assert prediction.state_after["orders"]["target"]["address"] == "new"
    assert prediction.state_after["orders"]["untouched"]["address"] == "keep"


def test_dynamic_entity_creation_uses_runtime_call_id_without_copying_evidence_id():
    examples = []
    for index, amount in enumerate((5.0, 8.0)):
        user_id, call_id = f"u{index}", f"build-call-{index}"
        before = {"users": {user_id: {"user_id": user_id, "coupon_balance": 0.0}}, "coupon_ledger": {}}
        after = deepcopy(before)
        after["users"][user_id]["coupon_balance"] = amount
        after["coupon_ledger"][call_id] = {
            "ledger_id": call_id,
            "user_id": user_id,
            "amount": amount,
            "call_id": call_id,
        }
        examples.append(
            InductionExample(
                f"e{index}",
                "send_coupon",
                {"user_id": user_id, "amount": amount},
                before,
                after,
                True,
                {"user_id": user_id, "amount": amount},
                call_id=call_id,
            )
        )
    book = InducedWorldbook(examples)
    query_state = {"users": {"new-user": {"user_id": "new-user", "coupon_balance": 0.0}}, "coupon_ledger": {}}

    prediction = book.predict(
        "send_coupon",
        {"user_id": "new-user", "amount": 11.0},
        query_state,
        call_id="runtime-call",
    )

    assert prediction.supported and prediction.ok
    assert prediction.state_after["users"]["new-user"]["coupon_balance"] == 11.0
    assert prediction.state_after["coupon_ledger"]["runtime-call"] == {
        "ledger_id": "runtime-call",
        "user_id": "new-user",
        "amount": 11.0,
        "call_id": "runtime-call",
    }
    assert not ({"build-call-0", "build-call-1"} & set(prediction.state_after["coupon_ledger"]))


def test_dynamic_refund_copies_amount_from_runtime_argument_entity():
    examples = []
    for index, total in enumerate((40.0, 65.0)):
        order_id, call_id = f"o{index}", f"refund-build-{index}"
        before = {
            "orders": {
                order_id: {
                    "order_id": order_id,
                    "status": "delivered",
                    "total": total,
                    "refunded": False,
                    "version": 0,
                }
            },
            "refunds": {},
        }
        after = deepcopy(before)
        after["orders"][order_id].update({"status": "refunded", "refunded": True, "version": 1})
        after["refunds"][call_id] = {
            "refund_id": call_id,
            "order_id": order_id,
            "amount": total,
            "reason": "damaged",
            "executor_type": "sandbox",
            "call_id": call_id,
        }
        examples.append(
            InductionExample(
                f"r{index}",
                "create_refund",
                {"order_id": order_id, "reason": "damaged"},
                before,
                after,
                True,
                {"order_id": order_id, "amount": total, "reason": "damaged", "status": "approved"},
                call_id=call_id,
            )
        )
    book = InducedWorldbook(examples)
    query = deepcopy(examples[0].state_before)
    query["orders"] = {
        "runtime-order": {
            "order_id": "runtime-order",
            "status": "delivered",
            "total": 91.0,
            "refunded": False,
            "version": 0,
        }
    }

    prediction = book.predict(
        "create_refund",
        {"order_id": "runtime-order", "reason": "damaged"},
        query,
        call_id="refund-runtime",
    )

    assert prediction.supported and prediction.ok
    assert prediction.data["amount"] == 91.0
    assert prediction.state_after["refunds"]["refund-runtime"]["amount"] == 91.0
    assert prediction.state_after["refunds"]["refund-runtime"]["refund_id"] == "refund-runtime"

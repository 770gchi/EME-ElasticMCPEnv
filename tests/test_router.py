from hybrid_mcp_rl import HybridEnvironment


def test_router_selects_all_three_executor_types():
    env = HybridEnvironment()
    env.reset("routing")
    assert env.call("get_order", {"order_id": "ord-100"}, "routing").executor_type == "program"
    assert env.call("create_refund", {"order_id": "ord-100", "reason": "damaged"}, "routing").executor_type == "simulator"
    assert env.call("create_refund", {"order_id": "ord-200", "reason": "wrong item"}, "routing").executor_type == "sandbox"
    assert all("reason" in entry["decision"] and "estimated_cost" in entry["decision"] for entry in env.route_log)


def test_runtime_exposes_executor_resolver_with_compatibility_alias():
    env = HybridEnvironment()

    assert env.executor_resolver is env.router
    capabilities = env.capabilities()
    assert capabilities["executor_resolver"] == capabilities["router"]


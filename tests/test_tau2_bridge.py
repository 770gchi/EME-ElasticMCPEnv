import importlib.util
from pathlib import Path
from types import SimpleNamespace


SCRIPT = Path(__file__).resolve().parents[1] / "integrations/tau2/export_retail_traces.py"
SPEC = importlib.util.spec_from_file_location("tau2_bridge", SCRIPT)
assert SPEC and SPEC.loader
bridge = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(bridge)


class Model:
    def __init__(self, **values):
        self.__dict__.update(values)

    def model_dump(self, mode="json"):
        assert mode == "json"
        return dict(self.__dict__)


def test_state_projection_includes_only_referenced_entities_and_order_owner():
    db = SimpleNamespace(
        orders={"o1": Model(order_id="o1", user_id="u1"), "o2": Model(order_id="o2", user_id="u2")},
        users={"u1": Model(user_id="u1"), "u2": Model(user_id="u2")},
        products={
            "p1": Model(product_id="p1", variants={"i1": {"item_id": "i1"}}),
            "p2": Model(product_id="p2", variants={"i2": {"item_id": "i2"}}),
        },
    )

    projected = bridge._project_state(db, {"order_id": "o1", "new_item_ids": ["i2"]})

    assert set(projected["orders"]) == {"o1"}
    assert set(projected["users"]) == {"u1"}
    assert set(projected["products"]) == {"p2"}
    assert projected["domain"] == "tau2_retail"


def test_result_normalization_keeps_objects_and_wraps_scalars():
    assert bridge._parse_result(Model(status="ok")) == {"status": "ok"}
    assert bridge._parse_result("user-1") == {"result": "user-1"}

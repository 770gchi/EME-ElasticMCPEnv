from hybrid_mcp_rl.benchmarks import split_episode_traces
from hybrid_mcp_rl.traces import EpisodeTrace, Observation, TraceEvent, load_jsonl, write_jsonl


def episode(name, tools):
    events = []
    for index, tool in enumerate(tools):
        call_id = f"{name}:{index}"
        events.extend(
            [
                TraceEvent.action(event_id=f"{call_id}:a", episode_id=name, sequence=2 * index, call_id=call_id, tool_name=tool, arguments={}),
                TraceEvent.observation(
                    event_id=f"{call_id}:o",
                    episode_id=name,
                    sequence=2 * index + 1,
                    observation=Observation(call_id, True, {}, None, {}, {}),
                ),
            ]
        )
    return EpisodeTrace(name, tuple(events))


def test_episode_split_is_disjoint_deterministic_and_preserves_common_tool_support():
    traces = [
        episode("a", ["read", "write"]),
        episode("b", ["read"]),
        episode("c", ["write"]),
        episode("d", ["read"]),
        episode("e", ["rare"]),
        episode("f", ["write"]),
    ]

    construction, validation = split_episode_traces(traces, validation_fraction=1 / 3, seed=7)
    repeated = split_episode_traces(list(reversed(traces)), validation_fraction=1 / 3, seed=7)

    assert len(construction) == 4 and len(validation) == 2
    assert {trace.episode_id for trace in construction}.isdisjoint(trace.episode_id for trace in validation)
    assert [trace.episode_id for trace in validation] == [trace.episode_id for trace in repeated[1]]
    construction_tools = {event.content["tool_name"] for trace in construction for event in trace.events if event.kind == "action"}
    validation_tools = {event.content["tool_name"] for trace in validation for event in trace.events if event.kind == "action"}
    assert {"read", "write"} <= construction_tools
    assert {"read", "write"} <= validation_tools
    assert "rare" in construction_tools


def test_canonical_trace_writer_round_trips_and_replaces_atomically(tmp_path):
    traces = [episode("b", ["write"]), episode("a", ["read"])]
    path = write_jsonl(traces, tmp_path / "traces.jsonl")
    first = path.read_text()

    assert [trace.episode_id for trace in load_jsonl(path)] == ["a", "b"]
    write_jsonl([episode("c", ["read"])], path)

    assert first != path.read_text()
    assert [trace.episode_id for trace in load_jsonl(path)] == ["c"]
    assert not list(tmp_path.glob(".traces.jsonl.*"))
